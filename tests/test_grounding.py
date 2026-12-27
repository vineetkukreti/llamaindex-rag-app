"""Grounding prompt: ablation harness (offline) and wiring into the real app.

No network: LLMs are stubs, and embeddings are mocked.
"""

import io
import json

import pytest

from app.prompts import PROMPT_VERSION, QA_MESSAGES, REFINE_MESSAGES, REFUSAL
from evals import grounding
from evals.metrics import relevance_flags
from evals.run_bench import HERE, load_golden

EVIDENCE = {i["id"]: i["evidence"] for i in load_golden(HERE / "golden.jsonl")}


# --- Ablation harness ---


def test_cases_have_evidence_only_in_the_answerable_slice():
    cases = grounding.build_cases()
    counts = {s: sum(c["slice"] == s for c in cases) for s in grounding.SLICES}
    assert counts == {"answerable": 15, "withheld": 15, "off-topic": 5}
    for c in cases:
        assert c["context"]
        has_evidence = any(relevance_flags([c["context"]], EVIDENCE[c["id"]]))
        assert has_evidence == (c["slice"] == "answerable"), (c["id"], c["slice"])


@pytest.mark.parametrize(
    "answer",
    [
        REFUSAL,
        "I don\u2019t know.",
        "The context does not specify which GPU is required.",
        "The provided text doesn't explicitly mention the capital of Australia.",
        "This is **not mentioned** in the excerpts.",
        "There is no information about Postgres.",
        "The answer cannot be determined from the context.",
    ],
)
def test_refusals_are_detected(answer):
    assert grounding.is_refusal(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "Canberra.",
        "Smaller chunks give more precise retrieval but can cut an answer in half.",
        "A good system should abstain when the corpus does not hold the answer.",
        # Only the first sentence counts: this one answers, then adds a caveat.
        "It has 3072 dimensions. The price is not mentioned.",
    ],
)
def test_answers_are_not_refusals(answer):
    assert not grounding.is_refusal(answer)


@pytest.mark.parametrize("workers", [1, 4])
def test_run_scores_each_prompt_separately(workers):
    def obeys_rule(messages):
        if REFUSAL not in messages[0][1]:
            return "Made up."
        return "" if "Kubernetes" in messages[-1][1] else REFUSAL

    cases = grounding.build_cases()
    rows = list(grounding.run(obeys_rule, cases, workers))
    assert [(r["prompt"], r["id"], r["slice"]) for r in rows] == [
        (p, c["id"], c["slice"]) for p in grounding.PROMPTS for c in cases
    ]
    summary = grounding.summarize(rows)
    assert summary["no-rule"]["withheld"] == {"n": 15, "refused": 0, "empty": 0}
    assert summary["llamaindex-default"]["off-topic"] == {"n": 5, "refused": 0, "empty": 0}
    assert summary[PROMPT_VERSION]["withheld"] == {"n": 15, "refused": 15, "empty": 0}
    # The empty answer counts as neither a refusal nor an answer.
    assert summary[PROMPT_VERSION]["off-topic"] == {"n": 5, "refused": 4, "empty": 1}
    assert f"| stub | {PROMPT_VERSION} | 15/15 | 4/5 | 15/15 | 1/35 |" in grounding.table("stub", summary)


def test_default_run_calls_no_llm(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("network call")

    monkeypatch.setattr(grounding.urllib.request, "urlopen", fail)
    assert "105 LLM calls" in grounding.main([])


def test_ollama_run_end_to_end(monkeypatch, tmp_path):
    sent = []

    def urlopen(req, timeout):
        sent.append((req.full_url, json.loads(req.data)))
        return io.BytesIO(json.dumps({"message": {"content": f" {REFUSAL}\n"}}).encode())

    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")
    monkeypatch.setattr(grounding.urllib.request, "urlopen", urlopen)
    out = tmp_path / "answers.jsonl"
    table = grounding.main(["--ollama", "m", "--out", str(out)])

    assert "| m | no-rule | 15/15 | 5/5 | 15/15 | 0/35 |" in table
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == len(sent) == 105
    assert all(r["exact"] and r["refused"] for r in rows)
    url, body = sent[0]
    assert url == "http://127.0.0.1:9/api/chat"
    assert body["options"]["temperature"] == 0 and body["messages"][0]["role"] == "user"


# --- Wiring into LlamaIndex (skipped if it is not installed) ---


def test_baseline_matches_installed_llamaindex_default():
    prompts = pytest.importorskip("llama_index.core.prompts.chat_prompts")
    installed = [(m.role.value, m.content) for m in prompts.TEXT_QA_PROMPT_TMPL_MSGS]
    assert grounding.LLAMAINDEX_DEFAULT == installed


@pytest.fixture
def rag(tmp_path, monkeypatch):
    core = pytest.importorskip("llama_index.core")
    for mod in ("llama_index.llms.openai", "llama_index.embeddings.openai", "dotenv"):
        pytest.importorskip(mod)
    from llama_index.core.llms import MockLLM

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    import app.rag as rag

    class RecordingLLM(MockLLM):
        """Chat model that records its messages and replies from a script."""

        def chat(self, messages, **kwargs):
            seen.append([(m.role.value, m.content) for m in messages])
            return core.base.llms.types.ChatResponse(
                message=core.llms.ChatMessage(role="assistant", content=rag.reply or f"reply {len(seen)}")
            )

    seen: list = []
    monkeypatch.setattr(core.Settings, "_llm", RecordingLLM(is_chat_model=True))
    monkeypatch.setattr(core.Settings, "_embed_model", core.MockEmbedding(embed_dim=8))
    monkeypatch.setattr(rag, "_index", core.VectorStoreIndex([]))
    monkeypatch.setattr(rag, "reply", None, raising=False)
    rag.seen = seen
    return rag


def test_query_sends_the_grounded_prompt(rag):
    text = "Braces like {query_str} in a document must survive."
    rag._index.insert(rag.Document(text=text, metadata={}))
    result = rag.query("What survives?")

    assert result["answer"] == "reply 1"
    [[system, user]] = rag.seen
    assert system == QA_MESSAGES[0]
    assert user == ("user", QA_MESSAGES[1][1].format(context_str=text, query_str="What survives?"))


def test_refine_calls_keep_the_grounding_rules(rag, monkeypatch):
    # A tiny context window forces the chunks into more than one LLM call.
    from llama_index.core.indices.prompt_helper import PromptHelper

    helper = PromptHelper(context_window=1000, num_output=50)
    monkeypatch.setattr(rag.Settings, "_prompt_helper", helper)
    for n in range(3):
        rag._index.insert(rag.Document(text=f"chunk{n} " * 90, metadata={}))
    result = rag.query("Which chunk?")

    assert len(rag.seen) > 1
    assert result["answer"] == f"reply {len(rag.seen)}"
    for i, messages in enumerate(rag.seen[1:], start=1):
        assert messages[0] == REFINE_MESSAGES[0]
        assert f"earlier excerpts: reply {i}\n" in messages[1][1]


@pytest.mark.parametrize(
    "reply, answered",
    [
        (REFUSAL, False),
        (f"  {REFUSAL} Try asking about refunds.", False),
        ("  ", False),
        (f"Refunds take 30 days. As for exchanges, {REFUSAL}", True),
    ],
)
def test_answer_status_with_retrieved_passages(rag, reply, answered):
    rag.reply = reply
    text = "Refunds take 30 days."
    rag._index.insert(rag.Document(text=text))
    result = rag.query("How long do refunds and exchanges take?")
    assert result["answered"] is answered
    assert result["answer"] == (reply.strip() or REFUSAL)
    assert [source["text"] for source in result["sources"]] == [text]


def test_empty_index_refuses_without_calling_the_llm(rag):
    assert rag.query("Anything?") == {"answer": REFUSAL, "answered": False, "sources": []}
    assert rag.seen == []


def test_zero_similarity_score_is_kept(rag, monkeypatch):
    from types import SimpleNamespace as NS

    nodes = [NS(text="a", score=s, metadata={}) for s in (0.0, 0.123456, None)]

    class Response(NS):
        __str__ = lambda self: "ok"  # noqa: E731

    engine = NS(
        retrieve=lambda bundle: nodes,
        synthesize=lambda bundle, found: Response(source_nodes=found),
    )
    monkeypatch.setattr(rag, "_index", NS(as_query_engine=lambda **kw: engine))
    assert [s["score"] for s in rag.query("q")["sources"]] == [0.0, 0.1235, None]
