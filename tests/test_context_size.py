"""Context-size eval: answer scoring, conditions, paired counts and resuming.

No network: LLMs are stubs.
"""

import io
import json

import pytest

from app.prompts import REFUSAL
from evals import context_size as cs
from evals import grounding
from evals.metrics import answer_correct, mcnemar_p
from evals.run_bench import HERE, load_golden

GOLDEN = {i["id"]: i for i in load_golden(HERE / "golden.jsonl") if i["evidence"]}
CASES = cs.build_cases()


def by_condition(name):
    return {c["id"]: c for c in CASES if c["condition"] == name}


# --- Scoring ---


def test_every_answerable_question_has_a_reference_its_evidence_satisfies():
    assert len(GOLDEN) == 15
    for item in GOLDEN.values():
        assert answer_correct(" ".join(item["evidence"]), item["answer"]), item["id"]


@pytest.mark.parametrize(
    "qid, answer, correct",
    [
        ("q02", "It supports Chroma, Pinecone, Weaviate and Qdrant.", True),
        ("q02", "It supports Chroma, Pinecone and Weaviate.", False),
        ("q04", "They read PDFs, databases and APIs.", True),
        ("q06", "Between 10% and 20%.", True),
        ("q06", "10\u201320 percent", True),
        ("q06", "**10 to 20 percent**", True),
        ("q06", "20 percent", False),
        ("q11", "It scores 0.5.", True),
        ("q11", "0.55", False),
        ("q11", "10.5", False),
        ("q13", "3,072 dimensions", True),
        ("q13", "1536", False),
        ("q13", "30720", False),
        ("q14", "$0.02 per 1M tokens", True),
        ("q14", "$0.025", False),
        ("q01", "Storage of data.", False),  # "rag" only as a whole word
        ("q03", "", False),
    ],
)
def test_answer_scoring(qid, answer, correct):
    assert answer_correct(answer, GOLDEN[qid]["answer"]) is correct


def test_a_refusal_is_not_correct_even_if_it_names_the_answer():
    required = {"q03": GOLDEN["q03"]["answer"]}
    row = {"id": "q03", "answer": "The excerpts do not mention Ollama."}
    assert cs.score(row, required)["correct"] is False


def test_mcnemar_against_hand_computed_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(1, 8) == pytest.approx(2 * (1 + 9) / 2**9)  # 0.039
    assert mcnemar_p(8, 1) == mcnemar_p(1, 8)
    assert mcnemar_p(3, 3) == 1.0
    assert mcnemar_p(0, 5) > 0.05 > mcnemar_p(0, 6)


# --- Conditions ---


def test_filler_changes_only_the_length():
    base = by_condition(cs.BASELINE)
    assert by_condition(cs.CONTROL).keys() == base.keys() == GOLDEN.keys()
    previous = base
    for tokens in cs.FILLER_TOKENS:
        padded = by_condition(f"k=3 + filler to ~{tokens} tokens")
        for qid, case in padded.items():
            assert case["context"].startswith(previous[qid]["context"])
            assert 0 <= len(case["context"]) - tokens * cs.CHARS_PER_TOKEN < 600
            assert case["recall"] == base[qid]["recall"] == 1.0
        previous = padded


def test_filler_never_contains_an_answer():
    for qid, case in by_condition(f"k=3 + filler to ~{cs.FILLER_TOKENS[-1]} tokens").items():
        filler = case["context"][len(by_condition(cs.BASELINE)[qid]["context"]):]
        for group in GOLDEN[qid]["answer"]:
            assert not answer_correct(filler, [group]), (qid, group)


def test_more_chunks_only_add_to_the_context():
    ks = [by_condition(n) for n in ("k=1", cs.BASELINE, "k=5", "k=8")]
    for qid in GOLDEN:
        contexts = [c[qid]["context"] for c in ks]
        for shorter, longer in zip(contexts, contexts[1:]):
            assert longer.startswith(shorter) and len(longer) > len(shorter)


# --- Summary ---


def rows(condition, correct):
    return [{"condition": condition, "id": i, "recall": 1.0, "context_chars": 400,
             "answer": "x", "correct": c} for i, c in enumerate(correct)]


def test_fixed_and_broken_are_counted_even_when_the_average_is_unchanged():
    base, wide = cs.summarize(rows(cs.BASELINE, [1, 1, 0, 0]) + rows("k=8", [0, 1, 1, 0]))
    assert base["correct"] == wide["correct"] == 2
    assert (wide["fixed"], wide["broke"], wide["p"]) == ([2], [0], 1.0)
    assert "| m | k=8 | 100 | 1.000 | 2/4 | 0 | 1 | 1 | 1.00 |" in cs.table("m", [base, wide])


def test_an_incomplete_run_is_refused():
    with pytest.raises(ValueError, match="incomplete"):
        cs.summarize(rows(cs.BASELINE, [1, 1]) + rows("k=8", [1]))


# --- Command line ---


def test_default_run_calls_no_llm(monkeypatch):
    monkeypatch.setattr(cs, "ollama_complete", None)
    monkeypatch.setattr(cs, "openai_complete", None)
    assert "120 LLM calls: 15 questions x 8 conditions" in cs.main([])


def test_a_run_must_save_its_answers():
    with pytest.raises(SystemExit):
        cs.main(["--ollama", "m"])


def test_stopped_run_resumes_and_can_be_rescored(monkeypatch, tmp_path):
    out, calls = tmp_path / "a.jsonl", []

    def backend(stop_after=None):
        def complete(messages):
            if len(calls) == stop_after:
                raise ConnectionError("stopped")
            calls.append(messages)
            return "Ollama" if "How can local models" in messages[-1][1] else REFUSAL
        return lambda *args: complete

    monkeypatch.setattr(cs, "ollama_complete", backend(stop_after=50))
    with pytest.raises(ConnectionError):
        cs.main(["--ollama", "m", "--out", str(out)])
    assert len(out.read_text().splitlines()) == 50

    monkeypatch.setattr(cs, "ollama_complete", backend())
    table = cs.main(["--ollama", "m", "--out", str(out)])
    assert len(calls) == len(out.read_text().splitlines()) == 120
    assert table.count("| 1/15 |") == 8

    monkeypatch.setattr(cs, "ollama_complete", None)
    assert cs.main(["--rescore", str(out)]) == table

    # Another output limit can give other answers, so nothing saved is reused.
    monkeypatch.setattr(cs, "ollama_complete", backend())
    cs.main(["--ollama", "m", "--out", str(out), "--max-tokens", "9"])
    assert len(calls) == 240


def test_ollama_is_told_the_window_and_not_to_cut_the_prompt(monkeypatch):
    sent = []

    def urlopen(req, timeout):
        sent.append(json.loads(req.data))
        return io.BytesIO(b'{"message": {"content": "ok"}}')

    monkeypatch.setattr(grounding.urllib.request, "urlopen", urlopen)
    grounding.ollama_complete("m", 5, 999)([("user", "hi")])
    grounding.ollama_complete("m")([("user", "hi")])
    assert sent[0]["truncate"] is False and sent[0]["options"]["num_ctx"] == 999
    assert sent[1]["truncate"] is False and "num_ctx" not in sent[1]["options"]
