from collections import Counter

import pytest

from evals import run_judge
from evals.judge import JUDGE_PROMPT, LexicalJudge, LLMJudge, agreement_report, cohen_kappa, confusion
from evals.run_bench import load_golden
from evals.run_judge import HERE, _label, kind_report, main

LABELS = load_golden(HERE / "judge_labels.jsonl")


def test_kappa_known_values():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # p_o = 0.5, p_e = 0.5 -> chance-level agreement
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    # perfect disagreement on balanced labels
    assert cohen_kappa([True, False], [False, True]) == -1.0
    # p_o = 0.7; marginals 0.7/0.6 -> p_e = 0.54; kappa = 0.16/0.46
    a = [True] * 25 + [True] * 10 + [False] * 5 + [False] * 10
    b = [True] * 25 + [False] * 10 + [True] * 5 + [False] * 10
    assert cohen_kappa(a, b) == pytest.approx(0.16 / 0.46)


def test_kappa_degenerate_and_invalid():
    assert cohen_kappa([True, True], [True, True]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([True], [True, False])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_confusion_treats_unfaithful_as_positive():
    c = confusion([False, False, True, True], [False, True, False, True])
    assert c == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}


def test_lexical_judge_basic():
    j = LexicalJudge(0.8)
    ctx = "Reranking improves precision at the cost of extra latency."
    assert j.judge("Reranking improves precision.", ctx)
    assert not j.judge("Reranking improves recall dramatically for free.", ctx)
    # each sentence is checked independently
    assert not j.judge("Reranking improves precision. It uses Kubernetes clusters.", ctx)
    with pytest.raises(ValueError):
        LexicalJudge(0)


def test_llm_judge_with_stub_never_calls_network():
    prompts = []

    def stub(prompt: str) -> str:
        prompts.append(prompt)
        return "UNFAITHFUL." if "Milvus" in prompt else " faithful\nbecause..."

    j = LLMJudge(stub)
    assert j.judge("Chroma is supported.", "Chroma, Qdrant")
    assert not j.judge("Milvus is supported.", "Chroma, Qdrant")
    assert prompts[0] == JUDGE_PROMPT.format(context="Chroma, Qdrant", answer="Chroma is supported.")
    with pytest.raises(ValueError):
        LLMJudge(lambda p: "maybe").judge("x", "y")
    with pytest.raises(ValueError):
        LLMJudge(lambda p: "").judge("x", "y")


def test_label_set_shape():
    assert len(LABELS) == 30
    assert len({i["id"] for i in LABELS}) == 30
    assert sum(i["human_faithful"] for i in LABELS) == 18
    assert all(i["answer"] and i["context"] and i["note"] for i in LABELS)


def test_table_answers_can_be_checked_against_their_passage():
    """Without the headings, nothing says what the numbers in a row mean."""
    table = [i for i in LABELS if "|" in i["context"]]
    assert [i["id"] for i in table] == ["j28", "j29", "j30"]
    assert all("Dimensions" in i["context"] and "Price per 1M tokens" in i["context"] for i in table)


def test_perfect_judge_scores_kappa_one():
    class Oracle:
        def __init__(self):
            self.it = iter(LABELS)

        def judge(self, answer, context):
            return next(self.it)["human_faithful"]

    r = agreement_report(LABELS, Oracle())
    assert r["kappa"] == 1.0 and r["fn"] == r["fp"] == 0


def test_lexical_baseline_regression_floor():
    """Frozen numbers reported in the README; change both together."""
    r = agreement_report(LABELS, LexicalJudge(0.8))
    assert r["kappa"] == pytest.approx(0.384, abs=1e-3)
    assert r["tp"] == 8 and r["fn"] == 4


def test_run_judge_offline_table(capsys):
    out = main([])
    assert "lexical@0.8" in out and "llm" not in out


HARD = load_golden(HERE / "judge_hard.jsonl")
FAITHFUL_KINDS = {"copied", "reworded", "table lookup"}
UNFAITHFUL_KINDS = {"wrong detail", "contradiction", "half-supported"}


def test_every_label_has_a_kind_that_matches_it():
    for i in LABELS + HARD:
        assert i["kind"] in (FAITHFUL_KINDS if _label(i) else UNFAITHFUL_KINDS), i["id"]


def test_hard_set_pairs_two_answers_per_corpus_passage():
    corpus = " ".join(" ".join(p.read_text().split()) for p in sorted((HERE / "corpus").iterdir()))
    assert len(HARD) == len({i["id"] for i in HARD}) == 20
    for good, bad in zip(HARD[::2], HARD[1::2]):
        assert good["context"] == bad["context"]
        assert " ".join(good["context"].split()) in corpus
        assert (good["kind"], bad["kind"]) == ("reworded", "half-supported")


def test_drafted_labels_are_not_presented_as_human():
    assert all("human_faithful" not in i and "AI" in i["labelled_by"] for i in HARD)
    with pytest.raises(KeyError):  # so they cannot end up in kappa or the calibration
        agreement_report(HARD, LexicalJudge())


def test_kind_report_exposes_a_judge_that_passes_everything():
    class Yes:
        def judge(self, answer, context):
            return True

    items = [
        {"answer": "a", "context": "c", "human_faithful": False, "kind": "contradiction"},
        {"answer": "b", "context": "c", "human_faithful": True, "kind": "copied"},
        {"answer": "d", "context": "c", "faithful": True, "kind": "copied"},
        {"answer": "e", "context": "c", "human_faithful": True},
    ]
    r = kind_report(items, Yes())
    assert r == {(True, "copied"): (2, 2), (True, "unspecified"): (1, 1), (False, "contradiction"): (0, 1)}
    assert list(r)[-1] == (False, "contradiction")


def test_kind_counts_add_up_to_the_overall_accuracy():
    for t in (0.6, 0.8, 1.0):
        by_kind = kind_report(LABELS, LexicalJudge(t)).values()
        r = agreement_report(LABELS, LexicalJudge(t))
        assert sum(n for _, n in by_kind) == 30
        assert sum(right for right, _ in by_kind) == r["tp"] + r["tn"]


def test_lexical_judge_fails_every_reworded_answer():
    """Frozen numbers reported in the README; change both together."""
    judge = LexicalJudge(0.8)
    assert kind_report(LABELS, judge)[True, "copied"] == (11, 14)
    assert kind_report(HARD, judge) == {(True, "reworded"): (0, 10), (False, "half-supported"): (9, 10)}


def test_ollama_judge_is_called_once_per_answer(monkeypatch):
    prompts = []

    def fake(model):
        assert model == "tiny"
        return lambda messages: prompts.append(messages) or "FAITHFUL"

    monkeypatch.setattr(run_judge, "ollama_complete", fake)
    out = main(["--ollama", "tiny"])
    assert len(prompts) == 50  # the main set appears in two tables but is judged once
    assert "| tiny | 30 | 0.600 | 0.000 | 0 | 12 | 0 |" in out
    assert "| hard | unfaithful | half-supported | 4/10 | 9/10 | 10/10 | 2/10 | 0/10 |" in out


def test_swap_pairs_preserve_words_and_include_equivalent_reorderings():
    items = load_golden(HERE / "judge_swapped.jsonl")
    assert len({item["id"] for item in items}) == len(items) == 56
    for original, swapped in zip(items[::2], items[1::2]):
        assert original["id"].removesuffix("-original") == swapped["id"].removesuffix("-swapped")
        assert original["context"] == swapped["context"]
        assert original["kind"] == swapped["kind"]
        assert original["answer"] != swapped["answer"]
        original_words, swapped_words = (
            Counter(item["answer"].rstrip(".").lower().split()) for item in (original, swapped)
        )
        assert original_words == swapped_words
        assert original["faithful"] is True
        assert swapped["faithful"] is (swapped["kind"] == "order-independent")
    assert all("human_faithful" not in item for item in items)


def test_swap_challenge_is_opt_in_and_preserves_main_agreement(monkeypatch):
    prompts = []

    def fake(model):
        return lambda messages: prompts.append(messages) or "FAITHFUL"

    monkeypatch.setattr(run_judge, "ollama_complete", fake)
    baseline = main([])
    assert "| swapped |" not in baseline
    out = main(["--swapped", "--ollama", "tiny"])
    assert out.splitlines()[2:6] == baseline.splitlines()[2:6]
    assert len(prompts) == 106
    for kind in ("assigned value", "direction", "comparison", "sequence"):
        assert f"| swapped | faithful | {kind} | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |" in out
        assert f"| swapped | unfaithful | {kind} | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |" in out
    assert "| swapped | faithful | order-independent | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |" in out
