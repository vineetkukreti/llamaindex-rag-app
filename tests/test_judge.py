import pytest

from evals.judge import JUDGE_PROMPT, LexicalJudge, LLMJudge, agreement_report, cohen_kappa, confusion
from evals.run_bench import load_golden
from evals.run_judge import HERE, main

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
    assert r["kappa"] == pytest.approx(0.342, abs=1e-3)
    assert r["tp"] == 9 and r["fn"] == 3


def test_run_judge_offline_table(capsys):
    out = main([])
    assert "lexical@0.8" in out and "llm" not in out


def test_bootstrap_ci_brackets_point_estimate_and_is_seeded():
    from evals.judge import bootstrap_kappa_ci

    a = [True] * 25 + [True] * 10 + [False] * 5 + [False] * 10
    b = [True] * 25 + [False] * 10 + [True] * 5 + [False] * 10
    k = cohen_kappa(a, b)
    lo, hi = bootstrap_kappa_ci(a, b, n_boot=500, seed=1)
    assert -1.0 <= lo <= k <= hi <= 1.0
    assert hi - lo > 0.1  # n=50 cannot pin kappa down tightly
    assert bootstrap_kappa_ci(a, b, n_boot=500, seed=1) == (lo, hi)
    # perfect agreement on every resample -> degenerate interval at 1.0
    assert bootstrap_kappa_ci([True, False] * 10, [True, False] * 10, n_boot=200) == (1.0, 1.0)


def test_bootstrap_ci_invalid_inputs():
    from evals.judge import bootstrap_kappa_ci

    with pytest.raises(ValueError):
        bootstrap_kappa_ci([True], [True, False])
    with pytest.raises(ValueError):
        bootstrap_kappa_ci([True], [True], n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_kappa_ci([True], [True], alpha=1.5)


def test_report_includes_kappa_ci():
    r = agreement_report(LABELS, LexicalJudge(0.8), n_boot=300)
    lo, hi = r["kappa_ci"]
    assert lo <= r["kappa"] <= hi
