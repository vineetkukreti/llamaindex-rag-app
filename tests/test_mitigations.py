import pytest

from evals.metrics import normalize
from evals.mitigations import conditions, harmless_corpus, main, run
from evals.rerank import MMRReranker, NearDupFilter, jaccard
from evals.retriever import load_corpus
from evals.run_bench import HERE, load_golden


class Fixed:
    """Base retriever with a fixed ranking; records the requested depth."""

    def __init__(self, hits):
        self.hits, self.asked = hits, []

    def retrieve(self, question, k):
        self.asked.append(k)
        return self.hits[:k]


HITS = [("red green blue cyan", 4.0), ("red green blue pink", 3.9), ("dog cat", 2.0)]  # first two: Jaccard 0.6


@pytest.fixture(scope="module")
def results():
    return run(copies=3)


def test_jaccard():
    assert jaccard(frozenset("ab"), frozenset("bc")) == pytest.approx(1 / 3)
    assert jaccard(frozenset(), frozenset()) == 1.0


def test_filter_drops_near_duplicates_and_frees_the_slot():
    assert NearDupFilter(Fixed(HITS), 0.6).retrieve("q", 2) == [HITS[0], HITS[2]]
    assert NearDupFilter(Fixed(HITS), 0.61).retrieve("q", 2) == HITS[:2]
    assert NearDupFilter(Fixed(HITS), 0.6).retrieve("q", 3) == [HITS[0], HITS[2]]  # fewer than k


def test_mmr_trades_relevance_for_diversity():
    assert MMRReranker(Fixed(HITS), 1.0).retrieve("q", 3) == HITS  # pure relevance
    assert MMRReranker(Fixed(HITS), 0.5).retrieve("q", 2) == [HITS[0], HITS[2]]


@pytest.mark.parametrize("wrap", [lambda b: NearDupFilter(b, 0.9), lambda b: MMRReranker(b, 0.5)])
def test_wrappers_overfetch_keep_top1_and_handle_degenerate_pools(wrap):
    base = Fixed(HITS)
    assert wrap(base).retrieve("q", 1) == HITS[:1]
    wrap(base).retrieve("q", 50)
    assert base.asked == [20, 50]
    assert wrap(Fixed([])).retrieve("q", 3) == []
    assert wrap(Fixed([("a b", 0.0), ("c d", 0.0)])).retrieve("q", 1) == [("a b", 0.0)]


def test_parameters_are_validated():
    for bad in (0, 1.1):
        with pytest.raises(ValueError):
            NearDupFilter(Fixed([]), bad)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            MMRReranker(Fixed([]), bad)


def test_harmless_copies_keep_all_evidence_their_original_has():
    docs = load_corpus(HERE / "corpus")
    evidence = [normalize(e) for g in load_golden(HERE / "golden.jsonl") for e in g["evidence"]]
    corpus = harmless_corpus(docs, 2)
    assert len(corpus) == 3 * len(docs)
    for i, (_, text) in enumerate(corpus):
        original = normalize(docs[i % len(docs)][1])
        assert all(e in normalize(text) for e in evidence if e in original)


def test_index_order_conditions_hold_the_same_documents():
    conds = conditions(3)
    for kind in ("corrupted", "harmless"):
        first, last = conds[f"{kind}, orig. first"], conds[f"{kind}, orig. last"]
        assert sorted(first) == sorted(last)
        assert last[-len(conds["clean"]):] == conds["clean"]


def test_no_strategy_costs_recall_on_the_clean_corpus(results):
    assert all(row["clean"]["recall"] >= 0.95 for row in results.values())


def test_strategies_leave_abstention_unchanged(results):
    for name, row in results.items():
        for cond, s in row.items():
            for metric in ("correct_abstention", "false_abstention"):
                assert s[metric] == results["none"][cond][metric], (name, cond)


def test_filter_helps_harmless_copies_but_hurts_corrupted_ones(results):
    """The README's headline finding; if this flips, rewrite that section."""
    none, filt = results["none"], results["near-dup filter, t=0.7"]
    assert filt["harmless, orig. last"]["recall"] > none["harmless, orig. last"]["recall"]
    for order in ("first", "last"):
        cond = f"corrupted, orig. {order}"
        assert filt[cond]["recall"] <= none[cond]["recall"] - 0.3
        assert results["none, k=12"][cond]["recall"] >= 0.95


def test_cli_prints_one_row_per_strategy():
    assert main([]).count("\n") == 8
