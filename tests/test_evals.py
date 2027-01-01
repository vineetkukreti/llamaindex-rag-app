import json
from pathlib import Path

import pytest

from evals.metrics import abstention_scores, percentile, recall_at_k, reciprocal_rank, relevance_flags
from evals.retriever import BM25Retriever, chunk_text, load_corpus
from evals.run_bench import HERE, evaluate, load_golden, main


def test_relevance_is_case_and_whitespace_insensitive():
    assert relevance_flags(["Foo  BAR baz", "nope"], ["foo bar"]) == [True, False]


def test_recall_counts_each_evidence_string():
    chunks = ["alpha beta", "gamma", "delta"]
    assert recall_at_k(chunks, ["alpha", "delta"], k=1) == 0.5
    assert recall_at_k(chunks, ["alpha", "delta"], k=3) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(chunks, [], k=3)


def test_reciprocal_rank():
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False, False]) == 0.0


def test_percentile_nearest_rank():
    vals = list(range(1, 101))
    assert percentile(vals, 50) == 50
    assert percentile(vals, 95) == 95
    assert percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_abstention_scores():
    rows = [{"answerable": False, "abstained": True}, {"answerable": False, "abstained": False},
            {"answerable": True, "abstained": True}, {"answerable": True, "abstained": False}]
    assert abstention_scores(rows) == {"correct_abstention": 0.5, "false_abstention": 0.5}


def test_chunker_respects_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_text(text, size=50, overlap=10)
    assert all(len(c) <= 50 for c in chunks)
    assert chunks[1].split()[0] in chunks[0].split()  # overlap carried forward
    assert " ".join(chunks).split()[-1] == "w199"
    with pytest.raises(ValueError):
        chunk_text(text, size=10, overlap=10)


def test_bm25_ranks_matching_chunk_first_and_is_deterministic():
    r = BM25Retriever(["cats purr softly", "dogs bark loudly", "fish swim"])
    assert r.retrieve("why do dogs bark", 1)[0][0] == "dogs bark loudly"
    assert r.retrieve("unrelated zebra", 3) == r.retrieve("unrelated zebra", 3)
    assert all(s == 0 for _, s in r.retrieve("unrelated zebra", 3))


def test_golden_set_is_well_formed_and_grounded():
    golden = load_golden(HERE / "golden.jsonl")
    corpus = " ".join(t for _, t in load_corpus(HERE / "corpus")).lower()
    assert len({g["id"] for g in golden}) == len(golden)
    assert sum(g["slice"] == "unanswerable" for g in golden) >= 5
    assert any(g["slice"] == "table" for g in golden)
    for g in golden:
        assert (g["slice"] == "unanswerable") == (not g["evidence"])
        for e in g["evidence"]:  # every gold span must exist verbatim in the corpus
            assert " ".join(e.lower().split()) in " ".join(corpus.split()), g["id"]


def test_golden_regression_floor():
    """Frozen-set regression guard: the baseline must not silently degrade."""
    docs = load_corpus(HERE / "corpus")
    chunks = [c for _, t in docs for c in chunk_text(t, 400, 60)]
    s = evaluate(BM25Retriever(chunks), load_golden(HERE / "golden.jsonl"), k=3, threshold=3.0)["summary"]
    assert s["recall@3"] >= 0.95
    assert s["mrr"] >= 0.9
    assert s["correct_abstention"] >= 0.8


def test_evaluate_counts_first_evidence_hit_once_per_answerable_question():
    class StubRetriever:
        def retrieve(self, question, k):
            hits = {
                "first": [("alpha", 5.0), ("beta", 4.0)],
                "deeper": [("irrelevant", 5.0), ("alpha", 4.0), ("beta", 3.0)],
                "miss": [],
                "unanswerable": [("alpha", 5.0)],
            }
            return hits[question][:k]

    golden = [
        {"id": question, "question": question, "slice": "test", "evidence": evidence}
        for question, evidence in [
            ("first", ["alpha", "beta"]),
            ("deeper", ["alpha", "beta"]),
            ("miss", ["alpha"]),
            ("unanswerable", []),
        ]
    ]

    result = evaluate(StubRetriever(), golden, k=3, threshold=3.0)
    assert result["summary"]["first"] == 1
    assert result["summary"]["answerable"] == 3
    assert [row["first_rank"] for row in result["rows"][:3]] == [1, 2, None]
    assert "first_rank" not in result["rows"][3]
    assert result["summary"]["recall@3"] == pytest.approx(2 / 3)
    assert result["summary"]["mrr"] == 0.5


def test_bench_cli_prints_table(capsys):
    report = main([])
    assert report.count("\n") == 4 and "recall@3" in report
    assert "| first |" in report
    row = next(line for line in report.splitlines() if line.startswith("| 400/60 |"))
    assert "| 1.000 | 13/15 |" in row
    assert row.endswith("| q02 (#2), q04 (#2) |")
    assert capsys.readouterr().out == report + "\n"
