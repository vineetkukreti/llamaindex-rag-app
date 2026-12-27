"""The SciFact benchmark, on a tiny stand-in archive. No downloads, no API calls."""
import hashlib
import io
import json
import math
import zipfile

import pytest

from evals import scifact
from evals.retriever import BM25Retriever
from evals.scifact import cached, fetch_archive, fuse, load_dataset, main, ndcg, paired_interval, recall, report

DOCS = {"d1": "cats purr softly", "d2": "dogs bark loudly", "d3": "fish swim quietly"}


def archive(judged=(("q1", "d1", 1), ("q2", "d2", 1), ("q2", "d3", 0))) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("scifact/corpus.jsonl", "\n".join(
            json.dumps({"_id": i, "title": f"Title {i}", "text": t}) for i, t in DOCS.items()))
        z.writestr("scifact/queries.jsonl", "\n".join(
            json.dumps({"_id": q, "text": t}) for q, t in
            [("q1", "do cats purr"), ("q2", "do dogs bark"), ("train-only", "do fish swim")]))
        z.writestr("scifact/qrels/test.tsv", "query-id\tcorpus-id\tscore\n" + "\n".join(
            "\t".join(map(str, row)) for row in judged))
    return buffer.getvalue()


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network call")
    monkeypatch.setattr(scifact.urllib.request, "urlopen", refuse)


def test_dataset_keeps_only_judged_queries_and_positive_labels():
    docs, queries, relevant = load_dataset(archive())
    assert docs["d1"] == "Title d1\ncats purr softly"
    assert queries == {"q1": "do cats purr", "q2": "do dogs bark"}
    assert relevant == {"q1": {"d1"}, "q2": {"d2"}}


def test_dataset_rejects_labels_for_missing_documents():
    with pytest.raises(ValueError, match="unknown document gone"):
        load_dataset(archive([("q1", "gone", 1)]))


def test_archive_is_not_downloaded_unless_asked(tmp_path, no_network):
    with pytest.raises(SystemExit, match="--download"):
        fetch_archive(tmp_path, download=False)


def test_unexpected_archive_is_refused_and_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(scifact.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"tampered"))
    with pytest.raises(SystemExit, match="SHA-256"):
        fetch_archive(tmp_path, download=True)
    assert list(tmp_path.iterdir()) == []


def test_default_run_sends_nothing(no_network, capsys):
    assert "Nothing was sent" in main([])


def test_recall_counts_documents_not_chunks():
    ranked = ["a", "a", "b", "c"]  # two chunks of the same document
    assert recall(ranked, {"a", "c"}, 2) == 0.5
    assert recall(ranked, {"a", "c"}, 4) == 1.0


def test_ndcg_by_hand():
    assert ndcg(["a", "b"], {"a"}) == 1.0
    assert ndcg(["b", "a"], {"a"}) == pytest.approx(1 / math.log2(3))
    # A second chunk of "b" does not push "a" down a rank.
    assert ndcg(["b", "b", "a"], {"a"}) == pytest.approx(1 / math.log2(3))
    assert ndcg(["x", "a", "b"], {"a", "b"}) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    assert ndcg(["b", "a"], {"a"}, k=1) == 0.0


def test_fusion_rewards_agreement():
    # 2 is second in both lists, which beats being first in only one.
    assert fuse([[1, 2], [3, 2]]) == [2, 1, 3]


def test_paired_interval_uses_the_pairing():
    hard_and_easy = [0.0, 1.0] * 50
    # The scores vary a lot between queries, but the difference never does.
    diff, low, high = paired_interval([x + 0.1 for x in hard_and_easy], hard_and_easy)
    assert (diff, low, high) == pytest.approx((0.1, 0.1, 0.1))

    mixed = [1.0] * 30 + [-1.0] * 10 + [0.0] * 60
    diff, low, high = paired_interval(mixed, [0.0] * 100)
    # Normal approximation: 0.2 +/- 1.96 * 0.6 / sqrt(100)
    assert (diff, low, high) == pytest.approx((0.2, 0.082, 0.318), abs=0.025)
    assert paired_interval(mixed, [0.0] * 100) == (diff, low, high)


def test_report_scores_each_ranker():
    out = report({"good": [["d1"], ["d2"]], "bad": [["d2"], ["d2"]]}, [{"d1"}, {"d2"}], baseline="good")
    assert "| good | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |" in out
    assert "| bad | 0.500 |" in out
    assert "| bad minus good, k=1 | -0.500 |" in out
    assert "| good: k=3 minus k=1 | +0.000 |" in out


def test_bm25_positions_match_the_retrieved_text():
    bm25 = BM25Retriever(list(DOCS.values()))
    assert [(bm25.chunks[i], s) for i, s in bm25.rank("dogs bark", 3)] == bm25.retrieve("dogs bark", 3)


def test_vectors_are_cached_per_model_and_text(tmp_path):
    pytest.importorskip("numpy")
    calls = []

    def embed(texts):
        calls.append(texts)
        return [[float(len(t))] for t in texts]

    assert cached(embed, "m1", tmp_path)(["a", "bb"]).tolist() == [[1.0], [2.0]]
    assert cached(embed, "m1", tmp_path)(["a", "bb"]).tolist() == [[1.0], [2.0]]
    assert len(calls) == 1
    cached(embed, "m2", tmp_path)(["a", "bb"])
    cached(embed, "m1", tmp_path)(["bb", "a"])
    assert len(calls) == 3


def test_full_run_through_real_llamaindex(tmp_path, monkeypatch, no_network, capsys):
    pytest.importorskip("llama_index.core")
    data = archive()
    (tmp_path / "scifact.zip").write_bytes(data)
    monkeypatch.setattr(scifact, "SHA256", hashlib.sha256(data).hexdigest())

    def embed(texts):  # one dimension per topic, so the right document is known
        return [[float(w in t) for w in ("cats", "dogs", "fish")] for t in texts]

    monkeypatch.setattr(scifact, "fastembed_model", lambda name: (embed, embed))
    out = main(["--fastembed", "stub", "--cache", str(tmp_path)])
    assert "3 documents, 3 chunks, 2 queries" in out
    for ranker in ("BM25", "dense", "hybrid"):
        assert f"| {ranker} | 1.000 |" in out


def test_eval_corpus_is_too_small_for_the_app_default():
    """Why SciFact is needed: top_k=3 returns the repo's whole eval corpus."""
    pytest.importorskip("llama_index.core")
    from evals.retriever import load_corpus
    from evals.run_bench import HERE

    assert len(scifact.split(dict(load_corpus(HERE / "corpus")))) == 3
