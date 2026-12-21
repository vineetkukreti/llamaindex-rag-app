"""Unit tests for app.indexing using a fake index (no llama_index, no network)."""
from types import SimpleNamespace as NS

from app.indexing import format_sources, upsert_documents


class FakeIndex:
    """Mimics VectorStoreIndex.ref_doc_info / delete_ref_doc / insert."""

    def __init__(self):
        self.docs = {}
        self.deleted = []

    @property
    def ref_doc_info(self):
        return {i: NS(metadata=d.metadata) for i, d in self.docs.items()}

    def delete_ref_doc(self, ref_id, delete_from_docstore=False):
        assert delete_from_docstore
        self.deleted.append(ref_id)
        del self.docs[ref_id]

    def insert(self, doc):
        self.docs[doc.id_] = doc


def doc(id_, path, text="x"):
    return NS(id_=id_, text=text, metadata={"file_path": str(path)})


def test_reupload_replaces_instead_of_duplicating(tmp_path):
    idx = FakeIndex()
    a, b = tmp_path / "a.pdf", tmp_path / "b.txt"
    upsert_documents(idx, [doc("a1", a, "v1 p1"), doc("a2", a, "v1 p2"), doc("b1", b)])
    removed = upsert_documents(idx, [doc("a3", a, "v2 p1")])  # new version, fewer pages
    assert removed == 2
    assert sorted(idx.docs) == ["a3", "b1"]  # stale pages gone, other file untouched
    assert idx.docs["a3"].text == "v2 p1"


def test_path_matching_is_normalised(tmp_path):
    idx = FakeIndex()
    upsert_documents(idx, [doc("old", tmp_path / "sub" / ".." / "a.md")])
    assert upsert_documents(idx, [doc("new", tmp_path / "a.md")]) == 1
    assert list(idx.docs) == ["new"]


def test_docs_without_file_path_are_never_deleted(tmp_path):
    idx = FakeIndex()
    idx.insert(NS(id_="manual", text="t", metadata={}))
    upsert_documents(idx, [NS(id_="n", text="t", metadata={})])
    assert sorted(idx.docs) == ["manual", "n"] and idx.deleted == []


def test_format_sources_keeps_zero_score_and_truncates():
    nodes = [NS(text="a" * 600, score=0.0, metadata={"k": 1}),
             NS(text="b", score=0.123456, metadata={}),
             NS(text="c", score=None, metadata={})]
    out = format_sources(nodes)
    assert [s["score"] for s in out] == [0.0, 0.1235, None]
    assert len(out[0]["text"]) == 500 and out[0]["metadata"] == {"k": 1}
