"""Idempotent ingestion: sync logic on a fake index, then real LlamaIndex."""

from types import SimpleNamespace

import pytest

from app.ingest import list_source_files, sync_file


class FakeIndex:
    def __init__(self):
        self.docs = {}
        self.inserts = 0
        self.fail = False

    @property
    def ref_doc_info(self):
        return {i: SimpleNamespace(metadata=d.metadata) for i, d in self.docs.items()}

    def insert(self, doc):
        if self.fail:
            raise RuntimeError("embedding API down")
        self.inserts += 1
        self.docs[doc.id_] = doc

    def delete_ref_doc(self, doc_id, delete_from_docstore=False):
        assert delete_from_docstore
        del self.docs[doc_id]

    def texts(self):
        return sorted(d.text for d in self.docs.values())


def load(path):
    """One document per line, like one document per PDF page."""
    return [
        SimpleNamespace(id_="random", text=t, metadata={"file_path": str(path)})
        for t in path.read_text().splitlines()
    ]


def sync(index, path, root):
    return sync_file(index, load(path), path, root)


def test_resync_of_unchanged_file_inserts_nothing(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("p1\np2")
    assert sync(index, f, tmp_path) == "added"
    assert sync(index, f, tmp_path) == "unchanged"
    assert index.inserts == 2 and index.texts() == ["p1", "p2"]


def test_edit_replaces_old_version_and_drops_removed_pages(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("p1\np2\np3")
    sync(index, f, tmp_path)
    f.write_text("new")
    assert sync(index, f, tmp_path) == "updated"
    assert index.texts() == ["new"]


def test_failed_insert_keeps_old_version_and_retry_recovers(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("old")
    sync(index, f, tmp_path)
    f.write_text("new")
    index.fail = True
    with pytest.raises(RuntimeError):
        sync(index, f, tmp_path)
    assert index.texts() == ["old"]
    index.fail = False
    assert sync(index, f, tmp_path) == "updated"
    assert index.texts() == ["new"]


def test_unparseable_file_keeps_indexed_version(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("good")
    sync(index, f, tmp_path)
    f.write_text("corrupt")
    assert sync_file(index, [], f, tmp_path) == "failed"
    assert index.texts() == ["good"]


def test_legacy_random_id_duplicates_are_replaced(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("p1")
    for i in range(2):
        index.docs[f"uuid-{i}"] = load(f)[0]
    assert sync(index, f, tmp_path) == "updated"
    assert index.texts() == ["p1"]


def test_other_files_are_untouched_even_with_hash_in_name(tmp_path):
    a, b, index = tmp_path / "a.txt", tmp_path / "a.txt#b.txt", FakeIndex()
    a.write_text("same")
    b.write_text("same")
    assert [sync(index, p, tmp_path) for p in (a, b)] == ["added", "added"]
    a.write_text("edited")
    sync(index, a, tmp_path)
    assert index.texts() == ["edited", "same"]


def test_moved_project_directory_does_not_duplicate(tmp_path):
    index = FakeIndex()
    for name, want in (("old", "added"), ("new", "unchanged")):
        root = tmp_path / name
        root.mkdir()
        (root / "a.txt").write_text("p1")
        assert sync(index, root / "a.txt", root) == want


def test_list_source_files_filters(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.txt", "sub/b.MD", "skip.txt", ".hidden.txt", "c.exe"):
        (tmp_path / name).write_text("x")
    got = list_source_files(tmp_path, {".txt", ".md"}, skip=[tmp_path / "skip.txt"])
    assert got == [tmp_path / "a.txt", tmp_path / "sub" / "b.MD"]


# --- Integration with real LlamaIndex (mock embeddings, no network) ---


@pytest.fixture
def rag(tmp_path, monkeypatch):
    core = pytest.importorskip("llama_index.core")
    for mod in ("llama_index.llms.openai", "llama_index.embeddings.openai", "dotenv"):
        pytest.importorskip(mod)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    import app.rag as rag

    monkeypatch.setattr(core.Settings, "_embed_model", core.MockEmbedding(embed_dim=8))
    monkeypatch.setattr(rag, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(rag, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(rag, "_index", None)
    rag.DATA_DIR.mkdir()
    return rag


def stored(rag):
    """(docstore texts, vector count): the two must never drift apart."""
    index = rag.get_index()
    return (
        sorted(n.text for n in index.docstore.docs.values()),
        len(index.vector_store.data.embedding_dict),
    )


def test_real_index_upload_cycle_survives_reload(rag):
    seed, f = rag.DATA_DIR / "seed.txt", rag.DATA_DIR / "a.txt"
    seed.write_text("seed text")
    f.write_text("version one")

    # Cold index: the upload is already in DATA_DIR but must be indexed once.
    assert rag.add_documents([f, f]) == {"added": 1, "updated": 0, "unchanged": 0, "failed": 0}
    assert stored(rag) == (["seed text", "version one"], 2)

    rag._index = None  # simulate a restart: state must come from disk
    assert rag.add_documents([f, seed]) == {"added": 0, "updated": 0, "unchanged": 2, "failed": 0}

    f.write_text("version two")
    assert rag.add_documents([f]) == {"added": 0, "updated": 1, "unchanged": 0, "failed": 0}
    rag._index = None
    assert stored(rag) == (["seed text", "version two"], 2)


def test_real_index_heals_legacy_duplicates(rag):
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    f = rag.DATA_DIR / "a.txt"
    f.write_text("hello")
    docs = [d for _ in range(2) for d in SimpleDirectoryReader(input_files=[str(f)]).load_data()]
    VectorStoreIndex.from_documents(docs).storage_context.persist(str(rag.STORAGE_DIR))
    assert stored(rag) == (["hello", "hello"], 2)

    assert rag.add_documents([f])["updated"] == 1
    assert stored(rag) == (["hello"], 1)


def test_real_index_corrupt_pdf_keeps_previous_version(rag):
    pytest.importorskip("pypdf")
    f = rag.DATA_DIR / "doc.pdf"
    f.write_bytes(b"not a pdf")
    good = rag.assign_ids([rag.Document(text="good page", metadata={"file_path": str(f)})], f, rag.DATA_DIR)
    rag._index = rag.VectorStoreIndex.from_documents(good)
    f.write_bytes(b"corrupt re-upload")
    assert rag.add_documents([f]) == {"added": 0, "updated": 0, "unchanged": 0, "failed": 1}
    assert stored(rag) == (["good page"], 1)
