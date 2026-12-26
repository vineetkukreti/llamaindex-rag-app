"""Idempotent ingestion: sync logic on a fake index, then real LlamaIndex."""

from types import SimpleNamespace

import pytest

from app.ingest import DataDirEmptyError, list_source_files, remove_key, remove_missing, sync_file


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


def test_remove_missing_drops_deleted_and_unattributable_entries(tmp_path):
    a, b, index = tmp_path / "a.txt", tmp_path / "b.txt", FakeIndex()
    for f in (a, b):
        f.write_text(f.name)
        sync(index, f, tmp_path)
    # Legacy random IDs: one for a file that still exists, one for a deleted
    # file, and one that records no file at all.
    index.docs["uuid-1"] = SimpleNamespace(text="legacy b", metadata={"file_path": str(b)})
    index.docs["uuid-2"] = SimpleNamespace(
        text="legacy gone", metadata={"file_path": str(tmp_path / "gone.txt")}
    )
    index.docs["uuid-3"] = SimpleNamespace(text="no source", metadata=None)

    assert remove_missing(index, [b], tmp_path) is True
    assert index.texts() == ["b.txt", "legacy b"]
    assert remove_missing(index, [b], tmp_path) is False


def test_remove_missing_refuses_to_wipe_everything(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    assert remove_missing(index, [], tmp_path) is False  # nothing to lose
    f.write_text("p1")
    sync(index, f, tmp_path)
    with pytest.raises(DataDirEmptyError):
        remove_missing(index, [], tmp_path)
    assert index.texts() == ["p1"]


def test_remove_key_only_touches_that_file(tmp_path):
    a, b, index = tmp_path / "a.txt", tmp_path / "a.txt#b.txt", FakeIndex()
    for f in (a, b):
        f.write_text(f.name)
        sync(index, f, tmp_path)
    assert remove_key(index, "a.txt", tmp_path) is True
    assert remove_key(index, "a.txt", tmp_path) is False
    assert index.texts() == ["a.txt#b.txt"]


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
    assert saved_bytes(rag).count(b"hello") == 2

    assert stored(rag) == (["hello"], 1)  # healed on load
    assert saved_bytes(rag).count(b"hello") == 1
    assert rag.add_documents([f])["unchanged"] == 1


def test_real_index_corrupt_pdf_keeps_previous_version(rag):
    pytest.importorskip("pypdf")
    f = rag.DATA_DIR / "doc.pdf"
    f.write_bytes(b"not a pdf")
    good = rag.assign_ids([rag.Document(text="good page", metadata={"file_path": str(f)})], f, rag.DATA_DIR)
    rag._index = rag.VectorStoreIndex.from_documents(good)
    f.write_bytes(b"corrupt re-upload")
    assert rag.add_documents([f]) == {"added": 0, "updated": 0, "unchanged": 0, "failed": 1}
    assert stored(rag) == (["good page"], 1)


def saved_bytes(rag):
    return b"".join(p.read_bytes() for p in rag.STORAGE_DIR.rglob("*") if p.is_file())


def build(rag, **files):
    """Index ``name="text"`` as name.txt, then simulate a restart."""
    for name, text in files.items():
        (rag.DATA_DIR / f"{name}.txt").write_text(text)
    rag.get_index()
    for text in files.values():
        assert text.encode() in saved_bytes(rag)
    rag._index = None


def break_embeddings(monkeypatch):
    from llama_index.core import MockEmbedding

    def down(*args, **kwargs):
        raise RuntimeError("embedding API down")

    for method in ("_get_text_embedding", "_get_text_embeddings"):
        monkeypatch.setattr(MockEmbedding, method, down)


def test_real_index_restart_matches_data_dir(rag):
    build(rag, a="alpha secret", b="beta text", c="gamma old")
    (rag.DATA_DIR / "a.txt").unlink()
    (rag.DATA_DIR / "c.txt").write_text("gamma new")
    (rag.DATA_DIR / "d.txt").write_text("delta text")

    want = (["beta text", "delta text", "gamma new"], 3)
    assert stored(rag) == want
    saved = saved_bytes(rag)
    assert b"alpha secret" not in saved and b"a.txt" not in saved and b"gamma old" not in saved
    assert b"delta text" in saved

    rag._index = None
    assert stored(rag) == want


def test_real_index_restart_without_changes_embeds_nothing(rag, monkeypatch):
    build(rag, a="alpha", b="beta")
    break_embeddings(monkeypatch)
    assert stored(rag) == (["alpha", "beta"], 2)


def test_real_index_forgets_deleted_file_even_if_embedding_is_down(rag, monkeypatch):
    build(rag, a="alpha secret", b="beta text")
    (rag.DATA_DIR / "a.txt").unlink()
    (rag.DATA_DIR / "c.txt").write_text("gamma text")
    with monkeypatch.context() as m:
        break_embeddings(m)
        with pytest.raises(RuntimeError, match="embedding API down"):
            rag.get_index()
    assert b"alpha secret" not in saved_bytes(rag)
    assert stored(rag) == (["beta text", "gamma text"], 2)  # the next call recovers


@pytest.mark.parametrize("folder_exists", [True, False])
def test_real_index_is_not_wiped_when_data_dir_is_empty(rag, folder_exists):
    build(rag, a="alpha")
    (rag.DATA_DIR / "a.txt").unlink()
    if not folder_exists:
        rag.DATA_DIR.rmdir()
    before = saved_bytes(rag)
    for _ in range(2):  # refusing must not leave a half-loaded index behind
        with pytest.raises(DataDirEmptyError):
            rag.query("anything")
    assert saved_bytes(rag) == before
    assert rag.list_documents() == [{"name": "a.txt", "on_disk": False, "indexed": True}]


@pytest.mark.parametrize("restarted", [True, False])
def test_real_delete_document_needs_no_embeddings(rag, monkeypatch, restarted):
    build(rag, a="alpha secret", b="beta text")
    if not restarted:
        rag.get_index()
    break_embeddings(monkeypatch)
    assert rag.delete_document("a.txt") is True
    assert not (rag.DATA_DIR / "a.txt").exists()
    assert b"alpha secret" not in saved_bytes(rag)
    assert stored(rag) == (["beta text"], 1)
    assert rag.delete_document("a.txt") is False


def test_real_delete_last_document_leaves_a_loadable_empty_index(rag):
    build(rag, a="alpha")
    assert rag.delete_document("a.txt") is True
    assert stored(rag) == ([], 0)
    rag._index = None
    assert stored(rag) == ([], 0)
    assert rag.list_documents() == []


def test_real_delete_of_file_already_removed_by_hand(rag):
    build(rag, a="alpha", b="beta")
    rag.get_index()
    (rag.DATA_DIR / "a.txt").unlink()
    assert rag.list_documents()[0] == {"name": "a.txt", "on_disk": False, "indexed": True}
    assert rag.delete_document("a.txt") is True
    assert stored(rag) == (["beta"], 1)


def test_real_delete_cannot_leave_data_dir(rag):
    outside = rag.DATA_DIR.parent / "outside.txt"
    outside.write_text("keep me")
    build(rag, a="alpha")
    for name in ("../outside.txt", str(outside), "", ".", "./a.txt"):
        assert rag.delete_document(name) is False
    assert outside.exists() and (rag.DATA_DIR / "a.txt").exists()
