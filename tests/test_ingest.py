"""Idempotent ingestion: sync logic on a fake index, then real LlamaIndex."""

import hashlib
from types import SimpleNamespace

import pytest

from app.ingest import (
    DataDirEmptyError,
    display_name,
    list_source_files,
    remove_key,
    remove_missing,
    sync_file,
)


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


def test_emptied_file_is_forgotten(tmp_path):
    """Unlike an unparseable file: its old text is known to be gone."""
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("secret")
    sync(index, f, tmp_path)
    f.write_text("  \n ")
    assert sync(index, f, tmp_path) == "failed"
    assert index.texts() == []


def test_blank_parts_are_skipped_without_renumbering(tmp_path):
    f, index = tmp_path / "a.txt", FakeIndex()
    f.write_text("p1\n \np3")
    assert sync(index, f, tmp_path) == "added"
    assert index.texts() == ["p1", "p3"]
    assert sorted(i.rsplit("#", 1)[1] for i in index.docs) == ["0", "2"]
    assert sync(index, f, tmp_path) == "unchanged"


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
    assert rag.add_documents([f, f])["files"] == {"added": 1, "updated": 0, "unchanged": 0, "failed": 0}
    assert stored(rag) == (["seed text", "version one"], 2)

    rag._index = None  # simulate a restart: state must come from disk
    assert rag.add_documents([f, seed])["files"] == {"added": 0, "updated": 0, "unchanged": 2, "failed": 0}

    f.write_text("version two")
    assert rag.add_documents([f])["files"] == {"added": 0, "updated": 1, "unchanged": 0, "failed": 0}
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
    assert rag.add_documents([f])["files"]["unchanged"] == 1


def test_real_index_corrupt_pdf_keeps_previous_version(rag):
    pytest.importorskip("pypdf")
    f = rag.DATA_DIR / "doc.pdf"
    f.write_bytes(b"not a pdf")
    good = rag.assign_ids([rag.Document(text="good page", metadata={"file_path": str(f)})], f, rag.DATA_DIR)
    rag._index = rag.VectorStoreIndex.from_documents(good)
    f.write_bytes(b"corrupt re-upload")
    assert rag.add_documents([f])["files"] == {"added": 0, "updated": 0, "unchanged": 0, "failed": 1}
    assert stored(rag) == (["good page"], 1)


SENTENCE = "The café’s limit is 42."


def write_pdf(path, *pages):
    """A PDF with one page per string; "" is a page with no text layer."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = writer.add_blank_page(300, 100)
        if text:
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 10 50 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
    writer.write(path)


def test_real_upload_same_sentence_in_four_encodings(rag):
    paths = []
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
        paths.append(rag.DATA_DIR / f"{encoding}.txt")
        paths[-1].write_bytes(SENTENCE.encode(encoding))
    result = rag.add_documents(paths)
    assert result["files"] == {"added": 4, "updated": 0, "unchanged": 0, "failed": 0}
    assert [d["name"] for d in result["details"] if d["reason"]] == ["cp1252.txt"]
    assert stored(rag) == ([SENTENCE] * 4, 4)


def test_real_upload_reports_files_without_usable_text(rag):
    names = ("blank.txt", "binary.md", "scan.pdf", "broken.pdf", "ok.txt")
    blank, binary, scan, broken, ok = paths = [rag.DATA_DIR / n for n in names]
    blank.write_text(" \n")
    binary.write_bytes(bytes(range(256)))
    write_pdf(scan, "", "")
    broken.write_bytes(b"not a pdf")
    ok.write_text("fine")

    result = rag.add_documents(paths)
    assert result["files"] == {"added": 1, "updated": 0, "unchanged": 0, "failed": 4}
    reasons = {d["name"]: d["reason"] for d in result["details"]}
    assert "No text" in reasons["blank.txt"] and "OCR" not in reasons["blank.txt"]
    assert "NUL" in reasons["binary.md"]
    assert "OCR" in reasons["scan.pdf"]
    assert "could not be parsed" in reasons["broken.pdf"]
    assert reasons["ok.txt"] is None
    assert str(rag.DATA_DIR) not in str(result)  # server paths are not for clients
    assert stored(rag) == (["fine"], 1)


def test_real_pdf_with_some_blank_pages_warns_and_indexes_the_rest(rag):
    f = rag.DATA_DIR / "mixed.pdf"
    write_pdf(f, "first page", "", "third page")
    result = rag.add_documents([f])
    assert result["files"]["added"] == 1
    assert result["details"][0]["reason"] == "1 of 3 pages have no text and were skipped."
    assert stored(rag) == (["first page", "third page"], 2)


def test_real_emptied_file_is_gone_from_the_saved_index(rag):
    build(rag, a="alpha secret", b="beta text")
    (rag.DATA_DIR / "a.txt").write_text("")
    assert stored(rag) == (["beta text"], 1)
    assert b"alpha secret" not in saved_bytes(rag)


def test_real_index_repairs_text_garbled_by_older_versions(rag, monkeypatch):
    """The old code gave SimpleDirectoryReader's text a hash of the file's bytes."""
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    files = {
        "ok.txt": SENTENCE.encode(),
        "wide.txt": SENTENCE.encode("utf-16"),
        "windows.txt": SENTENCE.encode("cp1252"),
        "blank.txt": b"\n",
    }
    old = []
    for name, data in files.items():
        f = rag.DATA_DIR / name
        f.write_bytes(data)
        docs = SimpleDirectoryReader(input_files=[str(f)]).load_data()
        rag.assign_ids(docs, f, rag.DATA_DIR)
        old += docs
    assert [d.text == SENTENCE for d in old] == [True, False, False, False]
    VectorStoreIndex.from_documents(old).storage_context.persist(str(rag.STORAGE_DIR))

    inserted = []
    insert_nodes = VectorStoreIndex.insert_nodes
    monkeypatch.setattr(
        VectorStoreIndex,
        "insert_nodes",
        lambda self, nodes, **kw: (
            inserted.extend(n.metadata["file_name"] for n in nodes),
            insert_nodes(self, nodes, **kw),
        ),
    )
    assert stored(rag) == ([SENTENCE] * 3, 3)
    assert sorted(inserted) == ["wide.txt", "windows.txt"]  # plain UTF-8 is not embedded again
    rag._index = None
    assert stored(rag) == ([SENTENCE] * 3, 3)
    assert len(inserted) == 2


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


# --- Server paths stay on the server ---


@pytest.fixture
def sent(rag, monkeypatch):
    """Everything sent to the embedding model and to the LLM."""
    from llama_index.core import MockEmbedding, Settings
    from llama_index.core.llms import MockLLM

    sent = SimpleNamespace(embedded=[], prompts=[])
    embed, complete = MockEmbedding._get_text_embeddings, MockLLM.complete

    def record_embed(self, texts):
        sent.embedded.extend(texts)
        return embed(self, texts)

    def record_complete(self, prompt, *args, **kwargs):
        sent.prompts.append(prompt)
        return complete(self, prompt, *args, **kwargs)

    monkeypatch.setattr(MockEmbedding, "_get_text_embeddings", record_embed)
    monkeypatch.setattr(MockLLM, "complete", record_complete)
    monkeypatch.setattr(Settings, "_llm", MockLLM(max_tokens=5))
    return sent


def save_as_format_1(rag, *paths):
    """Save an index as older versions did: all of the reader's metadata, and
    IDs hashed from the content alone."""
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    docs = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for part, doc in enumerate(SimpleDirectoryReader(input_files=[str(path)]).load_data()):
            doc.id_ = f"{path.relative_to(rag.DATA_DIR).as_posix()}#{digest}#{part}"
            docs.append(doc)
    VectorStoreIndex.from_documents(docs).storage_context.persist(str(rag.STORAGE_DIR))
    assert str(rag.DATA_DIR).encode() in saved_bytes(rag)


def test_real_server_path_is_not_sent_stored_or_returned(rag, sent):
    (rag.DATA_DIR / "sub").mkdir()
    (rag.DATA_DIR / "sub" / "a.txt").write_text("alpha")
    write_pdf(rag.DATA_DIR / "b.pdf", "beta")

    result = rag.query("q", top_k=5)
    assert {s["text"]: s["metadata"] for s in result["sources"]} == {
        "alpha": {"file_name": "sub/a.txt"},
        "beta": {"file_name": "b.pdf", "page_label": "1"},
    }
    assert "file_name: sub/a.txt\n\nalpha" in sent.embedded
    [prompt] = sent.prompts
    assert "file_name: sub/a.txt\n\nalpha" in prompt and "page_label: 1" in prompt
    for text in (str(sent), str(result), saved_bytes(rag).decode()):
        assert str(rag.DATA_DIR.parent) not in text


def test_display_name_never_shows_a_path_outside_the_data_dir(tmp_path):
    root = tmp_path / "data"
    assert display_name(root / "sub" / "a.txt", root) == "sub/a.txt"
    assert display_name(tmp_path / "other" / "a.txt", root) == "a.txt"


def test_real_older_index_is_rebuilt_once_without_paths(rag, sent):
    a, b = rag.DATA_DIR / "a.txt", rag.DATA_DIR / "b.txt"
    a.write_text("alpha")
    b.write_text("beta")
    save_as_format_1(rag, a, b)

    sent.embedded.clear()
    assert stored(rag) == (["alpha", "beta"], 2)
    assert sent.embedded == ["file_name: a.txt\n\nalpha", "file_name: b.txt\n\nbeta"]
    assert str(rag.DATA_DIR).encode() not in saved_bytes(rag)

    rag._index = None
    assert stored(rag) == (["alpha", "beta"], 2)
    assert len(sent.embedded) == 2


def test_real_interrupted_rebuild_keeps_the_finished_files(rag, sent, monkeypatch):
    from llama_index.core import MockEmbedding

    a, b = rag.DATA_DIR / "a.txt", rag.DATA_DIR / "b.txt"
    a.write_text("alpha")
    b.write_text("beta")
    save_as_format_1(rag, a, b)
    embed = MockEmbedding._get_text_embeddings

    def fail_on_beta(self, texts):
        if any("beta" in t for t in texts):
            raise RuntimeError("embedding API down")
        return embed(self, texts)

    with monkeypatch.context() as m:
        m.setattr(MockEmbedding, "_get_text_embeddings", fail_on_beta)
        with pytest.raises(RuntimeError, match="embedding API down"):
            rag.get_index()
    sent.embedded.clear()
    assert stored(rag) == (["alpha", "beta"], 2)
    assert sent.embedded == ["file_name: b.txt\n\nbeta"]


def test_real_old_entry_of_an_unreadable_file_is_used_without_its_path(rag, sent):
    f = rag.DATA_DIR / "doc.pdf"
    write_pdf(f, "good page")
    save_as_format_1(rag, f)
    f.write_bytes(b"corrupt")

    result = rag.query("q")
    assert [(s["text"], s["metadata"]) for s in result["sources"]] == [
        ("good page", {"file_name": "doc.pdf", "page_label": "1"})
    ]
    [prompt] = sent.prompts
    assert "good page" in prompt and str(rag.DATA_DIR) not in prompt + str(result)
