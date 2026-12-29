"""A failed upload must leave the files and the index exactly as they were.

These run the real routes and real LlamaIndex with mock models (no network),
and break one step at a time. Skipped without fastapi or llama-index.
"""

import os
import sys
from pathlib import Path

import pytest

from tests.test_ingest import break_embeddings, build, rag, saved_bytes, stored, write_pdf  # noqa: F401

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")


@pytest.fixture
def server(rag, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient
    from llama_index.core import Settings
    from llama_index.core.llms import MockLLM

    monkeypatch.setattr(Settings, "_llm", MockLLM(max_tokens=5))
    # test_api.py may have left behind a copy of app.main wired to its stub.
    monkeypatch.delitem(sys.modules, "app.main", raising=False)
    import app.main as main

    monkeypatch.setattr(main, "DATA_DIR", rag.DATA_DIR)
    client = TestClient(main.app, raise_server_exceptions=False)
    client.rag = rag
    return client


def upload(server, **files):
    """Upload ``name="text"`` as name.txt."""
    return server.post("/upload", files=[("files", (f"{n}.txt", t.encode())) for n, t in files.items()])


def on_disk(server):
    """Everything in the data directory, hidden leftovers included."""
    root = server.rag.DATA_DIR
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def answers_use(server):
    sources = server.post("/query", json={"question": "q", "top_k": 20}).json()["sources"]
    return sorted(s["text"] for s in sources)


def break_saving(monkeypatch, rag):  # noqa: F811
    """The disk fills up after the first file of the index is written."""
    from llama_index.core import StorageContext

    def disk_full(self, persist_dir):
        Path(persist_dir).mkdir(parents=True)
        (Path(persist_dir) / "docstore.json").write_text("{")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(StorageContext, "persist", disk_full)


def break_second_replace(monkeypatch, rag):  # noqa: F811
    """The first file is already in place when moving the second one fails."""
    replace = os.replace

    def failing(src, dst):
        if Path(dst) == rag.DATA_DIR / "b.txt":
            raise PermissionError(13, "Permission denied")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", failing)


def break_staging(monkeypatch, rag):  # noqa: F811
    import app.main as main

    def disk_full(src, dst):
        dst.write(b"part")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(main.shutil, "copyfileobj", disk_full)


@pytest.mark.parametrize(
    "break_step, detail",
    [
        (break_staging, "could not save"),
        (lambda monkeypatch, rag: break_embeddings(monkeypatch), "'a.txt'"),
        (break_second_replace, "could not save"),
        (break_saving, "could not save"),
    ],
    ids=["staging", "embedding", "replacing", "saving"],
)
def test_failed_upload_changes_nothing_and_a_retry_works(server, monkeypatch, break_step, detail):
    build(server.rag, a="Refunds take 5 days", b="old b")
    server.rag.get_index()
    files, saved = on_disk(server), saved_bytes(server.rag)
    new = {"a": "Refunds take 30 days", "new": "brand new", "b": "new b"}

    with monkeypatch.context() as m:
        break_step(m, server.rag)
        response = upload(server, **new)
    assert response.status_code == 503
    assert detail in response.json()["detail"]
    assert "No documents were changed" in response.json()["detail"]
    assert str(server.rag.DATA_DIR.parent) not in response.text

    assert on_disk(server) == files
    assert saved_bytes(server.rag) == saved
    with monkeypatch.context() as m:  # going back needs no embedding of documents
        break_embeddings(m)
        assert stored(server.rag) == (["Refunds take 5 days", "old b"], 2)
    assert answers_use(server) == ["Refunds take 5 days", "old b"]
    names = [d["name"] for d in server.get("/documents").json()["documents"]]
    assert names == ["a.txt", "b.txt"]

    assert upload(server, **new).json()["files"] == {
        "added": 1, "updated": 2, "unchanged": 0, "failed": 0
    }
    want = sorted(new.values())
    assert answers_use(server) == want
    assert on_disk(server) == {f"{n}.txt": t.encode() for n, t in new.items()}
    server.rag._index = None  # restart
    assert answers_use(server) == want


def test_embedding_failure_on_a_later_file_undoes_the_earlier_ones(server, monkeypatch):
    from llama_index.core import MockEmbedding

    build(server.rag, a="old a")
    embed = MockEmbedding._get_text_embeddings

    def second_fails(self, texts):
        if any("poison" in t for t in texts):
            raise RuntimeError("secret detail from the API")
        return embed(self, texts)

    monkeypatch.setattr(MockEmbedding, "_get_text_embeddings", second_fails)
    response = upload(server, a="new a", b="poison")
    assert response.status_code == 503
    assert "'b.txt'" in response.json()["detail"] and "secret" not in response.text
    assert on_disk(server) == {"a.txt": b"old a"}
    assert answers_use(server) == ["old a"]


def test_unreadable_upload_keeps_the_previous_file(server):
    build(server.rag, a="good text")
    result = server.post(
        "/upload", files=[("files", ("a.txt", bytes(range(256)))), ("files", ("x.txt", bytes(256)))]
    ).json()
    assert result["files"]["failed"] == 2
    old, new = (d["reason"] for d in result["details"])
    assert old.endswith("The previous version was kept.")
    assert "previous version" not in new
    assert on_disk(server) == {"a.txt": b"good text"}
    assert answers_use(server) == ["good text"]


def test_first_upload_that_cannot_be_saved_leaves_an_empty_app(server, monkeypatch):
    with monkeypatch.context() as m:
        break_saving(m, server.rag)
        assert upload(server, a="alpha").status_code == 503
    assert on_disk(server) == {} and answers_use(server) == []
    assert upload(server, a="alpha").json()["files"]["added"] == 1
    assert answers_use(server) == ["alpha"]


def test_staging_folder_is_not_recorded_as_the_source(server):
    write_pdf(server.rag.DATA_DIR.parent / "doc.pdf", "page one")
    pdf = (server.rag.DATA_DIR.parent / "doc.pdf").read_bytes()
    files = [("files", ("doc.pdf", pdf)), ("files", ("a.txt", b"alpha"))]
    assert server.post("/upload", files=files).json()["files"]["added"] == 2
    assert b".rag-upload" not in saved_bytes(server.rag)
    sources = server.post("/query", json={"question": "q"}).json()["sources"]
    assert sorted(s["metadata"]["file_name"] for s in sources) == ["a.txt", "doc.pdf"]


def test_copies_left_by_a_killed_server_are_ignored_and_removed(server):
    build(server.rag, a="alpha", b="beta")
    for folder, name in ((server.rag.DATA_DIR / ".rag-upload", "a.txt"),
                         (server.rag.STORAGE_DIR / ".saving", "docstore.json")):
        folder.mkdir()
        (folder / name).write_text("alpha leftover")
    assert answers_use(server) == ["alpha", "beta"]
    assert server.delete("/documents/a.txt").status_code == 200
    assert on_disk(server) == {"b.txt": b"beta"}
    assert b"alpha" not in saved_bytes(server.rag)
