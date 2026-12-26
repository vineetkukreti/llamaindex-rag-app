"""API tests for app.main with the RAG layer stubbed out.

No OpenAI calls are made: ``app.rag`` is replaced by a stub module before
``app.main`` is imported, so llama_index is not even required.
"""

import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
pytest.importorskip("dotenv")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    calls = {"add": [], "query": []}
    stub = types.ModuleType("app.rag")

    def add_documents(paths):
        calls["add"].append(list(paths))
        return {"added": len(paths), "updated": 0, "unchanged": 0, "failed": 0}

    def query(question, top_k=3):
        calls["query"].append((question, top_k))
        return {"answer": "stub answer", "sources": [{"text": "t", "score": 0.9, "metadata": {}}]}

    stub.add_documents = add_documents
    stub.query = query
    monkeypatch.setitem(sys.modules, "app.rag", stub)
    monkeypatch.delitem(sys.modules, "app.main", raising=False)

    import app.main as main

    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    c = TestClient(main.app)
    c.calls = calls
    c.data_dir = tmp_path
    return c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ui_is_served_with_csp_and_its_script(client):
    page = client.get("/")
    assert page.status_code == 200
    csp = page.headers["content-security-policy"]
    assert "script-src 'self';" in csp
    assert page.headers["x-content-type-options"] == "nosniff"

    script = client.get("/app.js")
    assert script.status_code == 200
    assert script.headers["content-type"].startswith("text/javascript")


def test_query_returns_answer_and_sources(client):
    r = client.post("/query", json={"question": "What is RAG?", "top_k": 5})
    assert r.status_code == 200
    assert r.json()["answer"] == "stub answer"
    assert client.calls["query"] == [("What is RAG?", 5)]


@pytest.mark.parametrize(
    "body",
    [{"question": ""}, {"question": "q", "top_k": 0}, {"question": "q", "top_k": 21}, {}],
)
def test_query_rejects_invalid_input(client, body):
    assert client.post("/query", json=body).status_code == 422
    assert client.calls["query"] == []


def test_upload_saves_and_indexes(client):
    r = client.post("/upload", files=[("files", ("notes.md", b"# hi", "text/markdown"))])
    assert r.status_code == 200
    assert (client.data_dir / "notes.md").read_bytes() == b"# hi"
    assert client.calls["add"] == [[client.data_dir / "notes.md"]]
    assert r.json() == {
        "message": "Files: 1 added, 0 updated, 0 unchanged, 0 failed.",
        "files": {"added": 1, "updated": 0, "unchanged": 0, "failed": 0},
    }


@pytest.mark.parametrize(
    "evil", ["../../escape.txt", "..\\..\\escape.txt", "/etc/escape.txt", "sub/dir/escape.txt"]
)
def test_upload_strips_path_traversal(client, evil):
    r = client.post("/upload", files=[("files", (evil, b"x", "text/plain"))])
    assert r.status_code == 200
    written = [p for p in client.data_dir.rglob("*") if p.is_file()]
    assert written == [client.data_dir / "escape.txt"]
    assert not (client.data_dir.parent / "escape.txt").exists()


@pytest.mark.parametrize("name", ["..", ".env", "."])
def test_upload_rejects_dot_names(client, name):
    r = client.post("/upload", files=[("files", (name, b"x", "text/plain"))])
    assert r.status_code in (400, 422)
    assert list(client.data_dir.iterdir()) == []


def test_upload_rejects_bad_extension_without_partial_writes(client):
    r = client.post(
        "/upload",
        files=[
            ("files", ("good.txt", b"ok", "text/plain")),
            ("files", ("bad.exe", b"MZ", "application/octet-stream")),
        ],
    )
    assert r.status_code == 400
    assert list(client.data_dir.iterdir()) == []
    assert client.calls["add"] == []
