"""API tests for app.main with the RAG layer stubbed out.

No OpenAI calls are made: ``app.rag`` is replaced by a stub module before
``app.main`` is imported, so llama_index is not even required.
"""

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
pytest.importorskip("dotenv")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    calls = {"add": [], "query": [], "get_index": 0, "delete": []}
    stub = types.ModuleType("app.rag")

    def add_documents(paths, staging):
        calls["add"].append(list(paths))
        for path in paths:
            (staging / path.name).replace(path)
        return {
            "files": {"added": len(paths), "updated": 0, "unchanged": 0, "failed": 0},
            "details": [{"name": p.name, "status": "added", "reason": None} for p in paths],
        }

    def query(question, top_k=3):
        calls["query"].append((question, top_k))
        return {"answer": "stub answer", "sources": [{"text": "t", "score": 0.9, "metadata": {}}]}

    def get_index():
        calls["get_index"] += 1
        if calls.get("data_dir_empty"):
            from app.ingest import DataDirEmptyError

            raise DataDirEmptyError("data directory is empty")

    def delete_document(name):
        calls["delete"].append(name)
        return name == "sub/a.txt"

    stub.get_index = get_index
    stub.delete_document = delete_document
    stub.list_documents = lambda: [{"name": "sub/a.txt", "on_disk": True, "indexed": True}]
    stub.add_documents = add_documents
    stub.query = query
    monkeypatch.setitem(sys.modules, "app.rag", stub)
    monkeypatch.delitem(sys.modules, "app.main", raising=False)

    import app.main as main

    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    c = TestClient(main.app, base_url="http://localhost:8000")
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
        "details": [{"name": "notes.md", "status": "added", "reason": None}],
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


@pytest.mark.parametrize("second", ["r.txt", "R.TXT", "sub/r.txt"])
def test_upload_rejects_two_files_with_the_same_name(client, second):
    files = [("files", ("r.txt", b"one")), ("files", (second, b"two"))]
    r = client.post("/upload", files=files)
    assert r.status_code == 400
    assert Path(second).name in r.json()["detail"]
    assert list(client.data_dir.iterdir()) == []
    assert client.calls["add"] == []


def test_upload_writes_nothing_when_data_dir_is_unexpectedly_empty(client):
    client.calls["data_dir_empty"] = True
    r = client.post("/upload", files=[("files", ("new.txt", b"x", "text/plain"))])
    assert r.status_code == 503
    assert r.json() == {"detail": "data directory is empty"}
    assert list(client.data_dir.iterdir()) == []
    assert client.calls["add"] == []


def test_list_and_delete_documents(client):
    name = "sub/a.txt"
    assert [d["name"] for d in client.get("/documents").json()["documents"]] == [name]
    assert client.delete(f"/documents/{name}").json()["name"] == name
    assert client.delete("/documents/missing.txt").status_code == 404
    assert client.calls["delete"] == [name, "missing.txt"]


@pytest.mark.parametrize("headers, status", [
    ({"Host": "other.example"}, 400),
    ({"Origin": "https://other.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Origin": "http://localhost:9000"}, 403),
    ({"Origin": "https://localhost:8000"}, 403),
    ({"Sec-Fetch-Site": "same-site"}, 403),
    ({"Sec-Fetch-Site": "cross-site", "Origin": "http://localhost:8000"}, 403),
])
def test_rejected_upload_preserves_existing_file(client, headers, status):
    existing = client.data_dir / "a.txt"
    existing.write_bytes(b"original")
    response = client.post("/upload", headers=headers, files={"files": ("a.txt", b"new")})
    assert response.status_code == status
    assert existing.read_bytes() == b"original"
    assert not client.calls["get_index"]
    assert not client.calls["add"]


def test_browser_checks_precede_validation_and_protect_other_routes(client):
    headers = {"Sec-Fetch-Site": "cross-site"}
    assert client.post("/upload", headers=headers).status_code == 403
    assert client.delete("/documents/sub/a.txt", headers=headers).status_code == 403
    assert client.post("/query", json={"question": "q"}, headers=headers).status_code == 403
    assert not client.calls["delete"]
    assert not client.calls["query"]
    assert client.get("/health", headers={"Host": "other.example"}).status_code == 400


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_same_origin_browser_upload(client, host):
    origin = f"http://{host}:8000"
    headers = {"Origin": origin, "Sec-Fetch-Site": "same-origin"}
    response = client.post(f"{origin}/upload", headers=headers, files={"files": ("a.txt", b"x")})
    assert response.status_code == 200
    assert client.calls["add"] == [[client.data_dir / "a.txt"]]
