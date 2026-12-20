import pytest


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_then_query(client, isolated):
    data_dir, _ = isolated
    r = client.post(
        "/upload", files=[("files", ("doc.txt", b"Paris is the capital of France.", "text/plain"))]
    )
    assert r.status_code == 200, r.text
    assert (data_dir / "doc.txt").exists()

    r = client.post("/query", json={"question": "Capital of France?", "top_k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] and "Paris" in body["sources"][0]["text"]


def test_upload_rejects_unsupported_extension(client, isolated):
    data_dir, _ = isolated
    r = client.post("/upload", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400
    assert list(data_dir.iterdir()) == []


def test_upload_blocks_path_traversal(client, isolated, tmp_path):
    data_dir, _ = isolated
    r = client.post(
        "/upload", files=[("files", ("../../escape.txt", b"pwned", "text/plain"))]
    )
    assert r.status_code == 200
    assert (data_dir / "escape.txt").exists()
    assert not (tmp_path.parent / "escape.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_upload_batch_is_all_or_nothing(client, isolated):
    data_dir, _ = isolated
    r = client.post(
        "/upload",
        files=[
            ("files", ("ok.txt", b"fine", "text/plain")),
            ("files", ("bad.sh", b"rm -rf", "text/plain")),
        ],
    )
    assert r.status_code == 400
    assert list(data_dir.iterdir()) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "hi", "top_k": 0},
        {"question": "hi", "top_k": 1000},
    ],
)
def test_query_validation(client, payload):
    assert client.post("/query", json=payload).status_code == 422
