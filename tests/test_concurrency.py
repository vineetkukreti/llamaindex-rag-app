"""Slow requests must not block other requests, or corrupt the index they share.

Threads are held at a chosen point with events rather than sleeps, so these
tests do not depend on timing. ``WAIT`` is only how long a failure takes.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.ingest import EmbeddingFailedError
from tests.test_api import client  # noqa: F401  (fixture; skips without fastapi)
from tests.test_ingest import break_embeddings, build, rag, stored, write_pdf  # noqa: F401

WAIT = 5


class Gate:
    """Holds the threads that call it until it is opened."""

    def __init__(self):
        self.reached, self.opened = threading.Event(), threading.Event()

    def __call__(self):
        self.reached.set()
        assert self.opened.wait(WAIT * 4), "gate was never opened"


@pytest.fixture
def pool():
    with ThreadPoolExecutor(8) as executor:
        yield executor


@pytest.mark.parametrize(
    "function, method, url, kwargs",
    [
        ("query", "POST", "/query", {"json": {"question": "q"}}),
        ("add_documents", "POST", "/upload", {"files": [("files", ("a.txt", b"x"))]}),
        ("list_documents", "GET", "/documents", {}),
        ("delete_document", "DELETE", "/documents/sub/a.txt", {}),
    ],
)
def test_health_answers_while_another_request_is_slow(
    client, monkeypatch, pool, function, method, url, kwargs  # noqa: F811
):
    import app.main as main

    gate, original = Gate(), getattr(main, function)
    monkeypatch.setattr(main, function, lambda *a, **kw: (gate(), original(*a, **kw))[1])
    with client:  # one event loop for all requests, as in a real server
        slow = pool.submit(client.request, method, url, **kwargs)
        try:
            assert gate.reached.wait(WAIT)
            health = pool.submit(client.get, "/health").result(WAIT)
            assert health.json() == {"status": "ok"}
            assert not slow.done()
        finally:
            gate.opened.set()
        assert slow.result(WAIT).status_code == 200


def test_no_other_request_can_change_files_during_an_upload(client, monkeypatch, pool):  # noqa: F811
    import app.main as main
    from app.locks import write_lock

    def lock_is_free():
        if free := write_lock.acquire(blocking=False):
            write_lock.release()
        return free

    free, copy = [], main.shutil.copyfileobj
    monkeypatch.setattr(
        main.shutil,
        "copyfileobj",
        lambda src, dst: (free.append(pool.submit(lock_is_free).result(WAIT)), copy(src, dst)),
    )
    response = client.post("/upload", files=[("files", ("a.txt", b"x")), ("files", ("b.txt", b"y"))])
    assert response.status_code == 200
    assert free == [False, False]
    assert pool.submit(lock_is_free).result(WAIT) is True


# --- The shared index, with real LlamaIndex (mock models, no network) ---


@pytest.fixture
def live(rag, monkeypatch):  # noqa: F811
    from llama_index.core import MockEmbedding, Settings
    from llama_index.core.llms import MockLLM

    monkeypatch.setattr(Settings, "_llm", MockLLM(max_tokens=5))
    rag.embed_gate = None

    embed = MockEmbedding._get_text_embeddings

    def gated(self, texts):
        if rag.embed_gate:
            rag.embed_gate()
        return embed(self, texts)

    monkeypatch.setattr(MockEmbedding, "_get_text_embeddings", gated)
    yield rag
    del rag.embed_gate


def found(rag):  # noqa: F811
    return sorted(s["text"] for s in rag.query("q", top_k=20)["sources"])


def test_queries_use_the_old_version_until_an_upload_is_embedded(live, pool):
    f = live.DATA_DIR / "doc.pdf"
    write_pdf(f, "old one", "old two")
    live.get_index()
    write_pdf(f, "new one", "new two")

    live.embed_gate = gate = Gate()
    upload = pool.submit(live.add_documents, [f])
    try:
        assert gate.reached.wait(WAIT)
        assert pool.submit(found, live).result(WAIT) == ["old one", "old two"]
        assert len(pool.submit(live.list_documents).result(WAIT)) == 1
    finally:
        gate.opened.set()
    assert upload.result(WAIT)["files"]["updated"] == 1
    assert found(live) == ["new one", "new two"]


def test_uploads_do_not_wait_for_an_answer_being_written(live, pool, monkeypatch):
    from llama_index.core.llms import MockLLM

    build(live, a="alpha")
    gate, complete = Gate(), MockLLM.complete
    monkeypatch.setattr(MockLLM, "complete", lambda *a, **kw: (gate(), complete(*a, **kw))[1])
    answer = pool.submit(live.query, "q")
    try:
        assert gate.reached.wait(WAIT)
        (live.DATA_DIR / "b.txt").write_text("beta")
        upload = pool.submit(live.add_documents, [live.DATA_DIR / "b.txt"])
        assert upload.result(WAIT)["files"]["added"] == 1
    finally:
        gate.opened.set()
    assert [s["text"] for s in answer.result(WAIT)["sources"]] == ["alpha"]


def test_simultaneous_first_queries_build_the_index_once(live, pool, monkeypatch):
    (live.DATA_DIR / "a.txt").write_text("alpha")
    builds, build_index = [], live._build_index
    live.embed_gate = gate = Gate()
    monkeypatch.setattr(
        live, "_build_index", lambda paths: (builds.append(paths), build_index(paths))[1]
    )
    start = threading.Barrier(4)
    queries = [pool.submit(lambda: (start.wait(WAIT), found(live))[1]) for _ in range(4)]
    try:
        assert gate.reached.wait(WAIT)
    finally:
        gate.opened.set()
    assert [q.result(WAIT) for q in queries] == [["alpha"]] * 4
    assert len(builds) == 1


def test_failed_embedding_changes_no_page(live, monkeypatch):
    f = live.DATA_DIR / "doc.pdf"
    write_pdf(f, "old one", "old two")
    live.get_index()
    write_pdf(f, "new one", "new two")
    with monkeypatch.context() as m:
        break_embeddings(m)
        with pytest.raises(EmbeddingFailedError, match="doc.pdf"):
            live.add_documents([f])
    assert stored(live) == (["old one", "old two"], 2)
    assert live.add_documents([f])["files"]["updated"] == 1
    assert stored(live) == (["new one", "new two"], 2)


def test_searches_never_see_half_of_a_change(live, pool):
    """Every version has two pages; a mix of versions or an error is a race."""
    f = live.DATA_DIR / "doc.pdf"
    write_pdf(f, "v0 one", "v0 two")
    for n in range(30):  # makes each search long enough to overlap with changes
        (live.DATA_DIR / f"other{n}.txt").write_text(f"other {n}")
    live.get_index()
    done = threading.Event()

    def search():
        seen = set()
        while not done.is_set():
            result = live.query("q", top_k=100)["sources"]
            pages = [s["text"] for s in result if s["text"].startswith("v")]
            assert len(pages) == 2 and pages[0][:3] == pages[1][:3], pages
            assert len(live.list_documents()) == 31
            seen.add(pages[0][:3])
        return seen

    searches = [pool.submit(search) for _ in range(3)]
    try:
        for version in range(1, 9):
            write_pdf(f, f"v{version} one", f"v{version} two")
            live.add_documents([f])
    finally:
        done.set()
    seen = set().union(*(s.result(WAIT * 4) for s in searches))
    assert len(seen) > 1, "no search overlapped with a change"
