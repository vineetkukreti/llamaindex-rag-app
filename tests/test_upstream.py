"""When OpenAI fails, clients get a prompt, safe explanation.

The real routes, LlamaIndex and OpenAI client run against a fake OpenAI server
on this machine, so nothing is paid for or sent anywhere.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

for module in ("fastapi", "httpx", "multipart", "openai"):
    pytest.importorskip(module)

from tests.test_ingest import rag  # noqa: E402, F401

SECRET = "sk-part-of-the-key"


@pytest.fixture
def openai_server(rag, monkeypatch):  # noqa: F811
    """The app, wired to a fake OpenAI. ``fail[kind] = (status, code)`` or ``"stall"`` breaks it."""
    from fastapi.testclient import TestClient
    from llama_index.core import Settings

    fail, calls, stalled = {}, [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            kind = "embedding" if self.path.endswith("/embeddings") else "answer"
            calls.append(kind)
            if fail.get(kind) == "stall":
                stalled.wait(10)
                return
            if kind in fail:
                status, code = fail[kind]
                return self.reply(status, {"error": {"message": SECRET, "code": code}})
            if kind == "embedding":
                vectors = [
                    {"object": "embedding", "index": i, "embedding": [0.5] * 8}
                    for i, _ in enumerate(body["input"])
                ]
                usage = {"prompt_tokens": 1, "total_tokens": 1}
                return self.reply(200, {"object": "list", "model": "m", "data": vectors, "usage": usage})
            message = {"role": "assistant", "content": "the answer"}
            choice = {"index": 0, "finish_reason": "stop", "message": message}
            self.reply(
                200,
                {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice]},
            )

        def reply(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    # Copies of the app's own models, so that their retry and timeout settings are tested.
    copies = []
    for original in (rag._QUESTION_EMBED_MODEL, rag._FILE_EMBED_MODEL, Settings.llm):
        copies.append(original.model_copy())
        copies[-1].api_base = url
        copies[-1]._client = None  # created on first use
    question, file, llm = copies
    monkeypatch.setattr(rag, "_QUESTION_EMBED_MODEL", question)
    monkeypatch.setattr(rag, "_FILE_EMBED_MODEL", file)
    monkeypatch.setattr(Settings, "_embed_model", file)
    monkeypatch.setattr(Settings, "_llm", llm)
    monkeypatch.delitem(sys.modules, "app.main", raising=False)
    import app.main as main

    (rag.DATA_DIR / "a.txt").write_text("alpha")
    rag.get_index()
    calls.clear()
    client = TestClient(main.app, raise_server_exceptions=False)
    yield SimpleNamespace(client=client, fail=fail, calls=calls, rag=rag)
    stalled.set()
    server.shutdown()
    server.server_close()


def ask(server):
    response = server.client.post("/query", json={"question": "q"})
    assert SECRET not in response.text
    return response


def test_question_is_answered_when_openai_works(openai_server):
    response = ask(openai_server)
    assert (response.status_code, response.json()["answer"]) == (200, "the answer")
    assert openai_server.calls == ["embedding", "answer"]


@pytest.mark.parametrize("kind", ["embedding", "answer"])
@pytest.mark.parametrize(
    "status, code, attempts, says",
    [
        (401, "invalid_api_key", 1, "OPENAI_API_KEY"),
        (429, "insufficient_quota", 2, "billing"),
        (429, "rate_limit_exceeded", 2, "in a minute"),
        (500, None, 2, "Try again shortly"),
    ],
)
def test_failure_is_explained_after_two_attempts_at_most(
    openai_server, kind, status, code, attempts, says
):
    openai_server.fail[kind] = (status, code)
    response = ask(openai_server)
    assert response.status_code == 503
    assert says in response.json()["detail"]
    assert openai_server.calls.count(kind) == attempts

    openai_server.fail.clear()  # nothing is left broken once OpenAI is back
    assert ask(openai_server).status_code == 200


def test_no_reply_is_a_504(openai_server):
    openai_server.rag._QUESTION_EMBED_MODEL.timeout = 0.2  # a copy, see the fixture
    openai_server.fail["embedding"] = "stall"
    response = ask(openai_server)
    assert response.status_code == 504
    assert "too long" in response.json()["detail"]
    assert openai_server.calls == ["embedding", "embedding"]


def test_files_keep_patient_retries_and_questions_do_not(openai_server):
    rag = openai_server.rag  # noqa: F811
    from llama_index.core import Settings

    assert rag._FILE_EMBED_MODEL.max_retries > 5
    assert rag._QUESTION_EMBED_MODEL.model_name == rag._FILE_EMBED_MODEL.model_name
    for model, longest in ((rag._QUESTION_EMBED_MODEL, 10), (Settings.llm, 30)):
        assert (model.max_retries, model.timeout) == (1, longest)


def test_missing_key_and_unknown_errors_are_described():
    import httpx
    import openai

    from app.upstream import describe

    assert describe(openai.OpenAIError("Missing credentials")) == (
        503, "The server could not call OpenAI. Check that OPENAI_API_KEY is set."
    )
    request = httpx.Request("POST", "http://test")
    too_long = openai.BadRequestError(SECRET, response=httpx.Response(400, request=request), body=None)
    status, detail = describe(too_long)
    assert status == 502 and SECRET not in detail
    assert describe(openai.APIConnectionError(request=request))[0] == 503
