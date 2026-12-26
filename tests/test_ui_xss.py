"""Browser tests: text from uploaded documents must never run as code in the UI.

The real page runs in headless Chrome against a standard-library server with a
stubbed ``/query``. The hostile markup only requests ``/pwned`` on that local
server, which is how a test knows whether it ran. Skipped without Chrome or
Chromium (set ``CHROME_BIN`` to use a specific binary).
"""

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app.security import UI_HEADERS

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
BROWSERS = ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser")
CHROME = os.environ.get("CHROME_BIN") or next(filter(None, map(shutil.which, BROWSERS)), None)

needs_chrome = pytest.mark.skipif(CHROME is None, reason="Chrome/Chromium not installed")

PAYLOAD = "<img src=x onerror=\"fetch('/pwned')\">"
SOURCE = {
    "text": f"before {PAYLOAD} after",
    "score": 0.5,
    "metadata": {"file_name": f"{PAYLOAD}.txt"},
}

# Each driver finishes by posting what it saw to /report. The delay gives an
# injected handler time to fire first.
REPORT = """
const report = () => setTimeout(() => fetch('/report', {
  method: 'POST',
  body: JSON.stringify({
    sources: [...document.querySelectorAll('.source-item')].map(e => e.textContent),
    summary: document.querySelector('.sources summary')?.textContent,
    images: document.querySelectorAll('img').length,
  }),
}), 500);
"""
ASK = REPORT + """
new MutationObserver((_, seen) => {
  if (document.querySelector('.source-item')) { seen.disconnect(); report(); }
}).observe(document.body, { childList: true, subtree: true });
document.getElementById('questionInput').value = 'hello';
document.getElementById('sendBtn').click();
"""
INJECT = REPORT + f"document.body.insertAdjacentHTML('beforeend', {json.dumps(PAYLOAD)}); report();"


def run_page(tmp_path, driver: str, headers: dict) -> dict:
    """Load the chat page, run ``driver`` in it, and return its report."""
    requests: list[str] = []
    result: dict = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, ctype: str, status: int = 200, extra=()):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for name, value in dict(extra).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            requests.append(self.path)
            if self.path == "/":
                html = (STATIC / "index.html").read_text(encoding="utf-8")
                html = html.replace("</body>", '<script src="/driver.js"></script></body>')
                self.reply(html.encode(), "text/html; charset=utf-8", extra=headers)
            elif self.path == "/app.js":
                self.reply((STATIC / "app.js").read_bytes(), "text/javascript")
            elif self.path == "/driver.js":
                self.reply(driver.encode(), "text/javascript")
            else:
                self.reply(b"", "text/plain", status=404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/report":
                result.update(json.loads(body))
                self.reply(b"{}", "application/json")
                done.set()
            else:
                answer = {"answer": "stub", "sources": [SOURCE]}
                self.reply(json.dumps(answer).encode(), "application/json")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    command = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--disable-background-networking",
        "--remote-debugging-port=0",  # keeps headless Chrome open until terminated
        f"--user-data-dir={tmp_path / 'profile'}",
    ]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        command.append("--no-sandbox")  # Chrome refuses to start as root otherwise
    browser = subprocess.Popen(
        [*command, f"http://127.0.0.1:{server.server_port}/"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert done.wait(30), f"the page never reported back; requests: {requests}"
    finally:
        browser.terminate()
        browser.wait(10)
        server.shutdown()
        server.server_close()
    return {**result, "pwned": "/pwned" in requests}


@needs_chrome
@pytest.mark.parametrize("headers", [{}, UI_HEADERS], ids=["no-csp", "csp"])
def test_hostile_source_is_shown_as_text(tmp_path, headers):
    """Without the CSP too: safe rendering must not depend on the header."""
    page = run_page(tmp_path, ASK, headers)
    assert not page["pwned"]
    assert page["images"] == 0
    assert page["summary"] == "Sources (1)"
    assert page["sources"] == [f"{PAYLOAD}.txt — score: 0.5{SOURCE['text']}"]


@needs_chrome
@pytest.mark.parametrize("headers, runs", [({}, True), (UI_HEADERS, False)], ids=["no-csp", "csp"])
def test_csp_blocks_markup_that_reaches_the_dom(tmp_path, headers, runs):
    """The no-CSP case is the control: it proves the payload is really live."""
    page = run_page(tmp_path, INJECT, headers)
    assert page["images"] == 1
    assert page["pwned"] is runs


def test_page_has_no_inline_script():
    """Runs without a browser: the CSP would silently break inline handlers."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<script src="/app.js"></script>' in html
    assert html.count("<script") == 1
    assert "onclick=" not in html
