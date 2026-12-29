import logging
import shutil
from pathlib import Path

import openai
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import DATA_DIR
from app.ingest import DataDirEmptyError
from app.locks import write_lock
from app.rag import add_documents, delete_document, get_index, list_documents, query
from app.security import UI_HEADERS
from app.upstream import describe

# Routes that read files, use the index or call OpenAI are plain ``def``, so
# FastAPI runs them in worker threads. As ``async def``, one slow answer would
# stop the server from replying to anyone, health checks included.
app = FastAPI(title="RAG API", description="RAG application powered by LlamaIndex")

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTS = {".pdf", ".txt", ".md"}
MAX_TOP_K = 20


@app.middleware("http")
async def check_browser_origin(request: Request, call_next):
    # Run before multipart parsing. A same-site page on another port is
    # still a different origin. CLI clients may omit both browser headers.
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        expected = f"{request.url.scheme}://{request.url.netloc}".lower()
        origins = request.headers.getlist("origin")
        sites = request.headers.getlist("sec-fetch-site")
        if any(origin.lower() != expected for origin in origins) or any(
            site not in {"same-origin", "none"} for site in sites
        ):
            return JSONResponse(status_code=403, content={"detail": "Cross-origin request denied"})
    return await call_next(request)


# Registered last so Host is validated before it is used to check Origin.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.exception_handler(DataDirEmptyError)
async def data_dir_empty(request: Request, exc: DataDirEmptyError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(openai.OpenAIError)
async def openai_failed(request: Request, exc: openai.OpenAIError):
    status, detail = describe(exc)
    logger.error("%s %s: OpenAI call failed", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=status, content={"detail": detail})


def safe_filename(filename: str | None) -> str:
    """Return a bare filename that cannot escape DATA_DIR.

    Strips any directory components (both POSIX and Windows separators) so a
    client-supplied name like ``../../app/main.txt`` is reduced to ``main.txt``.
    Raises HTTPException(400) for empty or dot-only names.
    """
    name = Path((filename or "").replace("\\", "/")).name
    if not name or name in {".", ".."} or name.startswith("."):
        raise HTTPException(status_code=400, detail=f"Invalid filename: {filename!r}")
    return name


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html", headers=UI_HEADERS)


@app.get("/app.js", include_in_schema=False)
async def app_js():
    return FileResponse(STATIC_DIR / "app.js", media_type="text/javascript", headers=UI_HEADERS)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=MAX_TOP_K)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.post("/upload")
def upload_files(files: list[UploadFile]):
    """Upload PDF, TXT, or MD files to the knowledge base."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    # Validate every file before writing anything, so a bad file in the batch
    # cannot leave earlier files on disk but un-indexed.
    names: list[str] = []
    for file in files:
        name = safe_filename(file.filename)
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext or '(none)'}. "
                f"Allowed: {sorted(ALLOWED_EXTS)}",
            )
        names.append(name)

    # Locked from before the first write, so that no other request indexes a
    # half-written file, or writes to or deletes the same one.
    with write_lock:
        # Before writing: an upload into an unexpectedly empty data directory
        # would make it look intact, and the next start would drop everything else.
        get_index()

        saved_paths: list[Path] = []
        for file, name in zip(files, names):
            dest = DATA_DIR / name
            with open(dest, "wb") as f:
                shutil.copyfileobj(file.file, f)
            saved_paths.append(dest)

        result = add_documents(saved_paths)
    summary = ", ".join(f"{n} {status}" for status, n in result["files"].items())
    return {"message": f"Files: {summary}.", **result}


@app.get("/documents")
def get_documents():
    """List documents, including any that are on disk or in the index only."""
    return {"documents": list_documents()}


@app.delete("/documents/{name:path}")
def remove_document(name: str):
    """Delete a document's file and everything indexed from it."""
    if not delete_document(name):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"message": "Document deleted.", "name": name}


@app.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest):
    """Ask a question against the indexed documents."""
    result = query(req.question, top_k=req.top_k)
    return result


@app.get("/health")
async def health():
    return {"status": "ok"}
