import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.rag import add_documents, query
from app.security import UI_HEADERS

app = FastAPI(title="RAG API", description="RAG application powered by LlamaIndex")

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTS = {".pdf", ".txt", ".md"}
MAX_TOP_K = 20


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
async def upload_files(files: list[UploadFile]):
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

    saved_paths: list[Path] = []
    for file, name in zip(files, names):
        dest = DATA_DIR / name
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_paths.append(dest)

    counts = add_documents(saved_paths)
    summary = ", ".join(f"{n} {status}" for status, n in counts.items())
    return {"message": f"Files: {summary}.", "files": counts}


@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    """Ask a question against the indexed documents."""
    result = query(req.question, top_k=req.top_k)
    return result


@app.get("/health")
async def health():
    return {"status": "ok"}
