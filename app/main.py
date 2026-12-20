import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import DATA_DIR
from app.rag import add_documents, query

app = FastAPI(title="RAG API", description="RAG application powered by LlamaIndex")

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
async def root():
    return FileResponse(STATIC_DIR / "index.html")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.post("/upload")
async def upload_files(files: list[UploadFile]):
    """Upload PDF, TXT, or MD files to the knowledge base."""
    allowed_exts = {".pdf", ".txt", ".md"}
    saved_paths: list[Path] = []

    # Validate everything before writing anything, so a bad file in a batch
    # leaves the data directory untouched.
    names: list[str] = []
    for file in files:
        # Strip any client-supplied directory components ("../../etc/x.txt")
        # to prevent path traversal outside DATA_DIR.
        name = Path(file.filename or "").name
        if not name or name.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid filename.")
        ext = Path(name).suffix.lower()
        if ext not in allowed_exts:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {sorted(allowed_exts)}",
            )
        names.append(name)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for file, name in zip(files, names):
        dest = DATA_DIR / name
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_paths.append(dest)

    count = add_documents(saved_paths)
    return {"message": f"Indexed {count} document chunks from {len(files)} file(s)."}


@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    """Ask a question against the indexed documents."""
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    result = query(req.question, top_k=req.top_k)
    return result


@app.get("/health")
async def health():
    return {"status": "ok"}
