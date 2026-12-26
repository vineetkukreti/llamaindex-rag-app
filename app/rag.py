from collections.abc import Iterable
from pathlib import Path

from llama_index.core import (
    ChatPromptTemplate,
    Document,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from app.config import DATA_DIR, OPENAI_API_KEY, STORAGE_DIR
from app.ingest import (
    assign_ids,
    file_key,
    ids_by_key,
    list_source_files,
    remove_key,
    remove_missing,
    sync_file,
)
from app.prompts import QA_MESSAGES, REFINE_MESSAGES, REFUSAL

Settings.llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
Settings.embed_model = OpenAIEmbedding(
    model="text-embedding-3-small", api_key=OPENAI_API_KEY
)

SOURCE_EXTS = {".pdf", ".txt", ".md"}

QA_TEMPLATE = ChatPromptTemplate.from_messages(QA_MESSAGES)
REFINE_TEMPLATE = ChatPromptTemplate.from_messages(REFINE_MESSAGES)

_index: VectorStoreIndex | None = None


def _load_file(path: Path) -> list[Document]:
    return SimpleDirectoryReader(input_files=[str(path)]).load_data()


def _build_index(paths: list[Path]) -> VectorStoreIndex:
    documents = [
        doc for path in paths for doc in assign_ids(_load_file(path), path, DATA_DIR)
    ]
    index = VectorStoreIndex.from_documents(documents)
    _persist(index)
    return index


def _persist(index: VectorStoreIndex) -> None:
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))


def _load_saved() -> VectorStoreIndex | None:
    """The index as saved on disk, which may not match the data directory."""
    if not (STORAGE_DIR / "docstore.json").exists():
        return None
    return load_index_from_storage(StorageContext.from_defaults(persist_dir=str(STORAGE_DIR)))


def _reconcile(index: VectorStoreIndex, skip: Iterable[Path]) -> None:
    """Make a saved index match the files that are in the data directory now."""
    # Saved before anything is embedded: forgetting a deleted file must not
    # depend on the embedding API being up.
    if remove_missing(index, list_source_files(DATA_DIR, SOURCE_EXTS), DATA_DIR):
        _persist(index)

    paths = list_source_files(DATA_DIR, SOURCE_EXTS, skip)
    results = {sync_file(index, _load_file(path), path, DATA_DIR) for path in paths}
    if results & {"added", "updated"}:
        _persist(index)


def get_index(skip: Iterable[Path] = ()) -> VectorStoreIndex:
    """Load the persisted index or build one from the data directory.

    A persisted index is first brought in line with the data directory: files
    deleted, added or edited while the app was down are removed or indexed.
    Raises ``DataDirEmptyError`` rather than wiping it when no files are left.

    ``skip`` lists files not to index here because the caller is about to
    index them itself.
    """
    global _index
    if _index is not None:
        return _index

    if (saved := _load_saved()) is not None:
        _reconcile(saved, skip)
        _index = saved  # only once in sync, so a failure is retried
    elif paths := list_source_files(DATA_DIR, SOURCE_EXTS, skip):
        _index = _build_index(paths)
    else:
        _index = VectorStoreIndex([])

    return _index


def add_documents(file_paths: list[Path]) -> dict[str, int]:
    """Index files idempotently.

    Re-adding an unchanged file is a no-op (no embedding calls), and a changed
    file replaces its previous version. Returns the number of files that were
    ``added``, ``updated``, ``unchanged`` and ``failed`` (could not be parsed).
    """
    paths = list(dict.fromkeys(file_paths))
    # Uploads are saved to DATA_DIR first, so a fresh build must skip them or
    # they would be reported as unchanged.
    index = get_index(skip=paths)

    counts = {"added": 0, "updated": 0, "unchanged": 0, "failed": 0}
    for path in paths:
        counts[sync_file(index, _load_file(path), path, DATA_DIR)] += 1

    if counts["added"] or counts["updated"]:
        _persist(index)
    return counts


def _files_by_name() -> dict[str, Path]:
    return {
        path.relative_to(DATA_DIR).as_posix(): path
        for path in list_source_files(DATA_DIR, SOURCE_EXTS)
    }


def list_documents() -> list[dict]:
    """Every document on disk or in the index, by name relative to the data directory.

    Reads the index without syncing it, so it makes no embedding calls and also
    works when ``get_index`` refuses to load.
    """
    index = _index if _index is not None else _load_saved()
    indexed = set(ids_by_key(index, DATA_DIR)) if index is not None else set()
    files = _files_by_name()
    documents = {name: file_key(path, DATA_DIR) in indexed for name, path in files.items()}
    # Indexed, but deleted by hand since the app started. Absolute keys are
    # files outside the data directory; their server paths are not for clients.
    on_disk = {file_key(path, DATA_DIR) for path in files.values()}
    for key in indexed - on_disk:
        if key and not Path(key).is_absolute():
            documents[key] = True
    return [
        {"name": name, "on_disk": name in files, "indexed": documents[name]}
        for name in sorted(documents)
    ]


def delete_document(name: str) -> bool:
    """Delete a document from the data directory, the index and the saved index.

    ``name`` is only ever compared with known names, never joined to a path, so
    it cannot reach other files. Makes no embedding calls. Returns False if the
    document is unknown.
    """
    index = _index if _index is not None else _load_saved()
    path = _files_by_name().get(name)
    key = file_key(path, DATA_DIR) if path else name

    # File first: if the index update then fails, the next start finishes it.
    if path:
        path.unlink()
    removed = index is not None and remove_key(index, key, DATA_DIR)
    if removed:
        _persist(index)
    return path is not None or removed


def query(question: str, top_k: int = 3) -> dict:
    """Query the index and return the response with source nodes.

    The answer is ``REFUSAL`` when nothing was retrieved (e.g. an empty index).
    """
    index = get_index()
    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        text_qa_template=QA_TEMPLATE,
        refine_template=REFINE_TEMPLATE,
    )
    response = query_engine.query(question)

    sources = []
    for node in response.source_nodes:
        sources.append(
            {
                "text": node.text[:500],
                "score": round(node.score, 4) if node.score is not None else None,
                "metadata": node.metadata,
            }
        )

    # LlamaIndex answers "Empty Response" when there are no nodes to read.
    answer = str(response) if response.source_nodes else REFUSAL
    return {"answer": answer, "sources": sources}
