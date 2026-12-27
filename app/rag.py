import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from llama_index.core import (
    ChatPromptTemplate,
    Document,
    QueryBundle,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.utils import embed_nodes
from llama_index.core.ingestion import run_transformations
from llama_index.core.schema import BaseNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from app.config import DATA_DIR, OPENAI_API_KEY, STORAGE_DIR
from app.decode import UnreadableFileError, decode_text
from app.ingest import (
    EmbeddingFailedError,
    assign_ids,
    file_key,
    ids_by_key,
    list_source_files,
    remove_key,
    remove_missing,
    remove_staging,
    replace_documents,
    sync_file,
)
from app.locks import search_lock, write_lock
from app.prompts import QA_MESSAGES, REFINE_MESSAGES, REFUSAL

Settings.llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
Settings.embed_model = OpenAIEmbedding(
    model="text-embedding-3-small", api_key=OPENAI_API_KEY
)

logger = logging.getLogger(__name__)

SOURCE_EXTS = {".pdf", ".txt", ".md"}
TEXT_EXTS = {".txt", ".md"}

QA_TEMPLATE = ChatPromptTemplate.from_messages(QA_MESSAGES)
REFINE_TEMPLATE = ChatPromptTemplate.from_messages(REFINE_MESSAGES)

_index: VectorStoreIndex | None = None


class LoadedFile(NamedTuple):
    documents: list[Document]  # none if the file could not be read
    content: bytes  # identifies this version of the file
    reason: str | None  # what went wrong or needs checking, safe for clients


def _read_file(path: Path, source: Path) -> LoadedFile:
    content = source.read_bytes()
    text = reason = None
    if path.suffix.lower() in TEXT_EXTS:
        try:
            text, reason = decode_text(content)
        except UnreadableFileError as exc:
            return LoadedFile([], content, str(exc))
        # Identify text files by their text. For plain UTF-8 that is the same
        # hash as before, so nothing is embedded again. For other encodings it
        # differs, which replaces the garbled text older versions indexed.
        content = text.encode()

    documents = SimpleDirectoryReader(input_files=[str(source)]).load_data()
    if text is not None:
        documents[0].set_content(text)  # the reader's own decoding is lossy

    blank = sum(not doc.text.strip() for doc in documents)
    if not documents:
        reason = "The file could not be parsed. It may be damaged or password-protected."
    elif blank == len(documents):
        reason = "No text was found in the file."
        if text is None:
            reason += " If it is a scan, run text recognition (OCR) on it first."
    elif blank:
        reason = f"{blank} of {len(documents)} pages have no text and were skipped."
    return LoadedFile(documents, content, reason)


def _load_file(path: Path, source: Path | None = None) -> LoadedFile:
    """Read ``path``, or its new version waiting at ``source``."""
    loaded = _read_file(path, source or path)
    for doc in loaded.documents:
        if "file_path" in doc.metadata:
            doc.metadata["file_path"] = str(path)  # not where it was waiting
    if loaded.reason:
        # Files put in the data directory by hand have no upload response.
        logger.warning("%r: %s", path.name, loaded.reason)
    return loaded


def _build_index(paths: list[Path]) -> VectorStoreIndex:
    documents = []
    for path in paths:
        loaded = _load_file(path)
        documents += assign_ids(loaded.documents, path, DATA_DIR, loaded.content)
    index = VectorStoreIndex.from_documents(documents)
    _persist(index)
    return index


def _persist(index: VectorStoreIndex) -> None:
    """Save the index. If writing fails, e.g. on a full disk, the old save stays."""
    tmp = STORAGE_DIR / ".saving"
    shutil.rmtree(tmp, ignore_errors=True)  # left behind if a save was cut short
    try:
        index.storage_context.persist(persist_dir=str(tmp))
        for file in tmp.iterdir():
            os.replace(file, STORAGE_DIR / file.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _load_saved() -> VectorStoreIndex | None:
    """The index as saved on disk, which may not match the data directory."""
    if not (STORAGE_DIR / "docstore.json").exists():
        return None
    return load_index_from_storage(StorageContext.from_defaults(persist_dir=str(STORAGE_DIR)))


class _Prepared:
    """The index as ``replace_documents`` sees it, with embeddings already made."""

    def __init__(self, index: VectorStoreIndex, nodes: dict[str, list[BaseNode]]):
        self._index = index
        self._nodes = nodes
        self.delete_ref_doc = index.delete_ref_doc

    def insert(self, doc: Document) -> None:
        # What VectorStoreIndex.insert does after splitting and embedding.
        self._index.insert_nodes(self._nodes[doc.id_])
        self._index.docstore.set_document_hash(doc.id_, doc.hash)


class _Change(NamedTuple):
    """An embedded change that has not been applied to the index yet."""

    new: list[Document]
    nodes: dict[str, list[BaseNode]]
    stale: set[str]


def _prepare(new: list[Document], stale: Iterable[str]) -> _Change:
    """Do the slow part of a change, embedding, which leaves the index alone."""
    nodes = {doc.id_: run_transformations([doc], Settings.transformations) for doc in new}
    flat = [node for group in nodes.values() for node in group]
    if flat:
        vectors = embed_nodes(flat, Settings.embed_model)
        for node in flat:
            node.embedding = vectors[node.node_id]
    return _Change(new, nodes, set(stale))


def _apply(index: VectorStoreIndex, changes: Iterable[_Change]) -> None:
    """Make prepared changes in one step, as seen by searches in other threads."""
    with search_lock:
        for new, nodes, stale in changes:
            replace_documents(_Prepared(index, nodes), new, stale)


def _replace(index: VectorStoreIndex, new: list[Document], stale: Iterable[str]) -> None:
    """``replace_documents``, but queries see the old version until it is done."""
    _apply(index, [_prepare(new, stale)])


def _commit(index: VectorStoreIndex, changes: list[_Change], staged: dict[Path, Path]) -> None:
    """Move staged files into place and update the index: all of it or nothing.

    ``staged`` maps each file to its new version. The files go first: if the
    server is killed halfway, the next start indexes whatever is on disk.
    """
    global _index
    undo: list[tuple[Path, Path | None]] = []
    try:
        for path, source in staged.items():
            backup = None
            if path.exists():
                backup = source.with_name(f".old-{source.name}")  # uploads never start with "."
                shutil.copy2(path, backup)
            os.replace(source, path)
            undo.append((path, backup))
        if any(change.new or change.stale for change in changes):
            _apply(index, changes)
            _persist(index)
    except BaseException:
        # Drop the copy in memory: the next request loads the saved one, which
        # matches the restored files, so that needs no embedding calls.
        _index = None
        try:
            for path, backup in reversed(undo):
                if backup:
                    os.replace(backup, path)
                else:
                    path.unlink()
        except OSError as exc:  # must not be reported as "no documents were changed"
            raise RuntimeError("An upload failed and could not be undone") from exc
        raise


def _sync(index: VectorStoreIndex, path: Path) -> tuple[str, str | None]:
    """Index one file. Returns its status and the reason for any problem."""
    loaded = _load_file(path)
    status = sync_file(index, loaded.documents, path, DATA_DIR, loaded.content, _replace)
    return status, loaded.reason


def _reconcile(index: VectorStoreIndex, skip: Iterable[Path]) -> None:
    """Make a saved index match the files that are in the data directory now."""
    # Saved before anything is embedded: forgetting a deleted file must not
    # depend on the embedding API being up.
    if remove_missing(index, list_source_files(DATA_DIR, SOURCE_EXTS), DATA_DIR):
        _persist(index)

    paths = list_source_files(DATA_DIR, SOURCE_EXTS, skip)
    results = {_sync(index, path)[0] for path in paths}
    if results - {"unchanged"}:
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
    if _index is not None:  # no lock: queries must not wait for an upload
        return _index

    with write_lock:
        if _index is not None:  # another thread loaded it while this one waited
            return _index

        if (saved := _load_saved()) is not None:
            _reconcile(saved, skip)
            _index = saved  # only once in sync, so a failure is retried
        elif paths := list_source_files(DATA_DIR, SOURCE_EXTS, skip):
            _index = _build_index(paths)
        else:
            _index = VectorStoreIndex([])

        return _index


def _loaded_or_saved() -> VectorStoreIndex | None:
    """The index without syncing it. Waits for a load or save in progress."""
    if _index is not None:
        return _index
    with write_lock:  # or this could read half-written files
        return _index if _index is not None else _load_saved()


def add_documents(file_paths: list[Path], staging: Path | None = None) -> dict:
    """Index files idempotently, all of them or, after an error, none.

    With ``staging``, the new version of each file waits in that folder under
    the same name, and is moved to its path in ``file_paths`` once everything is
    embedded. After an error both the files and the index are as they were.
    Raises ``EmbeddingFailedError`` if a file cannot be embedded. A file that
    cannot be read is not moved, so any earlier version stays.

    Re-adding an unchanged file is a no-op (no embedding calls), and a changed
    file replaces its previous version. ``files`` in the result counts the
    files that were ``added``, ``updated``, ``unchanged`` and ``failed`` (no
    usable text). ``details`` has the name, status and reason for each file; a
    reason on a file that did not fail is a warning.
    """
    paths = list(dict.fromkeys(file_paths))
    counts = {"added": 0, "updated": 0, "unchanged": 0, "failed": 0}
    details = []
    changes: list[_Change] = []
    staged: dict[Path, Path] = {}

    def prepare(_index, new, stale):
        changes.append(_prepare(new, stale))

    with write_lock:
        # These files may already be in DATA_DIR, so a fresh build must skip
        # them or they would be reported as unchanged.
        index = get_index(skip=paths)
        for path in paths:
            source = staging / path.name if staging else path
            documents, content, reason = _load_file(path, source)
            try:
                status = sync_file(index, documents, path, DATA_DIR, content, prepare)
            except Exception as exc:
                logger.exception("Embedding %r failed", path.name)
                raise EmbeddingFailedError(
                    f"{path.name!r} could not be indexed because the embedding service "
                    "failed. No documents were changed. Try again later."
                ) from exc
            if staging and documents:
                staged[path] = source
            elif staging and path.exists():
                reason = f"{reason} The previous version was kept."
            counts[status] += 1
            details.append({"name": path.name, "status": status, "reason": reason})

        _commit(index, changes, staged)
    return {"files": counts, "details": details}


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
    index = _loaded_or_saved()
    with search_lock:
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
    with write_lock:
        index = _loaded_or_saved()
        path = _files_by_name().get(name)
        key = file_key(path, DATA_DIR) if path else name

        # File first: if the index update then fails, the next start finishes it.
        if path:
            path.unlink()
        with search_lock:
            removed = index is not None and remove_key(index, key, DATA_DIR)
        if removed:
            _persist(index)
        remove_staging(DATA_DIR)  # may hold a copy, if an upload was cut short
    return path is not None or removed


def query(question: str, top_k: int = 3) -> dict:
    """Query the index and return the response with source nodes.

    The answer is ``REFUSAL`` when nothing was retrieved (e.g. an empty index).
    """
    index = get_index()
    # The two slow steps, embedding the question and writing the answer, are
    # outside the lock, so they can overlap with other queries and uploads.
    bundle = QueryBundle(question)
    bundle.embedding = Settings.embed_model.get_agg_embedding_from_queries(bundle.embedding_strs)
    with search_lock:
        # Creating the engine reads the index too: it lists the node IDs.
        query_engine = index.as_query_engine(
            similarity_top_k=top_k,
            text_qa_template=QA_TEMPLATE,
            refine_template=REFINE_TEMPLATE,
        )
        nodes = query_engine.retrieve(bundle)
    response = query_engine.synthesize(bundle, nodes)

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
