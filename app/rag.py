import logging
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
from llama_index.core.schema import BaseNode, NodeWithScore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from app.config import DATA_DIR, OPENAI_API_KEY, STORAGE_DIR
from app.decode import UnreadableFileError, decode_text
from app.ingest import (
    assign_ids,
    display_name,
    file_key,
    ids_by_key,
    list_source_files,
    public_metadata,
    remove_key,
    remove_missing,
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


def _read_file(path: Path) -> LoadedFile:
    content = path.read_bytes()
    text = reason = None
    if path.suffix.lower() in TEXT_EXTS:
        try:
            text, reason = decode_text(content)
        except UnreadableFileError as exc:
            return LoadedFile([], content, str(exc))
        # Identify text files by their text, so that a change in how they are
        # decoded replaces what was indexed before.
        content = text.encode()

    documents = SimpleDirectoryReader(input_files=[str(path)]).load_data()
    if text is not None:
        documents[0].set_content(text)  # the reader's own decoding is lossy
    for doc in documents:
        # The reader adds the full server path, which LlamaIndex would put in
        # front of every chunk it embeds or sends to the LLM.
        doc.metadata = public_metadata({**doc.metadata, "file_name": display_name(path, DATA_DIR)})
        doc.excluded_embed_metadata_keys = []
        doc.excluded_llm_metadata_keys = []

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


def _load_file(path: Path) -> LoadedFile:
    loaded = _read_file(path)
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
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))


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


def _replace(index: VectorStoreIndex, new: list[Document], stale: Iterable[str]) -> None:
    """``replace_documents`` in one step, as seen by searches in other threads.

    The slow part, embedding, comes first and leaves the index alone. So queries
    keep running on the old version, and if it fails nothing has changed.
    """
    nodes = {doc.id_: run_transformations([doc], Settings.transformations) for doc in new}
    flat = [node for group in nodes.values() for node in group]
    if flat:
        vectors = embed_nodes(flat, Settings.embed_model)
        for node in flat:
            node.embedding = vectors[node.node_id]
    with search_lock:
        replace_documents(_Prepared(index, nodes), new, stale)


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

    changed = False
    try:
        for path in list_source_files(DATA_DIR, SOURCE_EXTS, skip):
            changed |= _sync(index, path)[0] != "unchanged"
    finally:
        # Also after an error: a retry should not pay again for the files that
        # were embedded, which is all of them after a change of INDEX_FORMAT.
        if changed:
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


def add_documents(file_paths: list[Path]) -> dict:
    """Index files idempotently.

    Re-adding an unchanged file is a no-op (no embedding calls), and a changed
    file replaces its previous version. ``files`` in the result counts the
    files that were ``added``, ``updated``, ``unchanged`` and ``failed`` (no
    usable text). ``details`` has the name, status and reason for each file; a
    reason on a file that did not fail is a warning.
    """
    paths = list(dict.fromkeys(file_paths))
    counts = {"added": 0, "updated": 0, "unchanged": 0, "failed": 0}
    details = []
    with write_lock:
        # Uploads are saved to DATA_DIR first, so a fresh build must skip them
        # or they would be reported as unchanged.
        index = get_index(skip=paths)
        for path in paths:
            status, reason = _sync(index, path)
            counts[status] += 1
            details.append({"name": path.name, "status": status, "reason": reason})

        # A failed file counts: if it was emptied, its old text has been removed.
        if counts["unchanged"] < len(paths):
            _persist(index)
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
    return path is not None or removed


def _without_private_metadata(found: NodeWithScore) -> NodeWithScore:
    """A copy that is safe to send to the LLM and to clients.

    New entries have only public metadata. An entry from an older version still
    has the server path if its file can no longer be read, and so was kept.
    """
    node = found.node.model_copy(update={"metadata": public_metadata(found.node.metadata)})
    return NodeWithScore(node=node, score=found.score)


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
        nodes = [_without_private_metadata(n) for n in query_engine.retrieve(bundle)]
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
