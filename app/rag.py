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
from app.ingest import assign_ids, list_source_files, sync_file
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
    index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    return index


def get_index(skip: Iterable[Path] = ()) -> VectorStoreIndex:
    """Load the persisted index or build one from the data directory.

    ``skip`` lists files to leave out of a fresh build because the caller is
    about to index them itself.
    """
    global _index
    if _index is not None:
        return _index

    if (STORAGE_DIR / "docstore.json").exists():
        storage_context = StorageContext.from_defaults(
            persist_dir=str(STORAGE_DIR)
        )
        _index = load_index_from_storage(storage_context)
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
        index.storage_context.persist(persist_dir=str(STORAGE_DIR))
    return counts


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
