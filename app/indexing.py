"""Index-maintenance helpers with no llama_index import, so they are unit-testable.

They operate on any object exposing the small slice of the ``VectorStoreIndex``
API used here: ``ref_doc_info``, ``delete_ref_doc`` and ``insert``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable


def _norm(path: Any) -> str | None:
    if not path:
        return None
    return str(Path(path).resolve())


def upsert_documents(index: Any, documents: Iterable[Any]) -> int:
    """Replace any previously indexed documents from the same source files.

    Re-uploading ``report.pdf`` used to insert a second copy of every chunk, so
    retrieval returned duplicates and stale content from the old version. Here
    every ref doc whose ``file_path`` metadata matches an incoming document is
    deleted (docstore included) before the new documents are inserted.
    Returns the number of stale ref docs removed.
    """
    documents = list(documents)
    incoming = {_norm(d.metadata.get("file_path")) for d in documents} - {None}
    stale = [
        ref_id
        for ref_id, info in dict(index.ref_doc_info).items()
        if _norm((info.metadata or {}).get("file_path")) in incoming
    ]
    for ref_id in stale:
        index.delete_ref_doc(ref_id, delete_from_docstore=True)
    for doc in documents:
        index.insert(doc)
    return len(stale)


def format_sources(nodes: Iterable[Any], max_chars: int = 500) -> list[dict]:
    """Serialise retrieved nodes; keeps a real 0.0 score (only ``None`` means unscored)."""
    return [
        {
            "text": n.text[:max_chars],
            "score": round(n.score, 4) if n.score is not None else None,
            "metadata": n.metadata,
        }
        for n in nodes
    ]
