"""Idempotent file ingestion: content-addressed document IDs plus a set diff.

Each document gets the ID ``<file key>#<sha256 of the file bytes>#<part>``, so
"is this exact file already indexed?" is an ID lookup. LlamaIndex's own
``refresh_ref_docs`` is not enough here: its hash covers metadata such as the
last-modified date (so an unchanged file is re-embedded on another day), and it
never removes trailing parts when, say, a PDF loses pages.

This module does not import llama_index, so it can be tested without it.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path


def file_key(path: Path, root: Path) -> str:
    """Stable name for a file: relative to ``root`` when inside it."""
    path, root = path.resolve(), root.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def assign_ids(documents: list, path: Path, root: Path) -> list:
    """Set content-addressed IDs on the documents loaded from one file."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for part, doc in enumerate(documents):
        doc.id_ = f"{file_key(path, root)}#{digest}#{part}"
    return documents


def _indexed_ids(index, path: Path, root: Path) -> set[str]:
    """IDs already indexed for ``path``.

    Also matches on ``file_path`` metadata, so entries written with random IDs
    before this module existed are found and replaced.
    """
    key = file_key(path, root)
    return {
        doc_id
        for doc_id, info in index.ref_doc_info.items()
        if doc_id.rsplit("#", 2)[0] == key or (info.metadata or {}).get("file_path") == str(path)
    }


def sync_file(index, documents: list, path: Path, root: Path) -> str:
    """Make ``index`` hold exactly ``documents`` for ``path``.

    Returns ``"added"``, ``"updated"``, ``"unchanged"`` or ``"failed"``. The
    reader returns no documents for a file it cannot parse; that counts as
    failed and must not wipe the version already indexed. New content is
    inserted before stale content is deleted, so a failed embedding call leaves
    the previous version searchable, and a retry completes the sync.
    """
    if not documents:
        return "failed"

    existing = _indexed_ids(index, path, root)
    wanted = assign_ids(documents, path, root)
    missing = [d for d in wanted if d.id_ not in existing]
    stale = existing - {d.id_ for d in wanted}

    for doc in missing:
        index.insert(doc)
    for doc_id in sorted(stale):
        index.delete_ref_doc(doc_id, delete_from_docstore=True)

    if not missing and not stale:
        return "unchanged"
    return "updated" if existing else "added"


def list_source_files(directory: Path, exts: Iterable[str], skip: Iterable[Path] = ()) -> list[Path]:
    """Supported, non-hidden files under ``directory``, minus ``skip``."""
    exts, skipped = set(exts), {p.resolve() for p in skip}
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() in exts
        and not any(part.startswith(".") for part in p.relative_to(directory).parts)
        and p.resolve() not in skipped
    )
