"""Idempotent file ingestion: content-addressed document IDs plus a set diff.

Each document gets the ID ``<file key>#<sha256 of format and content>#<part>``,
so "is this exact file already indexed?" is an ID lookup. LlamaIndex's own
``refresh_ref_docs`` is not enough here: its hash covers metadata such as the
last-modified date (so an unchanged file is re-embedded on another day), and it
never removes trailing parts when, say, a PDF loses pages.

This module does not import llama_index, so it can be tested without it.
"""

import hashlib
import re
from collections.abc import Callable, Iterable
from pathlib import Path

# Bump when the text prepared for the embedding model or the LLM changes. It is
# part of every ID, so entries in an older format no longer match and each file
# is embedded again, new version first, the next time the index is loaded.
# 2: chunks carry the file's name, no longer its full path on the server.
INDEX_FORMAT = 2

# What is known about a chunk besides its text. Everything here is stored, sent
# to OpenAI with the chunk, and returned to clients by /query.
PUBLIC_METADATA = ("file_name", "page_label")

_CONTENT_ID = re.compile(r"(.+)#[0-9a-f]{64}#\d+", re.DOTALL)


class DataDirEmptyError(RuntimeError):
    """The data directory has no documents, but the saved index does."""


def file_key(path: Path, root: Path) -> str:
    """Stable name for a file: relative to ``root`` when inside it."""
    path, root = path.resolve(), root.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def public_metadata(metadata: dict) -> dict:
    """Only the allowed fields, so a new reader field cannot leak by default."""
    return {key: metadata[key] for key in PUBLIC_METADATA if key in metadata}


def display_name(path: Path, root: Path) -> str:
    """Name of a file for clients and models: never a path outside ``root``."""
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


def assign_ids(documents: list, path: Path, root: Path, content: bytes | None = None) -> list:
    """Set content-addressed IDs and return the documents that have any text.

    ``content`` is what identifies this version; by default the file's bytes.
    Parts are numbered before blank ones (e.g. scanned PDF pages) are dropped,
    so the ID of a page does not depend on which other pages have text.
    """
    content = path.read_bytes() if content is None else content
    digest = hashlib.sha256(b"format %d\n" % INDEX_FORMAT + content).hexdigest()
    for part, doc in enumerate(documents):
        doc.id_ = f"{file_key(path, root)}#{digest}#{part}"
    return [doc for doc in documents if doc.text.strip()]


def ids_by_key(index, root: Path) -> dict[str | None, set[str]]:
    """Indexed document IDs grouped by the file they came from.

    Entries written with random IDs before this module existed are matched by
    their ``file_path`` metadata. ``None`` groups entries with no known file.
    """
    groups: dict[str | None, set[str]] = {}
    for doc_id, info in index.ref_doc_info.items():
        if match := _CONTENT_ID.fullmatch(doc_id):
            key = match[1]
        else:
            source = (info.metadata or {}).get("file_path")
            key = file_key(Path(source), root) if source else None
        groups.setdefault(key, set()).add(doc_id)
    return groups


def _delete_ids(index, doc_ids: Iterable[str]) -> None:
    for doc_id in sorted(doc_ids):
        index.delete_ref_doc(doc_id, delete_from_docstore=True)


def remove_key(index, key: str, root: Path) -> bool:
    """Remove everything indexed for one file. False if there was nothing."""
    doc_ids = ids_by_key(index, root).get(key, set())
    _delete_ids(index, doc_ids)
    return bool(doc_ids)


def remove_missing(index, paths: Iterable[Path], root: Path) -> bool:
    """Remove every entry that does not belong to one of ``paths``.

    ``paths`` are the files that exist now. If there are none, a missing or
    unmounted folder is likelier than a deliberate clear-out, so this raises
    ``DataDirEmptyError`` and removes nothing. Returns whether it removed any.
    """
    groups = ids_by_key(index, root)
    keep = {file_key(p, root) for p in paths}
    if groups and not keep:
        raise DataDirEmptyError(
            "The data directory has no documents, but the saved index does. "
            "Restore the files, or delete the storage directory to start empty."
        )
    gone = groups.keys() - keep
    _delete_ids(index, (doc_id for key in gone for doc_id in groups[key]))
    return bool(gone)


def replace_documents(index, new: list, stale: Iterable[str]) -> None:
    """Insert ``new`` documents, then delete the ones with ``stale`` IDs."""
    for doc in new:
        index.insert(doc)
    _delete_ids(index, stale)


def sync_file(
    index,
    documents: list,
    path: Path,
    root: Path,
    content: bytes | None = None,
    replace: Callable[..., None] = replace_documents,
) -> str:
    """Make ``index`` hold exactly ``documents`` for ``path``.

    Returns ``"added"``, ``"updated"``, ``"unchanged"`` or ``"failed"``. Two
    cases fail. A file that cannot be parsed has no documents, and must not wipe
    the version already indexed. A file that was read but holds no text does
    remove it, because that text is no longer in the file. New content is
    inserted before stale content is deleted, so a failed embedding call leaves
    the previous version searchable, and a retry completes the sync. ``replace``
    makes the change, with the arguments of ``replace_documents``.
    """
    if not documents:
        return "failed"

    existing = ids_by_key(index, root).get(file_key(path, root), set())
    wanted = assign_ids(documents, path, root, content)
    missing = [d for d in wanted if d.id_ not in existing]
    stale = existing - {d.id_ for d in wanted}

    replace(index, missing, stale)

    if not wanted:
        return "failed"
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
