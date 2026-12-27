"""Turn the bytes of a .txt or .md file into text, or say why that failed.

LlamaIndex decodes text files as UTF-8 and silently drops every byte that does
not fit. A Windows-1252 "café" becomes "caf", and UTF-16 text keeps a NUL after
each letter, so it is indexed but searches are unlikely to match it.
"""

import codecs

# UTF-32 first: its little-endian mark starts with the UTF-16 one.
_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
    (codecs.BOM_UTF8, "utf-8-sig"),
)
_SAVE_AS_UTF8 = "Save it as UTF-8 and upload it again."
# Accents and curly quotes are a small share of Western European text. A higher
# share means another alphabet or binary data, which Windows-1252 would garble.
_MAX_NON_ASCII = 0.3


class UnreadableFileError(ValueError):
    """The file has no usable text. The message is safe to show to clients."""


def _utf16_without_bom(data: bytes) -> str | None:
    """Guess the byte order from where the NULs are. Works for Latin text only."""
    half = len(data) // 2
    if not half or len(data) % 2:
        return None
    even, odd = data[::2].count(0) / half, data[1::2].count(0) / half
    if odd >= 0.4 and even <= 0.05:
        return "utf-16-le"
    if even >= 0.4 and odd <= 0.05:
        return "utf-16-be"
    return None


def _decode_legacy(data: bytes) -> tuple[str, str]:
    """Text that is not valid UTF-8: damaged UTF-8, or Windows-1252."""
    replaced = data.decode("utf-8", errors="replace")
    kept = data.decode("utf-8", errors="ignore")
    bad = len(replaced) - len(kept)
    if sum(not ch.isascii() for ch in kept) >= bad:
        return replaced, f"{bad} unreadable character(s) were replaced with \ufffd."

    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        text = ""
    visible = [ch for ch in text if not ch.isspace()]
    non_ascii = sum(not ch.isascii() for ch in visible)
    if (
        not visible
        or non_ascii > _MAX_NON_ASCII * len(visible)
        or any(ord(ch) < 32 for ch in visible)
    ):
        raise UnreadableFileError(f"The text encoding was not recognised. {_SAVE_AS_UTF8}")
    return text, "Not UTF-8, so it was read as Windows-1252. Check accents and quotation marks."


def decode_text(data: bytes) -> tuple[str, str | None]:
    """Return the text and an optional warning, or raise ``UnreadableFileError``."""
    encoding = next((enc for bom, enc in _BOMS if data.startswith(bom)), None)
    encoding = encoding or _utf16_without_bom(data)
    warning = None
    try:
        text = data.decode(encoding or "utf-8")
    except UnicodeDecodeError:
        if encoding and encoding != "utf-8-sig":
            raise UnreadableFileError(
                f"The file looks like {encoding.upper()} but is damaged. {_SAVE_AS_UTF8}"
            ) from None
        if b"\0" not in data:
            text, warning = _decode_legacy(data.removeprefix(codecs.BOM_UTF8))
        else:
            text = "\0"
    if "\0" in text:
        raise UnreadableFileError(
            f"The file contains NUL characters, so it is not plain text. {_SAVE_AS_UTF8}"
        )
    return text, warning
