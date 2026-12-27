"""Text decoding: right text, or a stated reason. Never silently wrong."""

import codecs

import pytest

from app.decode import UnreadableFileError, decode_text

SENTENCE = "The café’s limit is 42."


@pytest.mark.parametrize(
    "data",
    [
        SENTENCE.encode("utf-8"),
        SENTENCE.encode("utf-8-sig"),
        SENTENCE.encode("utf-16"),
        SENTENCE.encode("utf-16-le"),
        SENTENCE.encode("utf-16-be"),
        codecs.BOM_UTF16_BE + SENTENCE.encode("utf-16-be"),
        SENTENCE.encode("utf-32"),
    ],
    ids=["utf-8", "utf-8-bom", "utf-16", "utf-16-le", "utf-16-be", "utf-16-be-bom", "utf-32"],
)
def test_unicode_encodings_give_the_same_text(data):
    assert decode_text(data) == (SENTENCE, None)


def test_windows_1252_keeps_every_character_but_warns():
    text, warning = decode_text(SENTENCE.encode("cp1252"))
    assert text == SENTENCE
    assert "Windows-1252" in warning


def test_damaged_utf8_is_not_mistaken_for_windows_1252():
    text, warning = decode_text("café naïve ".encode() + b"\xff end")
    assert text == "café naïve \ufffd end"
    assert warning.startswith("1 unreadable character")


@pytest.mark.parametrize("text", ["", " \r\n\t", "plain ASCII", "नमस्ते दुनिया", "Привет, мир", "漢字"])
def test_valid_utf8_is_never_changed(text):
    assert decode_text(text.encode()) == (text, None)


@pytest.mark.parametrize(
    "data",
    [
        "Привет, мир".encode("cp1251"),
        "こんにちは世界".encode("shift_jis"),
        "नमस्ते दुनिया".encode("utf-16-le"),  # no byte-order mark, too few NULs to tell
        SENTENCE.encode("utf-16")[:-1],
        b"mostly text\x00 with a NUL",
        bytes(range(256)),
        b"\x89PNG\r\n\x1a\nIHDR and more text",
    ],
    ids=["cp1251", "shift-jis", "utf-16-hindi", "utf-16-cut", "nul", "binary", "png"],
)
def test_unknown_encodings_and_binary_data_are_refused(data):
    with pytest.raises(UnreadableFileError):
        decode_text(data)
