import sys
from unittest.mock import MagicMock

# Prevent application argument parsing during import
sys.modules["modules.shared"] = MagicMock()

import pytest
from modules.grammar.grammar_utils import parse_char


@pytest.mark.parametrize(
    ("src", "expected_char", "expected_remaining"),
    [
        # Regular characters
        ("a", "a", ""),
        ("hello", "h", "ello"),
        (" ", " ", ""),
        ("1abc", "1", "abc"),

        # Hexadecimal escapes
        (r"\x41", "A", ""),
        (r"\x41hello", "A", "hello"),

        # Unicode escapes
        (r"\u0041", "A", ""),
        (r"\u03A9", "Ω", ""),
        (r"\U00000041", "A", ""),
        (r"\U0001F600", "😀", ""),

        # Escaped special characters
        (r'\"', '"', ""),
        (r"\[", "[", ""),
        (r"\]", "]", ""),
        (r"\-", "-", ""),
        (r"\\", "\\", ""),

        # Named escape sequences
        (r"\r", "\r", ""),
        (r"\n", "\n", ""),
        (r"\t", "\t", ""),

        # Escape followed by remaining input
        (r"\nhello", "\n", "hello"),
        (r"\x41abc", "A", "abc"),
        (r"\u0041abc", "A", "abc"),
        (r"\U00000041abc", "A", "abc"),
    ],
)

def test_parse_char(src, expected_char, expected_remaining):
    char, remaining = parse_char(src)

    assert char == expected_char
    assert remaining == expected_remaining

@pytest.mark.parametrize(
    "src",
    [
        r"\q",
        r"\z",
        r"\a",
    ],
)
def test_parse_char_unknown_escape(src):
    with pytest.raises(RuntimeError, match="unknown escape"):
        parse_char(src)


def test_parse_char_empty_input():
    with pytest.raises(RuntimeError, match="unexpected end of input"):
        parse_char("")

def test_parse_char_backslash_only():
    with pytest.raises(IndexError):
        parse_char("\\")
