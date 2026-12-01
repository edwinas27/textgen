import pytest

from modules import reasoning as target


@pytest.fixture
def formats(monkeypatch):
    """Provide predictable thinking formats for each test."""
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", None)]
    )


# --------------------------------------------------
# 1. Empty and ordinary input
# --------------------------------------------------

def test_empty_string(formats):
    assert target.extract_reasoning("") == (None, "")


def test_none_input(formats):
    assert target.extract_reasoning(None) == (None, None)


def test_text_without_thinking_tags(formats):
    text = "Hello, how are you?"
    assert target.extract_reasoning(text) == (None, text)


def test_empty_whitespace_input(formats):
    text = "   "
    assert target.extract_reasoning(text) == (None, text)


# --------------------------------------------------
# 2. Normal reasoning extraction
# --------------------------------------------------

def test_normal_thinking_block(formats):
    text = "<think>Let me think.</think>The answer is 42."

    assert target.extract_reasoning(text) == ("Let me think.", "The answer is 42.")


def test_reasoning_with_empty_content(formats):
    text = "<think></think>Answer"

    assert target.extract_reasoning(text) == ("", "Answer")


def test_reasoning_with_no_final_content(formats):
    text = "<think>Thinking...</think>"

    assert target.extract_reasoning(text) == ("Thinking...", "")


def test_text_before_thinking_block(formats):
    text = "Prefix <think>Reasoning</think>Answer"

    assert target.extract_reasoning(text) == ("Reasoning","Answer")


def test_final_content_leading_whitespace_is_removed(formats):
    text = "<think>Reasoning</think>   Answer"

    assert target.extract_reasoning(text) == ("Reasoning", "Answer")


# --------------------------------------------------
# 3. Missing end tag and content tag fallback
# --------------------------------------------------

def test_missing_end_tag(formats):
    text = "<think>Incomplete reasoning"

    assert target.extract_reasoning(text) == ("Incomplete reasoning", "")


def test_missing_end_tag_with_content_tag(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning<answer>Final answer"

    assert target.extract_reasoning(text) == ("Reasoning", "Final answer")


def test_end_tag_and_content_tag(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning</think><answer>Final answer"

    assert target.extract_reasoning(text) == ("Reasoning", "Final answer")


def test_end_tag_without_content_tag(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning</think>Final answer"

    assert target.extract_reasoning(text) == ("Reasoning", "Final answer")


def test_content_tag_before_end_tag_is_ignored(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning<answer>Inside</think>Outside"

    assert target.extract_reasoning(text) == ("Reasoning<answer>Inside", "Outside")


# --------------------------------------------------
# 4. Streaming and partial tags
# --------------------------------------------------

def test_partial_start_tag(formats):
    text = "<thi"

    assert target.extract_reasoning(text) == ("", "")


def test_partial_start_tag_with_whitespace(formats):
    text = "  <thi  "

    assert target.extract_reasoning(text) == ("", "")


def test_unrelated_partial_text_is_not_suppressed(formats):
    text = "<other"

    assert target.extract_reasoning(text) == (None, text)


def test_multiple_formats_find_partial_start(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [
            ("<analysis>", "</analysis>", None),
            ("<think>", "</think>", None),
        ]
    )

    assert target.extract_reasoning("<thi") == ("", "")


# --------------------------------------------------
# 5. End-only formats
# --------------------------------------------------

def test_end_only_format(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [(None, "</think>", None)]
    )

    text = "Reasoning content</think>Final answer"

    assert target.extract_reasoning(text) == ("Reasoning content", "Final answer")


def test_end_only_format_without_end_tag(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [(None, "</think>", None)]
    )

    text = "Ordinary text"

    assert target.extract_reasoning(text) == (None, text)


# --------------------------------------------------
# 6. HTML-escaped input
# --------------------------------------------------

def test_html_escaped_tags(formats):
    text = "&lt;think&gt;Reasoning&lt;/think&gt;Answer"

    assert target.extract_reasoning(
        text,
        html_escaped=True
    ) == ("Reasoning", "Answer")


def test_html_escaped_partial_start_tag(formats):
    text = "&lt;thi"

    assert target.extract_reasoning(
        text,
        html_escaped=True
    ) == ("", "")


def test_unescaped_tags_do_not_match_escaped_input(formats):
    text = "&lt;think&gt;Reasoning&lt;/think&gt;Answer"

    assert target.extract_reasoning(
        text,
        html_escaped=False
    ) == (None, text)

# --------------------------------------------------
# 7. GPT-OSS framing behavior
# --------------------------------------------------


def test_gpt_oss_incomplete_framing_is_suppressed(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning</think><|start|>"

    assert target.extract_reasoning(text) == ("Reasoning", "")


def test_gpt_oss_partial_framing_is_suppressed(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning</think><|sta"

    assert target.extract_reasoning(text) == ("Reasoning","")


def test_gpt_oss_framing_with_following_text(monkeypatch):
    monkeypatch.setattr(
        target,
        "THINKING_FORMATS",
        [("<think>", "</think>", "<answer>")]
    )

    text = "<think>Reasoning</think><|start|>assistant"

    assert target.extract_reasoning(text) == ("Reasoning","")

def test_gpt_oss_framing_without_content_tag_is_preserved(formats):
    text = "<think>Reasoning</think><|start|>"

    assert target.extract_reasoning(text) == ("Reasoning","<|start|>")


# --------------------------------------------------
# 8. Standalone GPT-OSS final markers
# --------------------------------------------------

def test_standalone_full_final_marker(monkeypatch):
    monkeypatch.setattr(target, "THINKING_FORMATS", [])

    marker = "<|start|>assistant<|channel|>final<|message|>"
    text = "Previous reasoning" + marker + "Final answer"

    assert target.extract_reasoning(text) == ("Previous reasoning", "Final answer")


def test_standalone_short_final_marker(monkeypatch):
    monkeypatch.setattr(target, "THINKING_FORMATS", [])

    marker = "<|channel|>final<|message|>"
    text = "Previous reasoning" + marker + "Final answer"

    assert target.extract_reasoning(text) == ("Previous reasoning", "Final answer")


def test_standalone_final_marker_without_reasoning(monkeypatch):
    monkeypatch.setattr(target, "THINKING_FORMATS", [])

    marker = "<|channel|>final<|message|>"
    text = marker + "Final answer"

    assert target.extract_reasoning(text) == (None, "Final answer")


def test_standalone_final_marker_with_whitespace_before_it(monkeypatch):
    monkeypatch.setattr(target, "THINKING_FORMATS", [])

    marker = "<|channel|>final<|message|>"
    text = "   " + marker + "Final answer"

    assert target.extract_reasoning(text) == (None, "Final answer")


def test_no_standalone_marker_returns_original_text(monkeypatch):
    monkeypatch.setattr(target, "THINKING_FORMATS", [])

    text = "Just ordinary text"

    assert target.extract_reasoning(text) == (None, text)
