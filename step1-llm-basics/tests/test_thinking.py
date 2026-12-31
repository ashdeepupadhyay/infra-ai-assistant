from types import SimpleNamespace

from step1_llm.thinking import (
    ThinkingStreamParser,
    extract_reasoning_field,
    split_thinking_text,
)


def test_split_thinking_text_single_block() -> None:
    raw = "<think>Check port 8443 and upstream logs.</think>\nRestart Nginx upstream."
    answer, reasoning = split_thinking_text(raw)
    assert answer == "Restart Nginx upstream."
    assert reasoning == "Check port 8443 and upstream logs."


def test_split_thinking_text_multiple_and_unclosed() -> None:
    raw = "<think>step 1</think>Answer A.<think>unfinished reasoning"
    answer, reasoning = split_thinking_text(raw)
    assert answer == "Answer A."
    assert reasoning == "step 1\n\nunfinished reasoning"


def test_split_thinking_text_plain() -> None:
    answer, reasoning = split_thinking_text("  Keepalive reduces handshakes.  ")
    assert answer == "Keepalive reduces handshakes."
    assert reasoning == ""


def test_stream_parser_handles_split_tags_across_chunks() -> None:
    parser = ThinkingStreamParser()
    chunks = ["<th", "ink>Plan", "ning</t", "hink>Hello ", "world"]
    events: list[tuple[str, str]] = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.flush())

    reasoning = "".join(text for ch, text in events if ch == "reasoning")
    answer = "".join(text for ch, text in events if ch == "answer")
    assert reasoning == "Planning"
    assert answer == "Hello world"


def test_stream_parser_flushes_partial_non_tag() -> None:
    parser = ThinkingStreamParser()
    events = parser.feed("Use 1 < 2 and keep <th") + parser.flush()
    assert "".join(text for ch, text in events if ch == "answer") == "Use 1 < 2 and keep <th"


def test_extract_reasoning_field_variants() -> None:
    assert extract_reasoning_field(SimpleNamespace(reasoning="abc")) == "abc"
    assert extract_reasoning_field(SimpleNamespace(reasoning_content="xyz")) == "xyz"
    assert extract_reasoning_field(SimpleNamespace(model_extra={"reasoning": "extra"})) == "extra"
    assert extract_reasoning_field(SimpleNamespace(content="nope")) == ""
