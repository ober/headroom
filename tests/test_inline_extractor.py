"""Tests for headroom.memory.inline_extractor module."""

from __future__ import annotations

from headroom.memory.inline_extractor import (
    MEMORY_INSTRUCTION,
    MEMORY_INSTRUCTION_SHORT,
    ParsedResponse,
    inject_memory_instruction,
    parse_response_with_memory,
)


# ---------------------------------------------------------------------------
# inject_memory_instruction
# ---------------------------------------------------------------------------
class TestInjectMemoryInstruction:
    def test_appends_to_existing_system(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
        result = inject_memory_instruction(messages, short=True)
        assert result[0]["role"] == "system"
        assert "You are helpful." in result[0]["content"]
        assert "memory" in result[0]["content"].lower()

    def test_creates_system_if_missing(self):
        messages = [{"role": "user", "content": "Hi"}]
        result = inject_memory_instruction(messages, short=True)
        assert result[0]["role"] == "system"
        assert "memory" in result[0]["content"].lower()
        assert result[1]["role"] == "user"

    def test_short_instruction_used(self):
        messages = [{"role": "system", "content": "Base."}]
        result = inject_memory_instruction(messages, short=True)
        assert MEMORY_INSTRUCTION_SHORT in result[0]["content"]

    def test_long_instruction_used(self):
        messages = [{"role": "system", "content": "Base."}]
        result = inject_memory_instruction(messages, short=False)
        assert MEMORY_INSTRUCTION in result[0]["content"]

    def test_does_not_modify_original(self):
        messages = [{"role": "system", "content": "Original."}]
        inject_memory_instruction(messages)
        assert messages[0]["content"] == "Original."

    def test_preserves_other_messages(self):
        messages = [
            {"role": "system", "content": "Sys."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = inject_memory_instruction(messages)
        assert len(result) == 3
        assert result[1]["content"] == "Hello"
        assert result[2]["content"] == "Hi there"


# ---------------------------------------------------------------------------
# parse_response_with_memory
# ---------------------------------------------------------------------------
class TestParseResponseWithMemory:
    def test_no_memory_block(self):
        text = "This is a normal response without any memory tags."
        parsed = parse_response_with_memory(text)
        assert parsed.content == text
        assert parsed.memories == []
        assert parsed.raw == text

    def test_empty_memories(self):
        text = 'Here is my answer.\n\n<memory>{"memories": []}</memory>'
        parsed = parse_response_with_memory(text)
        assert parsed.content == "Here is my answer."
        assert parsed.memories == []

    def test_single_memory(self):
        text = (
            'Great choice!\n\n<memory>{"memories": [{"content": "User prefers Python"}]}</memory>'
        )
        parsed = parse_response_with_memory(text)
        assert "Great choice!" in parsed.content
        assert "<memory>" not in parsed.content
        assert len(parsed.memories) == 1
        assert parsed.memories[0]["content"] == "User prefers Python"

    def test_multiple_memories(self):
        text = (
            "Response here.\n\n"
            '<memory>{"memories": ['
            '{"content": "Fact one"}, '
            '{"content": "Fact two"}'
            "]}</memory>"
        )
        parsed = parse_response_with_memory(text)
        assert len(parsed.memories) == 2
        assert parsed.memories[0]["content"] == "Fact one"
        assert parsed.memories[1]["content"] == "Fact two"

    def test_invalid_json_returns_empty(self):
        text = "Response.\n\n<memory>NOT VALID JSON</memory>"
        parsed = parse_response_with_memory(text)
        assert parsed.memories == []
        assert "Response." in parsed.content

    def test_case_insensitive_tags(self):
        text = 'Response.\n\n<MEMORY>{"memories": [{"content": "test"}]}</MEMORY>'
        parsed = parse_response_with_memory(text)
        assert len(parsed.memories) == 1

    def test_raw_preserved(self):
        text = 'Answer.\n<memory>{"memories": []}</memory>'
        parsed = parse_response_with_memory(text)
        assert parsed.raw == text

    def test_memory_at_end_stripped(self):
        text = 'Some answer text.\n\n<memory>{"memories": [{"content": "note"}]}</memory>'
        parsed = parse_response_with_memory(text)
        assert parsed.content.strip() == "Some answer text."
        assert "<memory>" not in parsed.content

    def test_whitespace_in_memory_block(self):
        text = 'Answer.\n\n<memory>\n  {"memories": [{"content": "note"}]}\n</memory>'
        parsed = parse_response_with_memory(text)
        assert len(parsed.memories) == 1
        assert parsed.memories[0]["content"] == "note"


# ---------------------------------------------------------------------------
# ParsedResponse
# ---------------------------------------------------------------------------
class TestParsedResponse:
    def test_fields(self):
        pr = ParsedResponse(
            content="hello",
            memories=[{"content": "fact"}],
            raw="hello <memory>{...}</memory>",
        )
        assert pr.content == "hello"
        assert len(pr.memories) == 1
        assert pr.raw.startswith("hello")
