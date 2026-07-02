"""Shared utilities for extracting text from LLM message content.

Message ``content`` fields can be a plain string (OpenAI style) or a
list of typed content blocks (Anthropic style).  Many modules across the
codebase repeat the same ``isinstance`` dispatch to pull text out of
either format.  This module centralises that logic.
"""

from __future__ import annotations

from typing import Any


def extract_text_from_content(content: Any) -> str:
    """Return the concatenated text from a message ``content`` value.

    Handles both plain-string and Anthropic-style content-block lists
    (blocks with ``{"type": "text", "text": "..."}``).  Non-text blocks
    are silently skipped.

    Returns an empty string when *content* is ``None``, empty, or an
    unrecognised type.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if text:
                    parts.append(str(text))
        return "\n".join(parts) if parts else ""
    return str(content) if content else ""


def extract_text_from_message(message: dict[str, Any]) -> str:
    """Convenience wrapper: extract text from ``message["content"]``."""
    return extract_text_from_content(message.get("content", ""))


def iter_text_blocks(
    content: Any,
) -> list[tuple[int, dict[str, Any]]]:
    """Yield ``(index, block)`` pairs for text blocks in *content*.

    Only meaningful when *content* is a list of dicts; returns an empty
    list for plain strings or other types.
    """
    if not isinstance(content, list):
        return []
    return [
        (i, block)
        for i, block in enumerate(content)
        if isinstance(block, dict) and block.get("type") == "text"
    ]
