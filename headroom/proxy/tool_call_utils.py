"""Shared utilities for extracting and formatting tool calls across providers.

Three modules — ``memory_handler``, ``memory_tool_adapter``, and
``ccr/response_handler`` — each contained near-identical helpers for
extracting tool calls from an LLM response, reading tool names / IDs /
arguments, and formatting tool results back into provider format.  This
module consolidates that logic into provider-aware free functions so
every call-site shares the same implementation.
"""

from __future__ import annotations

import json
from typing import Any, Literal

Provider = Literal["anthropic", "openai", "gemini", "google", "generic"]


def extract_tool_calls(
    response: dict[str, Any],
    provider: str,
) -> list[dict[str, Any]]:
    """Extract tool calls from an LLM response based on provider format.

    Supports Anthropic (content blocks with ``type=tool_use``), OpenAI
    (Chat Completions ``message.tool_calls`` and Responses API
    ``output[*].type=function_call``), and Google/Gemini
    (``candidates[0].content.parts`` with ``functionCall``).
    """
    if provider == "anthropic":
        content = response.get("content", [])
        if isinstance(content, list):
            return [block for block in content if block.get("type") == "tool_use"]
        return []

    if provider == "openai":
        # Chat Completions format: choices[0].message.tool_calls
        choices = response.get("choices", [])
        if choices:
            message = choices[0].get("message", {})
            tc_list = list(message.get("tool_calls", []) or [])
            if tc_list:
                return tc_list

        # Responses API format: output[] with type=function_call
        output = response.get("output", [])
        if isinstance(output, list):
            fc_items = [
                item
                for item in output
                if isinstance(item, dict) and item.get("type") == "function_call"
            ]
            if fc_items:
                return fc_items

        return []

    if provider in ("gemini", "google"):
        candidates = response.get("candidates", [])
        if candidates:
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            return [p for p in parts if "functionCall" in p]
        return []

    # Generic fallback — try both Anthropic and OpenAI formats
    tool_calls: list[dict[str, Any]] = []

    content = response.get("content", [])
    if isinstance(content, list):
        tool_calls.extend([block for block in content if block.get("type") == "tool_use"])

    choices = response.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        tool_calls.extend(list(message.get("tool_calls", []) or []))

    return tool_calls


def get_tool_name(tool_call: dict[str, Any], provider: str) -> str:
    """Return the tool/function name from a tool call dict."""
    if provider == "anthropic":
        return str(tool_call.get("name", ""))
    if provider == "openai":
        # Chat Completions: function.name; Responses API: name (top-level)
        return str(tool_call.get("name", "") or tool_call.get("function", {}).get("name", ""))
    if provider in ("gemini", "google"):
        return str(tool_call.get("functionCall", {}).get("name", ""))
    # generic
    return str(tool_call.get("name", "") or tool_call.get("function", {}).get("name", ""))


def get_tool_id(tool_call: dict[str, Any], provider: str) -> str:
    """Return the tool-call ID used for pairing results."""
    if provider in ("gemini", "google"):
        return str(tool_call.get("functionCall", {}).get("name", ""))
    # Anthropic, OpenAI, Responses API all use "id"; Responses API also has "call_id"
    return str(tool_call.get("id", "") or tool_call.get("call_id", ""))


def get_tool_input(tool_call: dict[str, Any], provider: str) -> dict[str, Any]:
    """Return the parsed arguments/input dict from a tool call."""
    if provider == "anthropic":
        result = tool_call.get("input", {})
        return dict(result) if isinstance(result, dict) else {}

    if provider == "openai":
        # Chat Completions: function.arguments (JSON string)
        # Responses API: arguments (top-level string)
        args_str = (
            tool_call.get("arguments") or tool_call.get("function", {}).get("arguments") or "{}"
        )
        try:
            parsed = json.loads(args_str)
            return dict(parsed) if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    if provider in ("gemini", "google"):
        result = tool_call.get("functionCall", {}).get("args", {})
        return dict(result) if isinstance(result, dict) else {}

    # generic — try Anthropic then OpenAI
    if "input" in tool_call:
        result = tool_call["input"]
        return dict(result) if isinstance(result, dict) else {}
    args_str = tool_call.get("function", {}).get("arguments", "{}")
    try:
        parsed = json.loads(args_str)
        return dict(parsed) if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def format_tool_result(
    tool_id: str,
    content: str,
    provider: str,
) -> dict[str, Any]:
    """Format a single tool result dict for the given provider."""
    if provider == "anthropic":
        return {
            "type": "tool_result",
            "tool_use_id": tool_id,
            "content": content,
        }

    if provider in ("gemini", "google"):
        return {
            "functionResponse": {
                "name": tool_id,
                "response": {"result": content},
            }
        }

    # OpenAI and generic
    return {
        "role": "tool",
        "tool_call_id": tool_id,
        "content": content,
    }
