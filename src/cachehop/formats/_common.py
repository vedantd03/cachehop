"""Helpers shared by the wire-format parsers."""

from __future__ import annotations

import json
from typing import Any

from cachehop.prompt import Block, Section, digest, make_block

# Request parameters that can change how a provider renders or caches a prompt with identical blocks.
PARAM_KEYS = (
    "tool_choice",
    "thinking",
    "reasoning",
    "reasoning_effort",
    "response_format",
    "output_config",
    "text",
    "toolChoice",
    "generationConfig",
    "inferenceConfig",
    "parallel_tool_calls",
    "context_management",
)


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def marker_of(obj: Any) -> tuple[bool, str | None]:
    """A cache marker on this object, or failing that on its last marked content part -> (marked, ttl)."""
    if not isinstance(obj, dict):
        return False, None
    found = obj.get("cache_control") or obj.get("prompt_cache_breakpoint")
    if found is None:
        for part in as_list(obj.get("content")):
            if isinstance(part, dict) and (part.get("cache_control") or part.get("prompt_cache_breakpoint")):
                found = part.get("cache_control") or part.get("prompt_cache_breakpoint")
    if isinstance(found, dict):
        ttl = found.get("ttl")
        return True, ttl if isinstance(ttl, str) else None
    return False, None


def own_marker(obj: Any) -> tuple[bool, str | None]:
    """A cache marker set on the object itself, not on one of its content parts -> (marked, ttl)."""
    return part_marker(obj)


def part_marker(part: Any) -> tuple[bool, str | None]:
    """A cache marker on one content part -> (marked, ttl)."""
    if isinstance(part, dict):
        found = part.get("cache_control") or part.get("prompt_cache_breakpoint")
        if isinstance(found, dict):
            ttl = found.get("ttl")
            return True, ttl if isinstance(ttl, str) else None
    return False, None


def message_blocks(role: str, parts: list[Any], src: int, extra: dict[str, Any] | None = None) -> list[Block]:
    """One block per content part.

    Providers render a message's parts in order, so a message that gains parts at its end keeps its earlier parts as
    a prefix (what a gateway does when it merges a tool result and a new user turn into one message). The `start`
    flag marks the first part of a message, because a new message renders a new role header."""
    head = extra or {}
    if not parts:
        return [make_block("msg", role, {"role": role, "start": True, **head, "part": None}, src=src)]
    blocks = []
    for j, part in enumerate(parts):
        marked, ttl = part_marker(part)
        obj = {"role": role, "start": j == 0, **(head if j == 0 else {}), "part": part}
        blocks.append(make_block("msg", role, obj, src=src, marked=marked, ttl=ttl))
    return blocks


def tool_block(section: Section, name: Any, obj: Any, src: int) -> Block:
    marked, ttl = marker_of(obj)
    return make_block(section, str(name or "tool"), obj, src=src, marked=marked, ttl=ttl)


def params_of(body: dict[str, Any]) -> dict[str, str]:
    out = {}
    for key in PARAM_KEYS:
        value = body.get(key)
        if value is not None:
            out[key] = digest(json.dumps(value, sort_keys=True, default=str))
    return out


def hashed(value: Any) -> str | None:
    """Request-level identifiers (cache keys, cache names, response ids) are kept as hashes only."""
    if value is None or value == "":
        return None
    return digest(str(value))


def openai_cache_fields(body: dict[str, Any]) -> tuple[str | None, str | None]:
    """(retention, mode) from prompt_cache_options, or the older prompt_cache_retention."""
    options = as_dict(body.get("prompt_cache_options"))
    ttl = options.get("ttl") or body.get("prompt_cache_retention")
    mode = options.get("mode")
    return (str(ttl) if ttl else None), (str(mode) if mode else None)
