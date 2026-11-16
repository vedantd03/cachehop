"""OpenAI Responses: tools, then `instructions`, then the input items.

A string `input` is one user message. GPT-5.6+ explicit caching marks content parts with `prompt_cache_breakpoint`.
"""

from __future__ import annotations

from typing import Any

from cachehop.formats._common import (
    as_list,
    hashed,
    marker_of,
    message_blocks,
    openai_cache_fields,
    own_marker,
    params_of,
    tool_block,
)
from cachehop.prompt import Block, Prompt, make_block

__all__ = ["parse"]

_SYSTEM_ROLES = ("system", "developer")


def parse(body: dict[str, Any], *, engine: bool = False) -> Prompt:
    blocks: list[Block] = [
        tool_block("tools", tool.get("name") or tool.get("type"), tool, i)
        for i, tool in enumerate(as_list(body.get("tools")))
        if isinstance(tool, dict)
    ]
    if body.get("instructions"):
        blocks.append(make_block("system", "instructions", body["instructions"], src=0))

    raw_input = body.get("input")
    items = [{"role": "user", "content": raw_input}] if isinstance(raw_input, str) else as_list(raw_input)
    mid_system = []
    conversation_started = False
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("type") or "?")
        marked, ttl = marker_of(item)
        if role in _SYSTEM_ROLES and not conversation_started:
            blocks.append(make_block("system", role, item, src=i, marked=marked, ttl=ttl))
            continue
        conversation_started = True
        if role in _SYSTEM_ROLES:
            mid_system.append(i)
        content = item.get("content")
        if item.get("type", "message") == "message" and content is not None:
            parts = [{"type": "input_text", "text": content}] if isinstance(content, str) else as_list(content)
            extra = {k: v for k, v in item.items() if k not in ("role", "content", "type")}
            parts_blocks = message_blocks(role, parts, i, extra)
            whole, whole_ttl = own_marker(item)
            if whole:  # a marker on the item as a whole closes its last part
                parts_blocks[-1] = parts_blocks[-1].with_marker(whole_ttl)
            blocks.extend(parts_blocks)
        else:  # function calls, their outputs, reasoning items: one block each
            blocks.append(make_block("msg", role, item, src=i, marked=marked, ttl=ttl))

    retention, mode = openai_cache_fields(body)
    return Prompt(
        fmt="responses",
        model=str(body.get("model") or ""),
        blocks=blocks,
        cache_key=hashed(body.get("prompt_cache_key")),
        retention=retention,
        cache_mode=mode,
        prev_response=hashed(body.get("previous_response_id")),
        params=params_of(body),
        mid_system=mid_system,
    )
