"""Anthropic Messages (also Bedrock InvokeModel with an Anthropic body): tools, then system, then messages."""

from __future__ import annotations

from typing import Any

from cachehop.formats._common import as_dict, as_list, marker_of, message_blocks, params_of, tool_block
from cachehop.prompt import Block, Prompt, make_block

__all__ = ["parse"]


def parse(body: dict[str, Any], *, engine: bool = False) -> Prompt:
    blocks: list[Block] = []
    for i, tool in enumerate(as_list(body.get("tools"))):
        if isinstance(tool, dict):
            blocks.append(tool_block("tools", tool.get("name") or tool.get("type"), tool, i))

    system = body.get("system")
    if isinstance(system, str) and system:
        # A string system prompt renders like one text block, so it is hashed as one.
        blocks.append(make_block("system", "system", {"type": "text", "text": system}, src=0))
    for i, part in enumerate(as_list(system)):
        marked, ttl = marker_of(part)
        blocks.append(make_block("system", "system", part, src=i, marked=marked, ttl=ttl))

    mid_system = []
    for i, message in enumerate(as_list(body.get("messages"))):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "?")
        if role == "system":  # a mid-conversation system message, accepted after a user turn on current models
            mid_system.append(i)
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else as_list(content)
        blocks.extend(message_blocks(role, parts, i))

    auto = body.get("cache_control")
    auto_ttl = as_dict(auto).get("ttl")
    return Prompt(
        fmt="anthropic",
        model=str(body.get("model") or ""),
        blocks=blocks,
        auto_cache=isinstance(auto, dict),
        auto_ttl=auto_ttl if isinstance(auto_ttl, str) else None,
        params=params_of(body),
        mid_system=mid_system,
    )
