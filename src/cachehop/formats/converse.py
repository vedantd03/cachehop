"""Bedrock Converse: toolConfig.tools, then system, then messages.

A `cachePoint` entry is not content: it marks the block before it.
"""

from __future__ import annotations

from typing import Any

from cachehop.formats._common import as_dict, as_list, params_of
from cachehop.prompt import Block, Prompt, make_block

__all__ = ["parse"]


def parse(body: dict[str, Any], *, engine: bool = False) -> Prompt:
    blocks: list[Block] = []
    tool_config = as_dict(body.get("toolConfig"))
    for i, tool in enumerate(as_list(tool_config.get("tools"))):
        if _is_cache_point(tool):
            _mark_last(blocks, tool)
        elif isinstance(tool, dict):
            name = as_dict(tool.get("toolSpec")).get("name") or "tool"
            blocks.append(make_block("tools", str(name), tool, src=i))
    for i, part in enumerate(as_list(body.get("system"))):
        if _is_cache_point(part):
            _mark_last(blocks, part)
        else:
            blocks.append(make_block("system", "system", part, src=i))
    for i, message in enumerate(as_list(body.get("messages"))):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "?")
        first = True
        for part in as_list(message.get("content")):
            if _is_cache_point(part):
                _mark_last(blocks, part)
                continue
            blocks.append(make_block("msg", role, {"role": role, "start": first, "part": part}, src=i))
            first = False

    params = params_of(body)
    if "toolChoice" in tool_config:  # Converse nests the tool choice inside toolConfig
        params.update(params_of({"toolChoice": tool_config["toolChoice"]}))
    extra = as_dict(body.get("additionalModelRequestFields"))
    thinking = extra.get("thinking") or extra.get("reasoning_config")  # Claude's extended thinking on Bedrock
    if thinking is not None:
        params.update(params_of({"thinking": thinking}))
    return Prompt(
        fmt="converse", model=str(body.get("modelId") or body.get("model") or ""), blocks=blocks, params=params
    )


def _is_cache_point(entry: Any) -> bool:
    return isinstance(entry, dict) and "cachePoint" in entry


def _mark_last(blocks: list[Block], entry: dict[str, Any]) -> None:
    if blocks:
        ttl = as_dict(entry.get("cachePoint")).get("ttl")
        blocks[-1] = blocks[-1].with_marker(ttl if isinstance(ttl, str) else None)
