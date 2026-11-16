"""OpenAI Chat Completions: tools, then the opening system/developer messages, then the conversation.

Self-hosted engines (vLLM, SGLang, Ollama) render the system prompt before the tools, because their chat templates
put it first; pass `engine=True` for those.
"""

from __future__ import annotations

from typing import Any

from cachehop.formats._common import (
    as_dict,
    as_list,
    hashed,
    marker_of,
    message_blocks,
    openai_cache_fields,
    own_marker,
    params_of,
    tool_block,
)
from cachehop.prompt import MARKER_KEYS, Block, Prompt, make_block

__all__ = ["parse"]

_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name", "function_call")
_EXTRA_KEYS = ("tool_calls", "tool_call_id", "name", "function_call")
_SYSTEM_ROLES = ("system", "developer")


def parse(body: dict[str, Any], *, engine: bool = False) -> Prompt:
    tools = [
        tool_block("tools", as_dict(tool.get("function")).get("name") or tool.get("name") or tool.get("type"), tool, i)
        for i, tool in enumerate(as_list(body.get("tools")))
        if isinstance(tool, dict)
    ]
    system: list[Block] = []
    messages: list[Block] = []
    mid_system: list[int] = []
    opening = True
    for i, message in enumerate(as_list(body.get("messages"))):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "?")
        marked, ttl = marker_of(message)
        if opening and role in _SYSTEM_ROLES:
            system.append(make_block("system", role, _system_message(message), src=i, marked=marked, ttl=ttl))
            continue
        opening = False
        if role in _SYSTEM_ROLES:
            mid_system.append(i)
        extra = {k: message[k] for k in _EXTRA_KEYS if k in message}
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else as_list(content)
        if extra and parts:  # tool calls and tool-call ids belong to the message and render after its text
            blocks = message_blocks(role, parts, i)
            blocks.append(make_block("msg", role, {"role": role, "start": False, **extra}, src=i))
        elif extra:
            blocks = [make_block("msg", role, {"role": role, "start": True, **extra}, src=i, marked=marked, ttl=ttl)]
        else:
            blocks = message_blocks(role, parts, i)
        whole, whole_ttl = own_marker(message)
        if whole:  # a marker on the message as a whole closes its last block
            blocks[-1] = blocks[-1].with_marker(whole_ttl)
        messages.extend(blocks)

    retention, mode = openai_cache_fields(body)
    return Prompt(
        fmt="chat",
        model=str(body.get("model") or ""),
        blocks=(system + tools + messages) if engine else (tools + system + messages),
        cache_key=hashed(body.get("prompt_cache_key")),
        retention=retention,
        cache_mode=mode,
        params=params_of(body),
        mid_system=mid_system,
    )


def _system_message(message: dict[str, Any]) -> dict[str, Any]:
    kept = {k: message[k] for k in _MESSAGE_KEYS if k in message}
    content = kept.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        part = {k: v for k, v in content[0].items() if k not in MARKER_KEYS}
        if part.get("type") == "text" and set(part) <= {"type", "text"}:
            kept["content"] = part.get("text")  # one text part renders like the plain string
    return kept
