"""Builders for small synthetic requests and turns. All text here is invented."""

from __future__ import annotations

from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.formats import parse
from cachehop.usage import Usage, parse_usage

SYSTEM = "You are a coding agent. " * 120
EPHEMERAL = {"type": "ephemeral"}
TOOL_ANTHROPIC = {
    "name": "read_file",
    "description": "Read a file",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
}
TOOL_CHAT = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}

U1 = {"role": "user", "content": "Fix calc.py"}
A1 = {"role": "assistant", "content": "Reading."}
U2 = {"role": "user", "content": "Continue."}
LATE = {"role": "system", "content": "Plan mode is on."}


def anthropic_body(
    messages: list[dict[str, Any]],
    *,
    marks: bool = True,
    tools: tuple[dict[str, Any], ...] = (TOOL_ANTHROPIC,),
    system: str | None = SYSTEM,
    **extra: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "claude-sonnet-5-5", "max_tokens": 64, "tools": list(tools), "messages": messages}
    if system:
        body["system"] = [{"type": "text", "text": system, **({"cache_control": EPHEMERAL} if marks else {})}]
    body.update(extra)
    return body


def chat_body(messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "system", "content": SYSTEM}, *messages],
        "tools": [TOOL_CHAT],
        **extra,
    }


def marked_last(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Claude Code style: a breakpoint on the newest message as well."""
    out = [dict(m) for m in messages]
    out[-1]["content"] = [{"type": "text", "text": out[-1]["content"], "cache_control": EPHEMERAL}]
    return out


def hoisted(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """What a hoisting gateway sends an Anthropic provider: late system text appended to the system prompt."""
    late = [m["content"] for m in messages if m["role"] == "system"]
    rest = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    body = anthropic_body(marked_last(rest))
    body["system"] = body["system"] + [{"type": "text", "text": text} for text in late]
    return body


def anthropic_usage(uncached: int, read: int = 0, write: int = 0) -> Usage:
    usage = parse_usage(
        "anthropic",
        {"input_tokens": uncached, "cache_read_input_tokens": read, "cache_creation_input_tokens": write},
    )
    assert usage is not None
    return usage


def make_turn(
    i: int,
    client_body: dict[str, Any],
    client_fmt: str,
    provider_body: dict[str, Any] | None = None,
    provider_fmt: str = "anthropic",
    *,
    provider_usage: Usage | None = None,
    client_usage: Usage | None = None,
    t: float | None = None,
    kind: str = "anthropic",
    status: int | None = None,
    session: str = "default",
) -> Turn:
    provider = Side(parse(provider_body, provider_fmt), provider_usage) if provider_body is not None else None
    return Turn(
        id=str(i),
        t=float(i) if t is None else t,
        client=Side(parse(client_body, client_fmt), client_usage),
        provider=provider,
        provider_kind=kind,
        status=status,
        session=session,
    )
