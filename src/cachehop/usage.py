"""Usage reports in each wire format, normalised to one shape.

Formats disagree on whether the prompt total includes cached tokens:

- anthropic: total = input_tokens + cache_read_input_tokens + cache_creation_input_tokens (input EXCLUDES cached);
  writes split by lifetime in cache_creation.ephemeral_5m/1h_input_tokens.
- converse: total = inputTokens + cacheReadInputTokens + cacheWriteInputTokens (input EXCLUDES cached).
- chat: total = prompt_tokens (INCLUDES cached); read = prompt_tokens_details.cached_tokens, else
  cache_read_input_tokens; write = prompt_tokens_details.cache_write_tokens, else cache_creation_input_tokens.
- responses: total = input_tokens (INCLUDES cached); read and write in input_tokens_details.
- gemini: total = promptTokenCount (INCLUDES cached); read = cachedContentTokenCount, omitted when zero; no writes.

A gateway that translates a response must translate these semantics too. `cachehop.integrity` checks that it did.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

__all__ = ["Usage", "parse_usage", "sse_usage", "usage_from_response"]


@dataclass(frozen=True, slots=True)
class Usage:
    """Prompt-side token counts. `None` means the report did not include the field."""

    fmt: str
    total: int | None  # every prompt token, cached or not
    read: int | None  # served from the cache
    write: int | None  # written to the cache
    write_5m: int | None = None
    write_1h: int | None = None

    @property
    def uncached(self) -> int | None:
        if self.total is None:
            return None
        return max(0, self.total - (self.read or 0) - (self.write or 0))


def parse_usage(fmt: str, usage: Any) -> Usage | None:
    """Normalise a usage object reported in wire format `fmt`."""
    if not isinstance(usage, dict):
        return None
    if fmt == "anthropic":
        return _anthropic(usage)
    if fmt == "converse":
        return _converse(usage)
    if fmt == "chat":
        return _chat(usage)
    if fmt == "responses":
        return _responses(usage)
    if fmt == "gemini":
        return _gemini(usage.get("usageMetadata", usage))
    return None


def usage_from_response(fmt: str, response: Any) -> Usage | None:
    """The usage of a non-streamed response body in its own format (or a Responses `response.completed` event)."""
    if not isinstance(response, dict):
        return None
    if fmt == "gemini":
        return parse_usage(fmt, response.get("usageMetadata"))
    if fmt == "responses" and isinstance(response.get("response"), dict):
        response = response["response"]
    return parse_usage(fmt, response.get("usage"))


def sse_usage(fmt: str, text: str) -> Usage | None:
    """The usage of a streamed response, from its server-sent events."""
    merged: dict[str, Any] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if fmt == "anthropic":
            if event.get("type") == "message_start":
                merged.update(_dict((_dict(event.get("message"))).get("usage")))
            elif event.get("type") == "message_delta":
                merged.update({k: v for k, v in _dict(event.get("usage")).items() if v is not None})
        elif fmt in ("chat", "converse") and isinstance(event.get("usage"), dict):
            merged = event["usage"]
        elif fmt == "responses" and event.get("type") in ("response.completed", "response.incomplete"):
            merged = _dict(_dict(event.get("response")).get("usage"))
        elif fmt == "gemini" and isinstance(event.get("usageMetadata"), dict):
            merged = event["usageMetadata"]
    return parse_usage(fmt, merged) if merged else None


# ---------------------------------------------------------------------------------------------- per format
def _anthropic(u: dict[str, Any]) -> Usage:
    uncached, read, write = (
        _int(u.get("input_tokens")),
        _field(u, "cache_read_input_tokens"),
        _field(u, "cache_creation_input_tokens"),
    )
    split = _dict(u.get("cache_creation"))
    total = None if uncached is None else uncached + (read or 0) + (write or 0)
    return Usage(
        "anthropic",
        total,
        read,
        write,
        _int(split.get("ephemeral_5m_input_tokens")),
        _int(split.get("ephemeral_1h_input_tokens")),
    )


def _converse(u: dict[str, Any]) -> Usage:
    uncached, read, write = (
        _int(u.get("inputTokens")),
        _field(u, "cacheReadInputTokens"),
        _field(u, "cacheWriteInputTokens"),
    )
    total = None if uncached is None else uncached + (read or 0) + (write or 0)
    return Usage("converse", total, read, write)


def _chat(u: dict[str, Any]) -> Usage:
    details = _dict(u.get("prompt_tokens_details"))
    read = _field(details, "cached_tokens")
    if read is None:  # some gateways (LiteLLM) also put Anthropic-style fields on an OpenAI usage
        read = _field(u, "cache_read_input_tokens")
    write = _field(details, "cache_write_tokens")
    if write is None:
        write = _field(u, "cache_creation_input_tokens")
    return Usage("chat", _int(u.get("prompt_tokens")), read, write)


def _responses(u: dict[str, Any]) -> Usage:
    details = _dict(u.get("input_tokens_details"))
    return Usage(
        "responses",
        _int(u.get("input_tokens")),
        _field(details, "cached_tokens"),
        _field(details, "cache_write_tokens"),
    )


def _gemini(u: Any) -> Usage | None:
    if not isinstance(u, dict):
        return None
    total = _int(u.get("promptTokenCount"))
    read = _int(u.get("cachedContentTokenCount"))
    if read is None and total is not None:
        read = 0  # Gemini omits cachedContentTokenCount when nothing was read
    return Usage("gemini", total, read, None)


def _int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _field(container: dict[str, Any], key: str) -> int | None:
    """A reported field: None when absent, 0 when present but null."""
    if key not in container:
        return None
    return _int(container[key]) or 0


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
