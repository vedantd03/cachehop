"""Which wire format a request body is in: from its URL path when known, otherwise from its shape."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

from cachehop.formats._common import as_list

__all__ = ["FORMATS", "detect", "model_from_path"]

FORMATS = ("anthropic", "chat", "responses", "gemini", "converse")

_MODEL_IN_PATH = re.compile(r"/models?/([^/:]+)")
_ANTHROPIC_PART_TYPES = frozenset({"tool_use", "tool_result", "thinking", "redacted_thinking"})
_CONVERSE_PART_KEYS = frozenset({"toolUse", "toolResult", "cachePoint"})


def detect(body: dict[str, Any], path: str | None = None) -> str:
    p = (path or "").lower()
    if ":generatecontent" in p or ":streamgeneratecontent" in p or "/cachedcontents" in p:
        return "gemini"
    if p.endswith(("/converse", "/converse-stream")):
        return "converse"
    if p.endswith("/messages") or "/v1/messages" in p:
        return "anthropic"
    if p.endswith("/responses"):
        return "responses"
    if p.endswith("/chat/completions"):
        return "chat"
    return _detect_by_shape(body)


def _detect_by_shape(body: dict[str, Any]) -> str:
    if "contents" in body:
        return "gemini"
    if "toolConfig" in body or "inferenceConfig" in body:
        return "converse"
    if "input" in body and "messages" not in body:
        return "responses"
    if "anthropic_version" in body or (body.get("system") is not None and isinstance(body.get("messages"), list)):
        return "anthropic"
    messages = as_list(body.get("messages"))
    parts = [p for m in messages if isinstance(m, dict) for p in as_list(m.get("content")) if isinstance(p, dict)]
    if any(p.get("type") in _ANTHROPIC_PART_TYPES for p in parts):
        return "anthropic"
    if any(_CONVERSE_PART_KEYS & p.keys() for p in parts):
        return "converse"
    return "chat"


def model_from_path(path: str | None) -> str:
    """The model named in a URL path (Gemini `/models/<m>:generateContent`, Bedrock `/model/<id>/converse`)."""
    match = _MODEL_IN_PATH.search(unquote(path or ""))
    return match.group(1) if match else ""
