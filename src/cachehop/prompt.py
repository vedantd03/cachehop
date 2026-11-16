"""Prompts as a provider caches them: an ordered list of hashed blocks.

A provider's prompt cache only serves a request whose start is byte-identical to an earlier one. cachehop represents
each request as the blocks the provider renders, in render order, and hashes every block four ways so that a later
comparison can say what kind of change happened:

    raw      the block as sent, keys in sent order                     equal: same bytes
    canon    keys sorted at every depth, one-part text lists unwrapped equal: same content
    masked   canon with message and call ids replaced by "<id>"        equal: only ids differ
    volmask  canon with every token containing a digit replaced by "#" equal: only dates, counters or hashes differ

Cache markers are removed before hashing and recorded on the block they close. Nothing here keeps prompt text: a block
holds hashes, a role, a section and a size.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

__all__ = [
    "ID_KEYS",
    "MARKER_KEYS",
    "Block",
    "Prompt",
    "Section",
    "digest",
    "estimate_tokens",
    "make_block",
]

Section = Literal["tools", "system", "msg"]

ID_KEYS = frozenset({"id", "call_id", "tool_call_id", "tool_use_id", "toolUseId", "item_id"})
MARKER_KEYS = frozenset({"cache_control", "cachePoint", "prompt_cache_breakpoint"})

_ID_VALUE = re.compile(r"^(msg|fc|rs|call|toolu|chatcmpl|resp|ws|ctc|tooluse)_[A-Za-z0-9_-]{6,}$")
# A token containing a digit. The lookbehind starts each match at a token's first character, which keeps the scan linear
# on long words; without it the leading repetition backtracks through every suffix of every word.
_VOLATILE = re.compile(r"(?<![A-Za-z0-9_+/=-])[A-Za-z_+/=-]*\d[A-Za-z0-9_+/=-]*")
_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


@dataclass(frozen=True, slots=True)
class Block:
    """One unit of the prefix: a tool definition, a system block, or one content part of a message."""

    section: Section
    role: str  # tool name for tools; "system", "user", "assistant", "tool", "function_call", ... otherwise
    raw: str
    canon: str
    masked: str
    volmask: str
    size: int  # characters of the canonical serialisation
    marked: bool = False  # a cache marker closes this block
    ttl: str | None = None  # "1h" when that marker asked for a one-hour cache
    src: int = -1  # index in the request's own list (tools, system, messages, contents or input)

    def with_marker(self, ttl: str | None = None) -> Block:
        return replace(self, marked=True, ttl=ttl or self.ttl)


@dataclass(slots=True)
class Prompt:
    """A request in provider prefix order, plus the request-level fields that affect caching."""

    fmt: str
    model: str
    blocks: list[Block]
    auto_cache: bool = False  # Anthropic top-level cache_control (automatic caching)
    auto_ttl: str | None = None
    cache_key: str | None = None  # hash of OpenAI prompt_cache_key
    retention: str | None = None  # OpenAI prompt_cache_options.ttl or prompt_cache_retention
    cache_mode: str | None = None  # OpenAI prompt_cache_options.mode: "implicit" | "explicit"
    cached_content: str | None = None  # hash of the Gemini explicit cache name
    prev_response: str | None = None  # hash of the Responses previous_response_id
    params: dict[str, str] = field(default_factory=dict)  # parameter name -> hash of its value
    mid_system: list[int] = field(default_factory=list)  # message indices of system/developer messages sent mid-way

    @property
    def markers(self) -> int:
        """Cache markers in the request, counting automatic caching as one."""
        return sum(b.marked for b in self.blocks) + (1 if self.auto_cache else 0)

    @property
    def size(self) -> int:
        return sum(b.size for b in self.blocks)

    @property
    def est_tokens(self) -> int:
        return estimate_tokens(self.size)

    @property
    def holds_whole_prompt(self) -> bool:
        """False when part of the prompt lives server-side (a Gemini explicit cache, a Responses previous response)."""
        return not (self.cached_content or self.prev_response)

    def section(self, name: Section) -> list[Block]:
        return [b for b in self.blocks if b.section == name]


def digest(text: str) -> str:
    """SHA-256 of `text`, first 16 hex characters."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def estimate_tokens(chars: int) -> int:
    """Rough token count from serialised characters (JSON-heavy prompts run at 3.5 to 4.5 characters per token).

    Used only to sanity-check reported usage and to apportion a reported total across blocks."""
    return int(chars / 4)


def make_block(
    section: Section, role: str, obj: Any, *, src: int = -1, marked: bool = False, ttl: str | None = None
) -> Block:
    stripped = _strip_markers(obj)
    raw = _dumps(stripped, sort_keys=False)
    # Providers parse message JSON, so a one-part text list renders like the bare string. Tool definitions are
    # rendered as written, so they are never unwrapped.
    content = stripped if section == "tools" else _unwrap_text(stripped)
    canon = _dumps(content)
    masked = _dumps(_mask_ids(content))
    return Block(
        section=section,
        role=role,
        raw=digest(raw),
        canon=digest(canon),
        masked=digest(masked),
        volmask=digest(_VOLATILE.sub("#", canon)),
        size=len(canon),
        marked=marked,
        ttl=ttl,
        src=src,
    )


def _dumps(obj: Any, *, sort_keys: bool = True) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys, default=str)


def _strip_markers(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_markers(v) for k, v in obj.items() if k not in MARKER_KEYS}
    if isinstance(obj, list):
        return [_strip_markers(x) for x in obj if not (isinstance(x, dict) and set(x) == {"cachePoint"})]
    return obj


def _mask_ids(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: "<id>" if k in ID_KEYS and isinstance(v, str) else _mask_ids(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mask_ids(x) for x in obj]
    if isinstance(obj, str) and _ID_VALUE.match(obj):
        return "<id>"
    return obj


def _unwrap_text(obj: Any) -> Any:
    """Replace a `content` list holding one plain text part with that part's string, at every depth."""
    if isinstance(obj, dict):
        out = {k: _unwrap_text(v) for k, v in obj.items()}
        content = out.get("content")
        if isinstance(content, list) and len(content) == 1:
            part = content[0]
            if isinstance(part, dict) and set(part) == {"type", "text"} and part["type"] in _TEXT_PART_TYPES:
                out["content"] = part["text"]
        return out
    if isinstance(obj, list):
        return [_unwrap_text(x) for x in obj]
    return obj
