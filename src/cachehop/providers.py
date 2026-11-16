"""Provider caching rules that attribution depends on.

Each fact was read from the provider's documentation or measured on the date in FACTS_CHECKED. Providers change
these; re-check them before relying on a verdict that turns on one.
"""

from __future__ import annotations

from typing import Literal

from cachehop.prompt import Prompt

__all__ = [
    "ANTHROPIC_LOOKBACK_BLOCKS",
    "ANTHROPIC_MAX_BREAKPOINTS",
    "CACHE_INVALIDATING_PARAMS",
    "FACTS_CHECKED",
    "KIND_OF_FORMAT",
    "ProviderKind",
    "caches_only_on_request",
    "min_tokens",
    "requested_1h",
    "ttl_seconds",
]

FACTS_CHECKED = "2026-11-13"

ProviderKind = Literal["anthropic", "bedrock", "openai", "gemini", "engine"]

KIND_OF_FORMAT: dict[str, ProviderKind] = {
    "anthropic": "anthropic",
    "converse": "bedrock",
    "gemini": "gemini",
    "chat": "openai",
    "responses": "openai",
}

# Anthropic: a breakpoint finds an earlier cache entry only within about 20 blocks before it; at most 4 breakpoints.
ANTHROPIC_LOOKBACK_BLOCKS = 20
ANTHROPIC_MAX_BREAKPOINTS = 4

# Parameters whose change the provider documents as invalidating cached messages even when the blocks are identical.
CACHE_INVALIDATING_PARAMS: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"tool_choice", "thinking"}),
    "bedrock": frozenset({"tool_choice", "thinking", "toolChoice"}),
}

# Minimum cacheable prefix in tokens, matched in order against the model name with "." read as "-".
# Anthropic's figures are from its prompt-caching documentation, read 13 Nov 2026.
_ANTHROPIC_MINIMUMS = (
    ("opus-4-5", 4096),
    ("opus-4-6", 4096),
    ("haiku-4-5", 4096),
    ("opus-4-7", 2048),
    ("mythos-preview", 2048),
    ("sonnet-5-5", 512),
    ("sonnet-5", 1024),
    ("sonnet-4", 1024),
    ("opus-4", 1024),
)
_ANTHROPIC_DEFAULT_MINIMUM = 512  # the Claude 5.x family (Fable, Mythos, Opus 5/5.5, Sonnet 5.5, Haiku 5.5)
_GEMINI_MINIMUMS = (("2-5-flash", 1024), ("2-5", 2048))
_GEMINI_DEFAULT_MINIMUM = 4096  # Gemini 3.x: implicit caching seen at ~5,000 prompt tokens, not at ~2,200
_OPENAI_MINIMUM = 1024

_OPENAI_RETENTION_SECONDS = {"30m": 1800.0, "12h": 43200.0, "24h": 86400.0}


def caches_only_on_request(kind: str, prompt: Prompt) -> bool:
    """Providers that cache nothing without a marker: Anthropic, Bedrock, and OpenAI in explicit mode."""
    return kind in ("anthropic", "bedrock") or (kind == "openai" and prompt.cache_mode == "explicit")


def min_tokens(kind: str, model: str) -> int:
    """The smallest prefix, in tokens, that this provider caches for `model`."""
    name = model.lower().replace(".", "-")
    if kind in ("anthropic", "bedrock"):
        return next((n for marker, n in _ANTHROPIC_MINIMUMS if marker in name), _ANTHROPIC_DEFAULT_MINIMUM)
    if kind == "gemini":
        return next((n for marker, n in _GEMINI_MINIMUMS if marker in name), _GEMINI_DEFAULT_MINIMUM)
    if kind == "openai":
        return _OPENAI_MINIMUM
    return 0  # self-hosted engines cache any full block


def requested_1h(prompt: Prompt) -> bool:
    return prompt.auto_ttl == "1h" or any(b.ttl == "1h" for b in prompt.blocks if b.marked)


def ttl_seconds(kind: str, prompt: Prompt) -> float | None:
    """How long a cache entry written by this request lives, or None when the provider does not fix it."""
    if kind in ("anthropic", "bedrock"):
        return 3600.0 if requested_1h(prompt) else 300.0
    if kind == "openai":
        # GPT-5.6+ Responses: prompt_cache_options.ttl "30m" (default) or "12h"; older: prompt_cache_retention "24h".
        # Otherwise in-memory retention lasts minutes to an hour, which is not a fixed number.
        return _OPENAI_RETENTION_SECONDS.get(prompt.retention or "")
    return None
