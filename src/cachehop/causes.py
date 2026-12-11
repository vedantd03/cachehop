"""Every verdict cachehop can reach: which hop it blames, what it means, and what to do about it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["CAUSES", "FLAG_DESCRIPTIONS", "WHERE", "Cause", "Where"]

Where = Literal["none", "first", "error", "client", "gateway", "provider", "unknown"]

WHERE: dict[Where, str] = {
    "none": "the provider read what it could, or nothing can be said",
    "first": "nothing to reuse yet",
    "error": "the provider rejected the request, so it cached nothing",
    "client": "the client changed its own prefix, or never asked for caching",
    "gateway": "the client's prefix was stable; the gateway's was not, or it removed what caching needs",
    "provider": "both prefixes were stable and caching was requested, but the provider did not read",
    "unknown": "the client's prefix was stable, but without the provider side the gateway and the provider look alike",
}


@dataclass(frozen=True, slots=True)
class Cause:
    name: str
    where: Where
    meaning: str
    advice: str
    inferred: bool = False  # the provider's behaviour cannot be observed, so this verdict is a deduction


CAUSES: dict[str, Cause] = {
    c.name: c
    for c in (
        Cause("hit", "none", "the provider read the reusable prefix", ""),
        Cause(
            "no_usage",
            "none",
            "both prefixes were stable; the provider reported no cached-token count to confirm a hit",
            "check whether the provider or engine can report cached tokens; without them only structural causes show",
        ),
        Cause("first_turn", "first", "no earlier turn in this conversation", ""),
        Cause(
            "provider_error",
            "error",
            "the provider answered with an error, so nothing was cached; the next turn compares with the last success",
            "",
        ),
        # client
        Cause(
            "client_no_markers",
            "client",
            "no cache marker on either side, so a provider that caches only on request cached nothing",
            "add cache_control in the client, or have the gateway inject it (LiteLLM cache_control_injection_points; "
            "Anthropic automatic caching: one top-level cache_control)",
        ),
        Cause(
            "client_tools_changed", "client", "the client changed its tool definitions", "keep tools fixed per session"
        ),
        Cause(
            "client_tools_reordered",
            "client",
            "the client sent its tools in another order or encoding",
            "sort tools deterministically and serialise them the same way every time",
        ),
        Cause(
            "client_system_changed", "client", "the client changed its system prompt", "keep the system prompt fixed"
        ),
        Cause(
            "client_system_volatile",
            "client",
            "the client's system prompt changed only in digits: dates, ids or counters",
            "move dates, ids and counters out of the system prompt, to the end of the conversation",
        ),
        Cause(
            "client_history_edited",
            "client",
            "the client rewrote an earlier message (compaction, edits)",
            "append instead of editing; compact rarely and on purpose",
        ),
        Cause(
            "client_history_removed", "client", "the client dropped earlier messages", "append instead of truncating"
        ),
        Cause(
            "client_params_changed",
            "client",
            "the client changed a parameter the provider documents as invalidating cached messages "
            "(tool_choice, thinking)",
            "keep tool_choice and thinking settings fixed within a conversation",
        ),
        # gateway
        Cause(
            "gateway_dropped_markers",
            "gateway",
            "the client sent cache markers; the gateway sent the provider none, so nothing could be cached",
            "the gateway removes cache_control on this route; check its version and route configuration",
        ),
        Cause(
            "gateway_dropped_auto_cache",
            "gateway",
            "the client asked for Anthropic automatic caching (top-level cache_control); the gateway dropped it",
            "the gateway drops the top-level cache_control; check its version",
        ),
        Cause(
            "gateway_moved_markers",
            "gateway",
            "the client marked the end of its previous request; the gateway sent that request without a marker at "
            "its end, so the provider could not cache it",
            "each turn's newest part is never cached; check how the gateway maps cache markers on this route",
        ),
        Cause(
            "gateway_moved_message",
            "gateway",
            "the client appended a system message mid-conversation; the gateway moved it into the system prompt, so "
            "everything after the system prompt changed",
            "keep late system messages in place (as a user-turn note where the provider rejects a late system role), "
            "or upgrade the gateway",
        ),
        Cause(
            "gateway_rerendered_message",
            "gateway",
            "the client's earlier messages were unchanged; the gateway rendered one of them differently",
            "the gateway's encoding of an earlier message is not stable between requests",
        ),
        Cause(
            "gateway_reordered_tools",
            "gateway",
            "the client's tools were unchanged; the gateway sent them in another order",
            "the gateway should keep tool order stable",
        ),
        Cause(
            "gateway_reserialized",
            "gateway",
            "the gateway re-serialised unchanged content differently between requests",
            "the gateway should serialise tool definitions deterministically",
        ),
        Cause(
            "gateway_regenerated_ids",
            "gateway",
            "the gateway generated new message or call ids for earlier items",
            "the gateway should keep ids stable (the effect on OpenAI's cache is unverified)",
        ),
        Cause(
            "gateway_changed_prefix",
            "gateway",
            "the client's prefix was unchanged; the gateway changed an earlier part of the prompt",
            "inspect the gateway's transformation of earlier blocks on this route",
        ),
        Cause(
            "gateway_changed_params",
            "gateway",
            "the client's parameters were unchanged; the gateway changed one the provider documents as invalidating "
            "cached messages",
            "the gateway should map tool_choice and thinking settings the same way on every request",
        ),
        Cause(
            "gateway_shortened_ttl",
            "gateway",
            "the client asked for a 1-hour cache; the gateway sent 5-minute markers and the entry expired",
            "the gateway should forward the marker's ttl",
        ),
        Cause(
            "gateway_dropped_cache_key",
            "gateway",
            "the client's prompt_cache_key, which keeps a conversation on one cache, was not forwarded",
            "the gateway should forward prompt_cache_key",
        ),
        # provider
        Cause("ttl_expired", "provider", "the cache entry outlived its lifetime between turns", "ask for a longer TTL"),
        Cause(
            "lookback_exceeded",
            "provider",
            "the new breakpoint was more than 20 blocks past the last cache entry, beyond Anthropic's lookback",
            "add a breakpoint within 20 blocks of the previous one (client or gateway)",
        ),
        Cause(
            "below_minimum",
            "provider",
            "the reusable part was smaller than the provider's minimum cacheable prefix",
            "nothing to fix unless the prompt can share a longer stable prefix",
        ),
        Cause(
            "not_read",
            "provider",
            "both prefixes were stable and caching was requested, yet nothing was read: routing or eviction at the "
            "provider",
            "nothing in either request explains it; if it persists, check the provider's cache routing options",
            inferred=True,
        ),
        Cause(
            "no_provider_side",
            "unknown",
            "the client's prefix was stable and caching was requested, yet nothing was read; what the gateway sent the "
            "provider was not recorded",
            "record the provider side too: the LiteLLM plugin does, and a capture can hold each call's provider "
            "request",
        ),
    )
}

FLAG_DESCRIPTIONS: dict[str, str] = {
    "prompt_mismatch": "the provider's prompt total is far from the request body's size",
    "double_count": "the client was told a prompt total that counts cached tokens twice",
    "undercount": "the client was told a prompt total that leaves out cached tokens",
    "cached_dropped": "the provider read from cache; the client was told it read nothing",
    "cached_changed": "the client was told a different cache read than the provider reported",
    "write_dropped": "the provider wrote to cache; the client was not told",
    "ttl_split_dropped": "the provider wrote 1-hour cache entries; the client lost the 5-minute/1-hour split",
    "client_view_differs": "the client was told a different prompt total than the provider reported",
}
