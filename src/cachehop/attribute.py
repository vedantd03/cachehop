"""Which hop broke the cache: the client, the gateway, or the provider.

Input: two consecutive turns of one conversation, each seen on both sides of the gateway (what the client sent and
what the gateway sent the provider), with the provider's usage and the usage the client was told.
Output: one verdict per turn: where, cause, evidence, and the tokens the miss cost; plus usage-integrity flags.

The rules run in order and the first that applies decides:

     1. the provider answered with an error, or not at all      -> error / provider_error
     2. no previous turn                                        -> first / first_turn
     3. the provider read what it could                         -> none / hit
     4. a provider that caches only on request got no marker,   -> gateway_dropped_markers (the client sent some)
        on this request or the previous one                        or client_no_markers
     5. the provider prefix diverged before the cacheable end   -> gateway_<transformation> if the client's did not,
                                                                   else client_<change>
     6. a parameter documented to invalidate the cache changed  -> gateway_changed_params or client_params_changed
     7. no cached-token count                                   -> none / no_usage
     8. the client marked its previous request's end, the gateway did not -> gateway_moved_markers
     9. the client asked for a 1-hour cache, the gateway sent 5 minutes   -> gateway_shortened_ttl
    10. the gap exceeded the cache lifetime                     -> provider / ttl_expired
    11. the newest breakpoint was beyond the provider's lookback -> provider / lookback_exceeded
    12. the reusable part was below the provider minimum        -> provider / below_minimum
    13. the client's prompt_cache_key was not forwarded         -> gateway_dropped_cache_key
    14. the provider side was not recorded                      -> unknown / no_provider_side
    15. otherwise                                               -> provider / not_read (inferred, never observed)

A turn recorded on the client side only, or whose previous turn was, is compared on the client side only: client
causes still show, and a miss the client did not cause cannot be pinned on the gateway or the provider.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from cachehop.causes import CAUSES, Where
from cachehop.diff import Divergence, describe, first_divergence
from cachehop.integrity import Flag, check
from cachehop.pricing import Price
from cachehop.prompt import Prompt
from cachehop.providers import (
    ANTHROPIC_LOOKBACK_BLOCKS,
    ANTHROPIC_MAX_BREAKPOINTS,
    CACHE_INVALIDATING_PARAMS,
    KIND_OF_FORMAT,
    caches_only_on_request,
    min_tokens,
    requested_1h,
    ttl_seconds,
)
from cachehop.usage import Usage

__all__ = ["Side", "Turn", "Verdict", "attribute"]


@dataclass(slots=True)
class Side:
    """One side of the gateway: the prompt as sent, and the usage reported on that side."""

    prompt: Prompt
    usage: Usage | None = None


@dataclass(slots=True)
class Turn:
    """One request, seen from the client and, when known, from the provider side of the gateway."""

    id: str
    t: float | None
    client: Side
    provider: Side | None = None
    provider_kind: str = ""  # anthropic | bedrock | openai | gemini | engine
    gateway: str = ""
    session: str = "default"
    lane: str = ""
    integrity_usage: Usage | None = None  # provider usage good only for integrity checks (a fake provider's)
    status: int | None = None  # provider HTTP status: a failed request caches nothing and is not a turn to compare
    error: str = ""
    price: Price | None = None  # what the gateway bills this call at, when it says; else the price table's is used


@dataclass(slots=True)
class Verdict:
    where: Where
    cause: str
    evidence: str
    turn: str = ""
    read: int | None = None
    expected: int | None = None
    total: int | None = None
    lost_tokens: int | None = None  # tokens that could have been read and were not
    client_div: str = ""
    provider_div: str = ""
    secondary: list[str] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)

    @property
    def inferred(self) -> bool:
        cause = CAUSES.get(self.cause)
        return bool(cause and cause.inferred)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "where": self.where,
            "cause": self.cause,
            "inferred": self.inferred,
            "evidence": self.evidence,
            "read": self.read,
            "expected": self.expected,
            "total": self.total,
            "lost_tokens": self.lost_tokens,
            "client_div": self.client_div,
            "provider_div": self.provider_div,
            "secondary": list(self.secondary),
            "flags": [dict(f) for f in self.flags],
        }


def attribute(prev: Turn | None, cur: Turn) -> Verdict:
    """The verdict for `cur`, given the previous turn of its conversation (None for a first turn)."""
    provider = cur.provider or Side(cur.client.prompt, cur.client.usage)
    kind = cur.provider_kind or KIND_OF_FORMAT.get(provider.prompt.fmt, "openai")
    usage = provider.usage
    flags = check(
        usage or cur.integrity_usage,
        cur.client.usage if cur.provider is not None else None,
        provider.prompt.est_tokens,
        body_holds_prompt=provider.prompt.holds_whole_prompt,
    )
    if _failed(cur):
        return _error(cur, provider.prompt, kind, flags)
    if prev is None:
        read = usage.read if usage else None
        total = usage.total if usage else None
        return Verdict(
            "first", "first_turn", "no earlier turn in this conversation", cur.id, read, 0, total, 0, flags=flags
        )
    ctx = _Context.build(prev, cur, kind, flags)
    for rule in _RULES:
        verdict = rule(ctx)
        if verdict is not None:
            return verdict
    raise AssertionError("the last rule always decides")  # pragma: no cover


# ---------------------------------------------------------------------------------------------- context
@dataclass(slots=True)
class _Context:
    prev: Turn
    cur: Turn
    kind: str
    provider: Side
    prev_provider: Side
    cdiv: Divergence | None
    pdiv: Divergence | None
    shared: int  # leading provider blocks the two requests share
    cacheable_end: int  # leading blocks of the previous request the provider could have cached
    expected: int  # tokens this request could read
    moved_markers: bool
    usage_known: bool
    read: int
    total: int | None
    prev_total: int | None
    gap: float | None
    flags: list[Flag]
    one_sided: bool  # the provider side of this turn or the previous one was not recorded

    @classmethod
    def build(cls, prev: Turn, cur: Turn, kind: str, flags: list[Flag]) -> _Context:
        one_sided = cur.provider is None or prev.provider is None
        provider = cur.provider or Side(cur.client.prompt, cur.client.usage)
        prev_provider = prev.provider or Side(prev.client.prompt, prev.client.usage)
        if one_sided:  # compare like with like: a client prompt against a provider prompt would invent a divergence
            provider = Side(cur.client.prompt, provider.usage)
            prev_provider = Side(prev.client.prompt, prev_provider.usage)
        pp, cp = prev_provider.prompt, provider.prompt
        pdiv = first_divergence(pp, cp)
        usage, prev_usage = provider.usage, prev_provider.usage
        total = usage.total if usage else None
        prev_total = prev_usage.total if prev_usage else None
        prev_cached = None
        if prev_usage is not None and prev_usage.write is not None and kind in ("anthropic", "bedrock"):
            prev_cached = (prev_usage.read or 0) + prev_usage.write
        cacheable_end = _cacheable_end(kind, pp, len(pp.blocks))
        expected = _expected(pp, cp, cacheable_end, total, prev_total, prev_cached)
        # The client asked for its previous request to be cached to the end; the gateway did not pass that on.
        moved = (
            kind in ("anthropic", "bedrock")
            and _marked_end(prev.client.prompt)
            and not _marked_end(pp)
            and prev.provider is not None
            and prev_total is not None
        )
        if moved:
            expected = max(expected, _expected(pp, cp, len(pp.blocks), total, prev_total))
        gap = cur.t - prev.t if cur.t is not None and prev.t is not None else None
        read = usage.read if usage else None
        return cls(
            prev=prev,
            cur=cur,
            kind=kind,
            provider=provider,
            prev_provider=prev_provider,
            cdiv=first_divergence(prev.client.prompt, cur.client.prompt),
            pdiv=pdiv,
            shared=pdiv.index if pdiv else len(pp.blocks),
            cacheable_end=cacheable_end,
            expected=expected,
            moved_markers=moved,
            usage_known=read is not None,
            read=read or 0,
            total=total,
            prev_total=prev_total,
            gap=gap,
            flags=flags,
            one_sided=one_sided,
        )

    @property
    def lost(self) -> int | None:
        return max(0, self.expected - self.read) if self.usage_known else None

    def verdict(
        self, where: Where, cause: str, evidence: str, *, lost: int | None, secondary: list[str] | None = None
    ) -> Verdict:
        assert cause in CAUSES and CAUSES[cause].where == where, f"uncatalogued verdict {where}/{cause}"
        return Verdict(
            where=where,
            cause=cause,
            evidence=evidence,
            turn=self.cur.id,
            read=self.provider.usage.read if self.provider.usage else None,
            expected=self.expected,
            total=self.total,
            lost_tokens=lost,
            client_div=describe(self.cdiv),
            provider_div="not recorded" if self.one_sided else describe(self.pdiv),
            secondary=secondary or [],
            flags=self.flags,
        )


# ---------------------------------------------------------------------------------------------- rules
def _hit(c: _Context) -> Verdict | None:
    if not (c.usage_known and c.expected > 0 and _served(c.kind, c.read, c.expected)):
        return None
    secondary = []
    if c.pdiv is not None and c.cdiv is None:
        secondary.append(f"gateway changed the prefix after the cached part: {describe(c.pdiv)}")
    return c.verdict("none", "hit", f"read {c.read} of ~{c.expected} reusable tokens", lost=0, secondary=secondary)


def _missing_markers(c: _Context) -> Verdict | None:
    prompt = c.provider.prompt
    if not caches_only_on_request(c.kind, prompt) or prompt.markers > 0:
        return None
    # what could have been read, had the shared prefix been marked
    could = _expected(c.prev_provider.prompt, prompt, c.shared, c.total, c.prev_total)
    lost = could if c.usage_known or c.total is not None else None
    secondary = _gateway_note(c)
    client_markers = c.cur.client.prompt.markers
    if client_markers > 0:
        auto_only = c.cur.client.prompt.auto_cache and client_markers == 1
        cause = "gateway_dropped_auto_cache" if auto_only else "gateway_dropped_markers"
        evidence = (
            f"the client sent {client_markers} cache marker(s); the gateway sent the provider none, "
            "so nothing could be cached"
        )
        return c.verdict("gateway", cause, evidence, lost=lost, secondary=secondary)
    evidence = (
        "no cache marker on either side, so this provider caches nothing; the client can add cache_control, or the "
        "gateway can inject it (Anthropic automatic caching: one top-level cache_control)"
    )
    return c.verdict("client", "client_no_markers", evidence, lost=lost, secondary=secondary)


def _previous_unmarked(c: _Context) -> Verdict | None:
    """The previous request reached a provider that caches only on request without a marker, so it left nothing in the
    cache for this turn to read."""
    prev = c.prev_provider.prompt
    if not caches_only_on_request(c.kind, prev) or prev.markers > 0:
        return None
    could = _expected(prev, c.provider.prompt, c.shared, c.total, c.prev_total)
    lost = could if c.usage_known or c.total is not None else None
    client_markers = c.prev.client.prompt.markers
    if client_markers > 0:
        evidence = (
            f"the client marked its previous request ({client_markers} marker(s)); the gateway sent it to the provider "
            "with none, so it left nothing in the cache for this turn"
        )
        return c.verdict("gateway", "gateway_dropped_markers", evidence, lost=lost)
    evidence = "the previous request carried no cache marker on either side, so it left nothing in the cache"
    return c.verdict("client", "client_no_markers", evidence, lost=lost)


def _divergence(c: _Context) -> Verdict | None:
    if c.pdiv is None or c.pdiv.index >= c.cacheable_end:
        return None
    if c.cdiv is None:
        cause, why = _gateway_cause(c.pdiv, c.prev, c.cur)
        if not c.usage_known:
            why += " (usage unknown: structural verdict)"
        return c.verdict("gateway", cause, why, lost=c.lost)
    cause, why = _client_cause(c.cdiv)
    secondary = []
    if c.pdiv.index < c.cdiv.index and c.pdiv.section != c.cdiv.section:
        secondary.append(f"the gateway also changed an earlier part: {describe(c.pdiv)}")
    return c.verdict("client", cause, why, lost=c.lost, secondary=secondary)


def _params(c: _Context) -> Verdict | None:
    documented = CACHE_INVALIDATING_PARAMS.get(c.kind, frozenset())
    changed = _changed_params(c.prev_provider.prompt, c.provider.prompt) & documented
    if not changed:
        return None
    names = ", ".join(sorted(changed))
    evidence = f"{names} changed between requests; the provider documents that this invalidates cached messages"
    if not c.usage_known:
        evidence += " (usage unknown: structural verdict)"
    if _changed_params(c.prev.client.prompt, c.cur.client.prompt):
        return c.verdict("client", "client_params_changed", evidence, lost=c.lost)
    return c.verdict(
        "gateway", "gateway_changed_params", "the client's parameters were unchanged; " + evidence, lost=c.lost
    )


def _no_usage(c: _Context) -> Verdict | None:
    if c.usage_known:
        return None
    return c.verdict(
        "none", "no_usage", "prefix stable on both sides; no cached-token count to confirm a hit", lost=None
    )


def _moved_markers(c: _Context) -> Verdict | None:
    if not c.moved_markers:
        return None
    evidence = (
        "the client marked the end of its previous request for caching; the gateway sent that request without a "
        "marker at its end, so the provider could not cache it and this turn re-read less"
    )
    return c.verdict("gateway", "gateway_moved_markers", evidence, lost=c.lost)


def _shortened_ttl(c: _Context) -> Verdict | None:
    if c.kind not in ("anthropic", "bedrock") or c.gap is None or c.gap <= 300:
        return None
    # the entry this turn could read was written by the previous request, so its lifetime is that request's
    if not requested_1h(c.prev.client.prompt) or requested_1h(c.prev_provider.prompt):
        return None
    evidence = f"the client asked for a 1-hour cache; the gateway sent 5-minute markers, and {c.gap:.0f}s passed"
    return c.verdict("gateway", "gateway_shortened_ttl", evidence, lost=c.lost)


def _ttl_expired(c: _Context) -> Verdict | None:
    ttl = ttl_seconds(c.kind, c.prev_provider.prompt)  # the lifetime the previous request asked for
    if c.gap is None or ttl is None or c.gap <= ttl:
        return None
    return c.verdict(
        "provider", "ttl_expired", f"{c.gap:.0f}s since the previous turn; cache lifetime {ttl:.0f}s", lost=0
    )


def _lookback(c: _Context) -> Verdict | None:
    if c.kind not in ("anthropic", "bedrock"):
        return None
    reachable = _reachable_end(c.prev_provider.prompt, c.provider.prompt, c.shared)
    if reachable is None or reachable >= c.cacheable_end:
        return None
    could = _expected(c.prev_provider.prompt, c.provider.prompt, reachable, c.total, c.prev_total)
    if not _served(c.kind, c.read, could):
        return None
    evidence = (
        f"the previous cache entry ends at block {c.cacheable_end}; no breakpoint in this request is within "
        f"{ANTHROPIC_LOOKBACK_BLOCKS} blocks after it, so the provider could only reach block {reachable}"
    )
    return c.verdict("provider", "lookback_exceeded", evidence, lost=c.lost)


def _below_minimum(c: _Context) -> Verdict | None:
    minimum = min_tokens(c.kind, c.provider.prompt.model)
    if c.expected >= minimum:
        return None
    model = c.provider.prompt.model or c.kind
    evidence = f"~{c.expected} reusable tokens, under the {minimum}-token minimum for {model}"
    return c.verdict("provider", "below_minimum", evidence, lost=0)


def _dropped_cache_key(c: _Context) -> Verdict | None:
    if c.kind != "openai" or not c.cur.client.prompt.cache_key or c.provider.prompt.cache_key:
        return None
    evidence = "the client's prompt_cache_key (which keeps a conversation on one cache) was not forwarded"
    return c.verdict("gateway", "gateway_dropped_cache_key", evidence, lost=c.lost)


def _no_provider_side(c: _Context) -> Verdict | None:
    if not c.one_sided:
        return None
    evidence = "the client's prefix was stable and nothing was read; the provider side was not recorded"
    if c.gap is not None:
        evidence += f"; gap {c.gap:.0f}s"
    return c.verdict("unknown", "no_provider_side", evidence, lost=c.lost)


def _not_read(c: _Context) -> Verdict:
    evidence = (
        "both prefixes stable, caching requested, nothing read: routing or eviction at the provider "
        "(inferred, not observable)"
    )
    if c.gap is not None:
        evidence += f"; gap {c.gap:.0f}s"
    secondary = []
    other = _changed_params(c.prev_provider.prompt, c.provider.prompt)
    if other:
        secondary.append(f"parameters changed ({', '.join(sorted(other))}); their effect on this cache is undocumented")
    return c.verdict("provider", "not_read", evidence, lost=c.lost, secondary=secondary)


_RULES: tuple[Callable[[_Context], Verdict | None], ...] = (
    _hit,
    _missing_markers,
    _previous_unmarked,
    _divergence,
    _params,
    _no_usage,
    _moved_markers,
    _shortened_ttl,
    _ttl_expired,
    _lookback,
    _below_minimum,
    _dropped_cache_key,
    _no_provider_side,
    _not_read,
)


# ---------------------------------------------------------------------------------------------- helpers
def _failed(turn: Turn) -> bool:
    """An error status, or no HTTP answer at all (a timeout, a refused connection)."""
    return (turn.status is not None and turn.status >= 400) or (turn.status is None and bool(turn.error))


def _error(cur: Turn, prompt: Prompt, kind: str, flags: list[Flag]) -> Verdict:
    if cur.status is None:
        evidence = f"no response from the provider ({cur.error[:160]})"
    else:
        evidence = f"HTTP {cur.status}" + (f": {cur.error[:160]}" if cur.error else "")
    if kind in ("anthropic", "bedrock") and prompt.markers > ANTHROPIC_MAX_BREAKPOINTS:
        evidence += (
            f"; the request carried {prompt.markers} cache markers and the provider accepts "
            f"{ANTHROPIC_MAX_BREAKPOINTS} (the client sent {cur.client.prompt.markers})"
        )
    return Verdict("error", "provider_error", evidence, cur.id, flags=flags)


def _marked_end(prompt: Prompt) -> bool:
    """Did this request ask for its whole prompt to be cached (a marker on its last block, or automatic caching)?"""
    return prompt.auto_cache or bool(prompt.blocks and prompt.blocks[-1].marked)


def _cacheable_end(kind: str, prev: Prompt, shared: int) -> int:
    """How many leading blocks of the shared prefix the previous request could have left in the cache."""
    if not caches_only_on_request(kind, prev):
        return shared
    if prev.auto_cache:
        return shared
    marks = [i for i, b in enumerate(prev.blocks[:shared]) if b.marked]
    return marks[-1] + 1 if marks else 0


def _reachable_end(prev: Prompt, cur: Prompt, shared: int) -> int | None:
    """The furthest cache entry left by `prev` that a breakpoint in `cur` can reach within the lookback window, or None
    when `prev` left no entry. Entries end at prev's breakpoints; a breakpoint at m reaches entries in [m - 20, m]."""
    entries = [i + 1 for i, b in enumerate(prev.blocks[:shared]) if b.marked]
    if prev.auto_cache and len(prev.blocks) <= shared:
        entries.append(len(prev.blocks))
    if not entries:
        return None
    breakpoints = [i + 1 for i, b in enumerate(cur.blocks) if b.marked]
    if cur.auto_cache:
        breakpoints.append(len(cur.blocks))
    reachable = [e for e in entries if any(e <= m <= e + ANTHROPIC_LOOKBACK_BLOCKS for m in breakpoints)]
    return max(reachable, default=0)


def _expected(
    prev: Prompt,
    cur: Prompt,
    upto: int,
    cur_total: int | None,
    prev_total: int | None,
    prev_cached: int | None = None,
) -> int:
    """Tokens this request could read: its share of the reported total that lies in the first `upto` blocks, capped by
    what the previous turn left in the cache (its read + write where the provider reports writes, else its total)."""
    chars_all = sum(b.size for b in cur.blocks) or 1
    chars_upto = sum(b.size for b in cur.blocks[:upto])
    base = cur_total if cur_total is not None else cur.est_tokens
    expected = int(base * chars_upto / chars_all)
    if prev_cached:
        earlier = sum(b.size for b in prev.blocks[:upto] or prev.blocks)
        if chars_upto >= 0.98 * earlier:  # the whole earlier prefix is shared
            expected = prev_cached if upto >= len(prev.blocks) else max(expected, 0)
        expected = min(expected, prev_cached)
    elif prev_total is not None:
        expected = min(expected, prev_total)
    return expected


def _served(kind: str, read: int, expected: int) -> bool:
    """Did the provider read what it could? Anthropic counts exactly; OpenAI reports reads in 128-token blocks;
    Gemini's implicit cache reads a varying share (often 55-60%), so half counts as served there."""
    if expected <= 0:
        return True
    if kind == "gemini":
        return read >= 0.5 * expected
    slack = max(128 if kind == "openai" else 64, int(0.03 * expected))
    return read >= expected - slack


def _changed_params(prev: Prompt, cur: Prompt) -> set[str]:
    return {k for k in prev.params.keys() | cur.params.keys() if prev.params.get(k) != cur.params.get(k)}


def _gateway_note(c: _Context) -> list[str]:
    if c.pdiv is not None and c.cdiv is None:
        cause, why = _gateway_cause(c.pdiv, c.prev, c.cur)
        return [f"{cause}: {why}"]
    return []


def _gateway_cause(pdiv: Divergence, prev: Turn, cur: Turn) -> tuple[str, str]:
    kind, section = pdiv.kind, pdiv.section
    if section == "system" and len(cur.client.prompt.mid_system) > len(prev.client.prompt.mid_system):
        return "gateway_moved_message", (
            "the client appended a system/developer message mid-conversation; the gateway moved it into the system "
            "prompt, so everything after the system prompt changed"
        )
    if section == "tools" and kind == "reordered":
        return "gateway_reordered_tools", "the client's tools were unchanged; the gateway sent them in another order"
    if kind == "reserialized":
        return "gateway_reserialized", f"same content re-serialised by the gateway ({section})"
    if kind == "ids":
        return "gateway_regenerated_ids", f"the gateway generated new call/message ids in earlier {section} blocks"
    if kind == "volatile":
        return "gateway_changed_prefix", f"the gateway changed digits (ids, dates) inside an earlier {section} block"
    if section == "msg" and kind in ("content", "inserted", "removed"):
        return "gateway_rerendered_message", (
            "the client's earlier messages were unchanged (or only re-encoded the same content); the gateway rendered "
            f"one differently: {describe(pdiv)}"
        )
    return "gateway_changed_prefix", f"the client's prefix was unchanged; the gateway's changed: {describe(pdiv)}"


def _client_cause(cdiv: Divergence) -> tuple[str, str]:
    kind, section = cdiv.kind, cdiv.section
    if section == "tools":
        cause = "client_tools_reordered" if kind in ("reordered", "reserialized") else "client_tools_changed"
    elif section == "system":
        cause = "client_system_volatile" if kind == "volatile" else "client_system_changed"
    elif kind == "removed":
        cause = "client_history_removed"
    else:
        cause = "client_history_edited"
    return cause, describe(cdiv)
