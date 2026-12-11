"""Attribute recorded turns and summarise them: by cause, by gateway and by route, as text or JSON."""

from __future__ import annotations

import collections
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from cachehop import __version__
from cachehop.attribute import Turn, Verdict
from cachehop.causes import CAUSES, FLAG_DESCRIPTIONS
from cachehop.pricing import PriceTable, miss_cost
from cachehop.tracker import Tracker

__all__ = ["Row", "attribute_turns", "render_text", "summarize"]

_BLAMED = ("client", "gateway", "provider", "unknown")


@dataclass(slots=True)
class Row:
    """One attributed turn."""

    turn: Turn
    verdict: Verdict
    cost: float | None  # USD of missed reads, when the model's price is known
    priced_by: str = ""  # "gateway" (its own price for the call) or "table" (the fallback price table)

    @property
    def route(self) -> str:
        client = self.turn.client.prompt.fmt
        provider = self.turn.provider.prompt.fmt if self.turn.provider else "?"
        return f"{client} -> {provider}"

    @property
    def model(self) -> str:
        return self.turn.provider.prompt.model if self.turn.provider else self.turn.client.prompt.model

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.turn.id,
            "t": self.turn.t,
            "session": self.turn.session,
            "lane": self.turn.lane,
            "gateway": self.turn.gateway,
            "route": self.route,
            "model": self.model,
            **self.verdict.to_dict(),
            "cost_usd": self.cost,
            "priced_by": self.priced_by or None,
        }


def attribute_turns(groups: Iterable[Iterable[Turn]], prices: PriceTable | None = None) -> list[Row]:
    """Attribute each group of turns in time order with its own tracker. A ledger is one group; so is a capture file."""
    rows = []
    for group in groups:
        tracker = Tracker()
        for turn in sorted(group, key=lambda t: t.t if t.t is not None else 0.0):
            verdict = tracker.add(turn)
            price, priced_by = turn.price, "gateway"
            if price is None and prices is not None:
                price = prices.find(_turn_model(turn), kind=turn.provider_kind, prompt_tokens=verdict.total, at=turn.t)
                priced_by = "table"
            cost = miss_cost(price, verdict.lost_tokens)
            rows.append(Row(turn, verdict, cost, priced_by if cost is not None else ""))
    return rows


def _turn_model(turn: Turn) -> str:
    return turn.provider.prompt.model if turn.provider else turn.client.prompt.model


def summarize(rows: list[Row], *, prices: PriceTable | None = None, include_turns: bool = False) -> dict[str, Any]:
    """A JSON-ready summary of attributed turns."""
    ok = [r for r in rows if r.verdict.where != "error"]
    prompt_tokens = sum(r.verdict.total or 0 for r in ok)
    read_tokens = sum(r.verdict.read or 0 for r in ok)
    lost = [r for r in ok if r.verdict.where in _BLAMED]
    summary: dict[str, Any] = {
        "cachehop": __version__,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "turns": len(ok),
        "errors": len(rows) - len(ok),
        "sessions": len({r.turn.session for r in ok}),
        "prompt_tokens": prompt_tokens,
        "read_tokens": read_tokens,
        "read_share": round(read_tokens / prompt_tokens, 4) if prompt_tokens else None,
        "lost_tokens": sum(r.verdict.lost_tokens or 0 for r in lost),
        "lost_usd": _money(r.cost for r in lost),
        "unpriced_lost_tokens": sum(r.verdict.lost_tokens or 0 for r in lost if r.cost is None),
        "priced_by": dict(collections.Counter(r.priced_by for r in lost if r.priced_by)),
        "prices_checked": prices.checked if prices else None,
        "by_cause": _group(ok, lambda r: (r.verdict.where, r.verdict.cause)),
        "by_gateway": _group(ok, lambda r: (r.turn.gateway or "?",)),
        "by_route": _group(ok, lambda r: (r.route,)),
        "flags": dict(collections.Counter(f["flag"] for r in rows for f in r.verdict.flags).most_common()),
    }
    if include_turns:
        summary["rows"] = [r.to_dict() for r in rows]
    return summary


def _priced_by(summary: dict[str, Any]) -> str:
    table = f"list prices checked {summary['prices_checked']}"
    by = summary["priced_by"]
    if "gateway" not in by:
        return f"at {table}"
    if "table" not in by:
        return "at the gateway's prices"
    return f"at the gateway's prices, or {table} where it gave none"


def render_text(summary: dict[str, Any]) -> str:
    """The summary as a terminal report."""
    if not summary["turns"] and not summary["errors"]:
        return "no turns recorded"
    out = []
    share = f" ({summary['read_share']:.0%})" if summary["read_share"] is not None else ""
    out.append(
        f"{summary['turns']} turns in {summary['sessions']} session(s); prompt tokens {summary['prompt_tokens']:,}, "
        f"read from cache {summary['read_tokens']:,}{share}"
    )
    if summary["errors"]:
        out.append(f"{summary['errors']} provider error(s) excluded")
    lost = f"tokens that could have been read and were not: {summary['lost_tokens']:,}"
    if summary["lost_usd"] is not None:
        lost += f" (at least ${summary['lost_usd']:.4f} {_priced_by(summary)})"
    out.append(lost)

    out.append("")
    out.append(f"{'where':9} {'cause':28} {'turns':>6} {'not read':>10} {'cost':>9}")
    for g in summary["by_cause"]:
        where, cause = g["key"]
        mark = "*" if CAUSES.get(cause) and CAUSES[cause].inferred else ""
        out.append(f"{where:9} {cause + mark:28} {g['turns']:6d} {g['lost_tokens']:10,} {_usd(g['lost_usd']):>9}")
    if any(CAUSES.get(g["key"][1]) and CAUSES[g["key"][1]].inferred for g in summary["by_cause"]):
        out.append("* inferred: the provider's routing and eviction cannot be observed")

    for title, key in (("gateway", "by_gateway"), ("route", "by_route")):
        groups = summary[key]
        if len(groups) > 1 or (groups and groups[0]["key"][0] not in ("?", "")):
            out.append("")
            out.append(f"{'by ' + title:32} {'turns':>6} {'blamed':>7} {'not read':>10} {'cost':>9}")
            for g in groups:
                out.append(
                    f"{g['key'][0][:32]:32} {g['turns']:6d} {g['gateway_blamed']:7d} {g['lost_tokens']:10,} "
                    f"{_usd(g['lost_usd']):>9}"
                )

    if summary["flags"]:
        out.append("")
        out.append("usage the client was told:")
        for flag, n in summary["flags"].items():
            out.append(f"  {flag} x{n}: {FLAG_DESCRIPTIONS.get(flag, '')}")

    advice = [g for g in summary["by_cause"] if g["key"][0] in _BLAMED and CAUSES.get(g["key"][1])]
    if advice:
        out.append("")
        out.append("what to do:")
        for g in advice[:6]:
            out.append(f"  - {g['key'][1]}: {CAUSES[g['key'][1]].advice}")

    if "rows" in summary:
        out.append("")
        out.append(f"{'turn':24} {'where':8} {'cause':28} {'read':>7} {'expected':>8}  client / provider prefix")
        for r in summary["rows"]:
            out.append(
                f"{str(r['id'])[-24:]:24} {r['where']:8} {r['cause']:28} {r['read']!s:>7} {r['expected']!s:>8}  "
                f"{r['client_div']} / {r['provider_div']}"
            )
    return "\n".join(out)


def _group(rows: list[Row], key: Any) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[Row]] = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    for k, members in groups.items():
        blamed = [r for r in members if r.verdict.where in _BLAMED]
        out.append(
            {
                "key": list(k),
                "turns": len(members),
                "gateway_blamed": sum(1 for r in members if r.verdict.where == "gateway"),
                "lost_tokens": sum(r.verdict.lost_tokens or 0 for r in blamed),
                "lost_usd": _money(r.cost for r in blamed),
            }
        )
    return sorted(out, key=lambda g: (-g["lost_tokens"], -g["turns"], g["key"]))


def _money(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known), 6) if known else None


def _usd(value: float | None) -> str:
    return "-" if value is None else f"${value:.4f}"
