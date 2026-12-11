"""The cachehop command line.

cachehop report [--db LEDGER] [--capture FILE ...] [--pair CLIENT PROVIDER] [--since WHEN] [--session S] [--json]
cachehop demo                 a report on invented, simulated traffic
cachehop causes               every verdict cachehop can reach
cachehop prices [MODEL ...]   the bundled price table, or the price used for a model
cachehop prune --older-than 30d [--db LEDGER]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from cachehop import __version__
from cachehop.attribute import Turn
from cachehop.causes import CAUSES, FLAG_DESCRIPTIONS, WHERE
from cachehop.demo import SCENARIOS, demo_turns
from cachehop.importers import load_capture, load_pairs
from cachehop.ledger import Ledger
from cachehop.pricing import PriceTable
from cachehop.report import attribute_turns, render_text, summarize
from cachehop.tracker import session_matches

__all__ = ["main"]

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhd])$")
_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.run(args))
    except (OSError, ValueError) as e:
        print(f"cachehop: {e}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cachehop",
        description="Find which hop broke your prompt cache: the client, the gateway, or the provider.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    report = sub.add_parser("report", help="attribute recorded traffic and summarise it")
    report.add_argument("--db", help="a ledger written by the LiteLLM plugin (default: $CACHEHOP_DB or cachehop.db)")
    report.add_argument(
        "--capture", nargs="+", default=[], metavar="FILE", help="two-sided capture files (JSON Lines, may be gzipped)"
    )
    report.add_argument(
        "--pair", nargs=2, metavar=("CLIENT", "PROVIDER"), help="two logs, one per side (JSON Lines, may be gzipped)"
    )
    report.add_argument("--gateway", default="", help="gateway name for captures that do not say")
    report.add_argument("--kind", default="", help="provider kind for captures that do not say")
    report.add_argument("--since", help="only turns after this: an ISO date or time, or an age such as 7d or 12h")
    report.add_argument("--session", help="only this session (its id, or the key shown in reports)")
    _output_options(report)
    report.set_defaults(run=_report)

    demo = sub.add_parser("demo", help="a report on invented conversations through a simulated gateway")
    _output_options(demo)
    demo.set_defaults(run=_demo)

    causes = sub.add_parser("causes", help="every verdict cachehop can reach")
    causes.add_argument("--json", action="store_true", help="print JSON")
    causes.add_argument("--markdown", action="store_true", help="print the catalogue as Markdown tables")
    causes.set_defaults(run=_causes)

    prices = sub.add_parser("prices", help="the fallback price table, or its price for some models")
    prices.add_argument("models", nargs="*", help="model names to look up")
    prices.add_argument("--kind", default="", help="provider kind (anthropic, openai, gemini)")
    prices.add_argument("--prices", help="a price table to use instead of the bundled one")
    prices.add_argument("--json", action="store_true", help="print JSON")
    prices.set_defaults(run=_prices)

    prune = sub.add_parser("prune", help="delete old calls from a ledger")
    prune.add_argument("--db", help="the ledger (default: $CACHEHOP_DB or cachehop.db)")
    prune.add_argument("--older-than", required=True, metavar="AGE", help="an age such as 30d")
    prune.set_defaults(run=_prune)
    return parser


def _output_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--turns", action="store_true", help="list every turn")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument(
        "--prices",
        help="a price table for calls the gateway did not price, instead of the bundled one ($CACHEHOP_PRICES)",
    )


# ---------------------------------------------------------------------------------------------- commands
def _report(args: argparse.Namespace) -> int:
    since = _since(args.since)
    groups: list[list[Turn]] = []
    problems: list[str] = []
    for path in args.capture:
        groups.append(load_capture(path, gateway=args.gateway, provider_kind=args.kind, problems=problems))
    if args.pair:
        client, provider = args.pair
        groups.append(load_pairs(client, provider, gateway=args.gateway, provider_kind=args.kind, problems=problems))
    _warn_skipped(problems)
    if args.db or not groups:
        path = args.db or os.environ.get("CACHEHOP_DB", "cachehop.db")
        if not os.path.exists(path):
            raise ValueError(
                f"no ledger at {path}\n"
                "  The LiteLLM plugin prints the ledger's path when LiteLLM starts. Pass it with --db PATH or set "
                "CACHEHOP_DB.\n"
                "  For another gateway's logs, use --capture FILE."
            )
        with Ledger(path) as ledger:
            turns = ledger.turns(session=args.session)
        if not turns and not args.session:
            print(
                f"cachehop: {path} has no calls yet. Check that LiteLLM's config.yaml has\n"
                "  litellm_settings:\n"
                "    callbacks: cachehop.litellm_plugin.handler\n"
                "and that requests have gone through LiteLLM since it started.",
                file=sys.stderr,
            )
        groups.append(turns)
    # A session is a set of whole lanes, so it can be selected before pairing. A time window cannot: a turn inside it
    # needs its parent, which may be older, so every turn is attributed and the window applies to the results.
    groups = [[t for t in g if _in_session(t, args.session)] for g in groups]
    return _emit(groups, args, since=since)


def _demo(args: argparse.Namespace) -> int:
    if not args.json:
        print("Invented conversations through a simulated gateway and provider (nothing here is a measurement):")
        for name, story in SCENARIOS.items():
            print(f"  {name:16} {story}")
        print()
    return _emit([demo_turns()], args)


def _emit(groups: list[list[Turn]], args: argparse.Namespace, *, since: float | None = None) -> int:
    prices = PriceTable.load(args.prices)
    rows = attribute_turns(groups, prices)
    if since is not None:
        rows = [r for r in rows if r.turn.t is not None and r.turn.t >= since]
    summary = summarize(rows, prices=prices, include_turns=args.turns)
    print(json.dumps(summary, indent=2) if args.json else render_text(summary))
    return 0


def _causes(args: argparse.Namespace) -> int:
    if args.markdown:
        print(_causes_markdown(), end="")
        return 0
    if args.json:
        data: dict[str, Any] = {
            "where": WHERE,
            "causes": [
                {"cause": c.name, "where": c.where, "meaning": c.meaning, "advice": c.advice, "inferred": c.inferred}
                for c in CAUSES.values()
            ],
            "flags": FLAG_DESCRIPTIONS,
        }
        print(json.dumps(data, indent=2))
        return 0
    for where, meaning in WHERE.items():
        print(f"{where}: {meaning}")
        for c in (c for c in CAUSES.values() if c.where == where):
            print(f"  {c.name}{' (inferred)' if c.inferred else ''}: {c.meaning}")
    print("usage-integrity flags:")
    for flag, meaning in FLAG_DESCRIPTIONS.items():
        print(f"  {flag}: {meaning}")
    return 0


def _causes_markdown() -> str:
    lines = [
        "# Causes",
        "",
        "Every verdict cachehop can reach.",
        "",
    ]
    for where, meaning in WHERE.items():
        lines += [f"## `{where}`", "", f"{meaning[0].upper()}{meaning[1:]}.", ""]
        lines += ["| Cause | Meaning | What to do |", "| --- | --- | --- |"]
        for c in (c for c in CAUSES.values() if c.where == where):
            name = f"`{c.name}`" + (" (inferred)" if c.inferred else "")
            lines.append(f"| {name} | {c.meaning} | {c.advice or '-'} |")
        lines.append("")
    lines += [
        "## Usage-integrity flags",
        "",
        "Raised alongside any verdict.",
        "",
        "| Flag | Meaning |",
        "| --- | --- |",
    ]
    lines += [f"| `{flag}` | {meaning} |" for flag, meaning in FLAG_DESCRIPTIONS.items()]
    return "\n".join(lines) + "\n"


def _prices(args: argparse.Namespace) -> int:
    table = PriceTable.load(args.prices)
    if args.models:
        found = {m: table.find(m, kind=args.kind, at=time.time()) for m in args.models}
        if args.json:
            print(json.dumps({m: _price_dict(p) for m, p in found.items()}, indent=2))
        else:
            for model, price in found.items():
                line = "unknown: no cost will be reported" if price is None else _price_line(price)
                print(f"{model}: {line}")
        return 0 if all(found.values()) else 1
    if args.json:
        print(json.dumps({"checked": table.checked, "sources": table.sources,
                          "models": [_price_dict(p) for p in table.prices]}, indent=2))  # fmt: skip
        return 0
    print(f"{len(table.prices)} prices in {table.currency} per million tokens, checked {table.checked}")
    for source, url in table.sources.items():
        print(f"  {source}: {url}")
    for price in table.prices:
        print(f"  {price.match:24} {_price_line(price)}")
    return 0


def _prune(args: argparse.Namespace) -> int:
    age = _age(args.older_than)
    path = args.db or os.environ.get("CACHEHOP_DB", "cachehop.db")
    if not os.path.exists(path):
        raise ValueError(f"no ledger at {path}")
    with Ledger(path) as ledger:
        deleted = ledger.prune(before=time.time() - age)
    print(f"deleted {deleted} call(s) older than {args.older_than}")
    return 0


# ---------------------------------------------------------------------------------------------- helpers
_SHOWN_PROBLEMS = 5


def _warn_skipped(problems: list[str]) -> None:
    if not problems:
        return
    print(f"cachehop: skipped {len(problems)} line(s) that could not be read:", file=sys.stderr)
    for problem in problems[:_SHOWN_PROBLEMS]:
        print(f"  {problem}", file=sys.stderr)
    if len(problems) > _SHOWN_PROBLEMS:
        print(f"  ... and {len(problems) - _SHOWN_PROBLEMS} more", file=sys.stderr)


def _since(value: str | None) -> float | None:
    if not value:
        return None
    if _DURATION.match(value):
        return time.time() - _age(value)
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        raise ValueError(
            f"not a time: {value!r} (use an age such as 12h or 7d, or a date or time such as 2026-12-01 or "
            "2026-12-01T09:30)"
        ) from None


def _age(value: str) -> float:
    match = _DURATION.match(value)
    if not match:
        raise ValueError(f"not an age: {value!r} (use e.g. 90m, 12h or 30d)")
    return float(match.group(1)) * _SECONDS[match.group(2)]


def _in_session(turn: Turn, session: str | None) -> bool:
    return not session or session_matches(turn.session, session)


def _price_dict(price: Any) -> Any:
    if price is None:
        return None
    return {
        "match": price.match,
        "source": price.source,
        "input": price.input,
        "cache_read": price.cache_read,
        "cache_write": price.cache_write,
        "max_prompt_tokens": price.max_prompt_tokens,
        "from": price.valid_from.isoformat() if price.valid_from else None,
        "until": price.valid_until.isoformat() if price.valid_until else None,
    }


def _price_line(price: Any) -> str:
    writes = ", ".join(f"write {k} {v:g}" for k, v in price.cache_write.items())
    tier = f" (prompts up to {price.max_prompt_tokens:,})" if price.max_prompt_tokens else ""
    window = ""
    if price.valid_from or price.valid_until:
        window = f" [{price.valid_from or '...'} to {price.valid_until or '...'}]"
    return f"input {price.input:g}, read {price.cache_read:g}" + (f", {writes}" if writes else "") + tier + window


if __name__ == "__main__":
    sys.exit(main())
