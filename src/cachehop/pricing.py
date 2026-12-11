"""What a cache miss cost in money.

The gateway's own price comes first: the LiteLLM plugin records the price LiteLLM bills each call at (its model map,
with any custom pricing from the proxy config), and a capture record may carry a `price`. A call without one falls back
to a dated price table. The bundled table (cachehop/data/prices.json) holds first-party list prices, each read from the
provider's pricing page on the date in its `checked` field; point CACHEHOP_PRICES at a file with the same schema to use
your own. A model neither knows gets no cost rather than a guess.

A missed read is priced at the difference between the input price and the cache-read price. That is a lower bound: a
missed prefix is usually written to the cache again, at a premium this does not count.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from importlib.resources import files
from typing import Any

__all__ = ["Price", "PriceTable", "miss_cost"]

# Which provider kinds a source's prices apply to. Bedrock and self-hosted engines are not in the bundled table.
_SOURCE_KINDS = {"anthropic": ("anthropic",), "openai": ("openai",), "gemini": ("gemini",)}


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens."""

    match: str
    source: str
    input: float
    cache_read: float
    cache_write: dict[str, float] = field(default_factory=dict)  # cache lifetime ("5m", "1h", "30m", "12h") -> price
    max_prompt_tokens: int | None = None  # this tier applies up to this prompt size
    valid_from: date | None = None
    valid_until: date | None = None


class PriceTable:
    def __init__(self, data: dict[str, Any]) -> None:
        if data.get("schema") != 1:
            raise ValueError(f"unsupported price table schema {data.get('schema')!r}")
        self.checked = str(data.get("checked", ""))
        self.currency = str(data.get("currency", "USD"))
        self.sources: dict[str, str] = dict(data.get("sources", {}))
        self.prices = [_price(entry) for entry in data["models"]]

    @classmethod
    def load(cls, path: str | None = None) -> PriceTable:
        """The table at `path`, else at $CACHEHOP_PRICES, else the bundled one."""
        path = path or os.environ.get("CACHEHOP_PRICES")
        if path:
            with open(path, encoding="utf-8") as f:
                return cls(json.load(f))
        return cls(json.loads(files("cachehop").joinpath("data/prices.json").read_text(encoding="utf-8")))

    def find(
        self, model: str, *, kind: str = "", prompt_tokens: int | None = None, at: float | None = None
    ) -> Price | None:
        """The price for `model` served by a provider of `kind`, for a prompt of `prompt_tokens` at unix time `at`.

        A table name matches a model name only as a whole name, optionally behind a routing prefix and followed by a
        date or deployment suffix: `claude-sonnet-4-5` matches `us.anthropic.claude-sonnet-4-5-20250929-v1:0`, but
        `gpt-4.1` does not match `gpt-4.1-nano`. The longest matching name wins; among its tiers, the smallest that
        fits the prompt."""
        name = _normalise(model)
        day = datetime.fromtimestamp(at, UTC).date() if at is not None else None
        candidates = [
            p
            for p in self.prices
            if _matches(_normalise(p.match), name)
            and (not kind or kind in _SOURCE_KINDS.get(p.source, ()))
            and (day is None or p.valid_from is None or day >= p.valid_from)
            and (day is None or p.valid_until is None or day <= p.valid_until)
        ]
        if not candidates:
            return None
        longest = max(len(p.match) for p in candidates)
        tiers = sorted(
            (p for p in candidates if len(p.match) == longest),
            key=lambda p: p.max_prompt_tokens if p.max_prompt_tokens is not None else float("inf"),
        )
        for tier in tiers:
            if tier.max_prompt_tokens is None or prompt_tokens is None or prompt_tokens <= tier.max_prompt_tokens:
                return tier
        return tiers[-1]


def miss_cost(price: Price | None, lost_tokens: int | None) -> float | None:
    """USD lost to `lost_tokens` billed as input instead of read from the cache, or None when unknown."""
    if price is None or lost_tokens is None:
        return None
    return lost_tokens * (price.input - price.cache_read) / 1_000_000


def _normalise(model: str) -> str:
    return model.lower().replace(".", "-")


# What may follow a model name: nothing, a date (-20250929, -2025-08-07), a Bedrock version (-v1:0), a Vertex
# version (@20250929), a deployment tag (:latest), or "-latest".
_SUFFIX = r"(?:$|-\d{6,}|-\d{4}-\d{2}-\d{2}|-v\d|@|:|-latest$)"


def _matches(pattern: str, name: str) -> bool:
    return re.search(rf"(?:^|[^a-z0-9]){re.escape(pattern)}{_SUFFIX}", name) is not None


def _price(entry: dict[str, Any]) -> Price:
    return Price(
        match=str(entry["match"]),
        source=str(entry["source"]),
        input=float(entry["input"]),
        cache_read=float(entry["cache_read"]),
        cache_write={str(k): float(v) for k, v in entry.get("cache_write", {}).items()},
        max_prompt_tokens=int(entry["max_prompt_tokens"]) if entry.get("max_prompt_tokens") else None,
        valid_from=date.fromisoformat(entry["from"]) if entry.get("from") else None,
        valid_until=date.fromisoformat(entry["until"]) if entry.get("until") else None,
    )
