"""Usage integrity: does the usage the client was told match what the provider reported, and the request itself?

Flags and their thresholds:

    prompt_mismatch      provider total / estimate < 0.4 or > 2.5, estimate >= 200, and the body holds the whole prompt
    double_count         client total / estimate > 1.6, client read > 0, client total > 1.4 x provider total
    undercount           client total / estimate < 0.5 and client total < 0.6 x provider total
    cached_dropped       provider read > 0, client read missing or 0
    cached_changed       reads differ by more than max(16, 5%)
    write_dropped        provider write > 0, Anthropic or Converse client, client write missing
    ttl_split_dropped    provider wrote 1-hour tokens, Anthropic client shows no 1-hour split
    client_view_differs  totals differ by more than max(32, 10%), and neither double_count nor undercount applies

When part of the prompt lives server-side the body is not a fair size estimate, so ratios use the provider total.
"""

from __future__ import annotations

from typing import Any

from cachehop.usage import Usage

__all__ = ["FLAGS", "Flag", "check"]

Flag = dict[str, Any]

FLAGS = (
    "prompt_mismatch",
    "double_count",
    "undercount",
    "cached_dropped",
    "cached_changed",
    "write_dropped",
    "ttl_split_dropped",
    "client_view_differs",
)

_MIN_ESTIMATE = 200


def check(
    provider: Usage | None, client: Usage | None, est_tokens: int, *, body_holds_prompt: bool = True
) -> list[Flag]:
    """Integrity flags for one request. `est_tokens` is the provider request's size estimated from its body."""
    flags: list[Flag] = []
    if provider is not None and provider.total is not None and est_tokens >= _MIN_ESTIMATE and body_holds_prompt:
        ratio = provider.total / est_tokens
        if ratio < 0.4 or ratio > 2.5:
            flags.append(
                {"flag": "prompt_mismatch", "side": "provider", "reported": provider.total, "estimated": est_tokens}
            )
    if client is None:
        return flags

    if client.total is not None and est_tokens >= _MIN_ESTIMATE:
        flags.extend(_count_flags(provider, client, est_tokens, body_holds_prompt))
    if provider is None:
        return flags

    if (provider.read or 0) > 0 and not client.read:
        flags.append({"flag": "cached_dropped", "provider_read": provider.read, "client_read": client.read})
    elif provider.read and client.read and abs(client.read - provider.read) > max(16, 0.05 * provider.read):
        flags.append({"flag": "cached_changed", "provider_read": provider.read, "client_read": client.read})
    if (provider.write or 0) > 0 and client.fmt in ("anthropic", "converse") and not client.write:
        flags.append({"flag": "write_dropped", "provider_write": provider.write})
    if (provider.write_1h or 0) > 0 and client.fmt == "anthropic" and not client.write_1h:
        flags.append({"flag": "ttl_split_dropped", "provider_write_1h": provider.write_1h})
    miscount = any(f["flag"] in ("double_count", "undercount") for f in flags)
    differs = (
        provider.total
        and client.total is not None
        and abs(client.total - provider.total) > max(32, 0.1 * provider.total)
    )
    if differs and not miscount:
        flags.append({"flag": "client_view_differs", "client_total": client.total, "provider_total": provider.total})
    return flags


def _count_flags(provider: Usage | None, client: Usage, est_tokens: int, body_holds_prompt: bool) -> list[Flag]:
    assert client.total is not None
    if body_holds_prompt:
        ratio = client.total / est_tokens
    else:
        ratio = client.total / provider.total if provider is not None and provider.total else 1.0
    if provider is None or not provider.total:
        return []
    if ratio > 1.6 and (client.read or 0) > 0 and client.total > 1.4 * provider.total:
        return [
            {
                "flag": "double_count",
                "client_total": client.total,
                "provider_total": provider.total,
                "client_read": client.read,
            }
        ]
    if ratio < 0.5 and client.total < 0.6 * provider.total:
        return [{"flag": "undercount", "client_total": client.total, "provider_total": provider.total}]
    return []
