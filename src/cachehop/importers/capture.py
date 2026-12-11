"""Two-sided captures: what the client sent and what the gateway sent the provider, for any gateway.

The capture format is JSON Lines, one call per line (see the README):

    {"t": 1794513907.08, "gateway": "my-gateway", "provider_kind": "anthropic",
     "client":   {"path": "/v1/chat/completions", "body": {...}, "headers": {...}, "usage": {...}},
     "provider": {"path": "/v1/messages", "body": {...}, "usage": {...}, "status": 200}}

A side may name the `model` that served it when its body and path name another (a router rewrote it). A record may
carry the gateway's `price` for the call, {"input", "cache_read", "cache_write"} in USD per million tokens; without it,
the price table's is used. Each side's
usage is given in that side's own wire format, either as `usage` or inside `response` (a response body or
its server-sent events). Headers are read for the session id only and are never kept.

Two separate logs, one per side, can be paired line by line with `load_pairs`. Either kind of file may be gzipped.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Mapping
from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.formats import detect, parse
from cachehop.pricing import Price
from cachehop.tracker import session_key, session_of
from cachehop.usage import Usage, parse_usage, sse_usage, usage_from_response

__all__ = ["load_capture", "load_pairs", "turns_from_records"]

_Line = tuple[int, dict[str, Any] | None]  # a line number, and the line's object (None when it could not be read)


def load_capture(
    path: str, *, gateway: str = "", provider_kind: str = "", problems: list[str] | None = None
) -> list[Turn]:
    """Turns from a capture file, plain or gzipped.

    A line that cannot be used raises ValueError naming the file and the line. When `problems` is given, the line is
    skipped instead and the reason appended to it."""
    return _turns(_read_jsonl(path, problems), gateway, provider_kind, path, problems)


def load_pairs(
    client_path: str,
    provider_path: str,
    *,
    gateway: str = "",
    provider_kind: str = "",
    problems: list[str] | None = None,
) -> list[Turn]:
    """Turns from two logs, one per side, where line n of each is the same call.

    Each line is {"t", "path", "body", "response", "headers"}. A line that cannot be read is handled as in
    `load_capture`; the lines after it still pair by position."""
    provider_lines = _read_jsonl(provider_path, problems)
    lines: list[_Line] = []
    for k, (n, client) in enumerate(_read_jsonl(client_path, problems)):
        if client is None:
            lines.append((n, None))
            continue
        record: dict[str, Any] = {"t": client.get("t"), "client": client}
        if k < len(provider_lines) and provider_lines[k][1] is not None:
            record["provider"] = provider_lines[k][1]
        lines.append((n, record))
    return _turns(lines, gateway, provider_kind, client_path, problems)


def turns_from_records(
    records: Iterable[Mapping[str, Any]], *, gateway: str = "", provider_kind: str = "", name: str = "capture"
) -> list[Turn]:
    """Turns from capture records already in memory. A record that cannot be used raises ValueError."""
    return _turns(((k, dict(r)) for k, r in enumerate(records, 1)), gateway, provider_kind, name, None)


def _turns(
    lines: Iterable[_Line], gateway: str, provider_kind: str, name: str, problems: list[str] | None
) -> list[Turn]:
    turns = []
    for n, record in lines:
        if record is None:
            continue
        try:
            turns.append(_turn(record, n, gateway, provider_kind, name))
        except (ValueError, TypeError, AttributeError) as e:  # a malformed call never stops the others
            reason = str(e) if isinstance(e, ValueError) else f"could not read this call ({type(e).__name__}: {e})"
            _problem(problems, f"{name} line {n}: {reason}")
    return turns


def _turn(record: Mapping[str, Any], n: int, gateway: str, provider_kind: str, name: str) -> Turn:
    client = record.get("client")
    if not isinstance(client, Mapping):
        raise ValueError('no "client" object holding the request the client sent')
    client_body = _body(client, "client")
    client_fmt = client.get("fmt") or detect(client_body, client.get("path"))
    client_prompt = parse(client_body, client_fmt, path=client.get("path"))
    if not client_prompt.blocks:
        raise ValueError(
            'the client body holds no prompt (no "messages", "input" or "contents"); set "fmt" if its format was '
            "not recognised"
        )
    kind = str(record.get("provider_kind") or provider_kind)
    explicit_session = record.get("session")
    turn = Turn(
        id=str(record.get("id") or f"{name}#{n}"),
        t=_time(record.get("t"), default=n - 1),
        client=Side(client_prompt, _usage(client_fmt, client)),
        provider_kind=kind,
        gateway=str(record.get("gateway") or gateway),
        session=(
            session_key("capture", str(explicit_session))
            if explicit_session
            else session_of(client_body, client.get("headers"))
        ),
    )
    provider = record.get("provider")
    if isinstance(provider, Mapping) and isinstance(provider.get("body"), (dict, str)):
        _attach_provider(turn, provider, kind)
    if record.get("price") is not None:
        model = turn.provider.prompt.model if turn.provider else client_prompt.model
        turn.price = _price(record["price"], model)
    return turn


def _price(value: Any, model: str) -> Price:
    """The gateway's price for a call, in USD per million tokens: {"input", "cache_read", "cache_write"?}."""
    try:
        writes = value.get("cache_write") or {}
        return Price(
            model, "gateway", float(value["input"]), float(value["cache_read"]),
            {str(ttl): float(cost) for ttl, cost in writes.items()},
        )  # fmt: skip
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError('"price" needs "input" and "cache_read", in USD per million tokens') from None


def _attach_provider(turn: Turn, provider: Mapping[str, Any], kind: str) -> None:
    body = _body(provider, "provider")
    fmt = provider.get("fmt") or detect(body, provider.get("path"))
    usage = _usage(fmt, provider)
    simulated = bool(provider.get("simulated_usage"))
    prompt = parse(body, fmt, path=provider.get("path"), engine=kind == "engine")
    if provider.get("model"):  # the model that served, when the body and path name another
        prompt.model = str(provider["model"])
    turn.provider = Side(prompt, None if simulated else usage)
    turn.integrity_usage = usage if simulated else None
    status = provider.get("status")
    turn.status = int(status) if status is not None else None
    turn.error = str(provider.get("error") or "")


def _body(side: Mapping[str, Any], name: str) -> dict[str, Any]:
    body = side.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError as e:
            raise ValueError(f"the {name} body is a string but not JSON ({e})") from None
    if not isinstance(body, dict):
        raise ValueError(f"the {name} side needs a JSON object body")
    return body


def _time(value: Any, *, default: int) -> float:
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f'"t" should be Unix seconds, not {value!r}') from None


def _usage(fmt: str, side: Mapping[str, Any]) -> Usage | None:
    if isinstance(side.get("usage"), dict):
        return parse_usage(fmt, side["usage"])
    response = side.get("response")
    if isinstance(response, dict):
        return usage_from_response(fmt, response)
    if isinstance(response, str) and "data:" in response:
        return sse_usage(fmt, response)
    return None


def _read_jsonl(path: str, problems: list[str] | None) -> list[_Line]:
    """Every non-blank line of a JSON Lines file, plain or gzipped, with its line number."""
    with open(path, "rb") as f:
        gzipped = f.read(2) == b"\x1f\x8b"
    lines: list[_Line] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") if gzipped else open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    lines.append((n, _object(line, f"{path} line {n}", problems)))
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not a text or gzipped JSON Lines file") from None
    return lines


def _object(line: str, where: str, problems: list[str] | None) -> dict[str, Any] | None:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as e:
        _problem(problems, f"{where}: not valid JSON ({e.msg}, column {e.colno})")
        return None
    if not isinstance(value, dict):
        _problem(problems, f"{where}: expected a JSON object, got {_JSON_TYPES.get(type(value), 'a value')}")
        return None
    return value


_JSON_TYPES = {
    list: "an array",
    str: "a string",
    int: "a number",
    float: "a number",
    bool: "true or false",
    type(None): "null",
}


def _problem(problems: list[str] | None, message: str) -> None:
    if problems is None:
        raise ValueError(message)
    problems.append(message)
