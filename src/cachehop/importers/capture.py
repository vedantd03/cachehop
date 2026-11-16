"""Two-sided captures: what the client sent and what the gateway sent the provider, for any gateway.

The capture format is JSON Lines, one call per line (see docs/CAPTURE_FORMAT.md):

    {"t": 1794513907.08, "gateway": "my-gateway", "provider_kind": "anthropic",
     "client":   {"path": "/v1/chat/completions", "body": {...}, "headers": {...}, "usage": {...}},
     "provider": {"path": "/v1/messages", "body": {...}, "usage": {...}, "status": 200}}

A side may name the `model` that served it when its body and path name another (a router rewrote it). Each side's
usage is given in that side's own wire format, either as `usage` or inside `response` (a response body or
its server-sent events). Headers are read for the session id only and are never kept.

Two separate logs, one per side, can be paired line by line with `load_pairs`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.formats import detect, parse
from cachehop.tracker import session_key, session_of
from cachehop.usage import Usage, parse_usage, sse_usage, usage_from_response

__all__ = ["load_capture", "load_pairs", "turns_from_records"]


def load_capture(path: str, *, gateway: str = "", provider_kind: str = "") -> list[Turn]:
    """Turns from a capture file."""
    return turns_from_records(_read_jsonl(path), gateway=gateway, provider_kind=provider_kind, name=path)


def load_pairs(client_path: str, provider_path: str, *, gateway: str = "", provider_kind: str = "") -> list[Turn]:
    """Turns from two logs, one per side, where line n of each is the same call.

    Each line is {"t", "path", "body", "response", "headers"}."""
    provider_lines = _read_jsonl(provider_path)
    records = []
    for k, client in enumerate(_read_jsonl(client_path)):
        record: dict[str, Any] = {"t": client.get("t"), "client": client}
        if k < len(provider_lines):
            record["provider"] = provider_lines[k]
        records.append(record)
    return turns_from_records(records, gateway=gateway, provider_kind=provider_kind, name=client_path)


def turns_from_records(
    records: Iterable[Mapping[str, Any]], *, gateway: str = "", provider_kind: str = "", name: str = "capture"
) -> list[Turn]:
    turns = []
    for k, record in enumerate(records):
        client = record["client"]
        client_body = _body(client)
        client_fmt = client.get("fmt") or detect(client_body, client.get("path"))
        kind = str(record.get("provider_kind") or provider_kind)
        explicit_session = record.get("session")
        turn = Turn(
            id=str(record.get("id") or f"{name}#{k + 1}"),
            t=float(record["t"]) if record.get("t") is not None else float(k),
            client=Side(parse(client_body, client_fmt, path=client.get("path")), _usage(client_fmt, client)),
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
        turns.append(turn)
    return turns


def _attach_provider(turn: Turn, provider: Mapping[str, Any], kind: str) -> None:
    body = _body(provider)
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


def _body(side: Mapping[str, Any]) -> dict[str, Any]:
    body = side.get("body")
    if isinstance(body, str):
        body = json.loads(body)
    if not isinstance(body, dict):
        raise ValueError("a capture side needs a JSON object body")
    return body


def _usage(fmt: str, side: Mapping[str, Any]) -> Usage | None:
    if isinstance(side.get("usage"), dict):
        return parse_usage(fmt, side["usage"])
    response = side.get("response")
    if isinstance(response, dict):
        return usage_from_response(fmt, response)
    if isinstance(response, str) and "data:" in response:
        return sse_usage(fmt, response)
    return None


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
