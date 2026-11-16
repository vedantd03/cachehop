"""Two-sided captures and paired logs."""

from __future__ import annotations

import json

import pytest

from cachehop.importers import load_capture, load_pairs, turns_from_records
from cachehop.tracker import Tracker, session_key
from tests.builders import A1, U1, U2, anthropic_body, chat_body


def _sse(usage: dict) -> str:
    events = [{"type": "message_start", "message": {"usage": usage}}, {"type": "message_stop"}]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


def _record(messages, usage, t, **provider_extra):
    return {
        "t": t,
        "gateway": "test-gateway",
        "client": {"path": "/v1/chat/completions", "body": chat_body(messages), "headers": {"x-session-id": "s1"}},
        "provider": {"path": "/v1/messages", "body": anthropic_body(messages), "usage": usage, **provider_extra},
    }


def test_capture_file_round_trip(tmp_path):
    path = tmp_path / "capture.jsonl"
    records = [
        _record([U1], {"input_tokens": 10, "cache_creation_input_tokens": 900}, 0.0),
        _record([U1, A1, U2], {"input_tokens": 30, "cache_read_input_tokens": 900}, 5.0),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    turns = load_capture(str(path))
    assert [t.gateway for t in turns] == ["test-gateway"] * 2
    assert turns[0].session == session_key("header", "s1")
    assert turns[0].client.prompt.fmt == "chat" and turns[0].provider.prompt.fmt == "anthropic"  # type: ignore[union-attr]
    tracker = Tracker()
    assert [tracker.add(t).cause for t in turns] == ["first_turn", "hit"]


def test_simulated_usage_is_for_integrity_only():
    turns = turns_from_records([_record([U1], {"input_tokens": 1}, 0.0, simulated_usage=True)])
    assert turns[0].provider is not None and turns[0].provider.usage is None
    assert turns[0].integrity_usage is not None


def test_explicit_session_status_and_response_usage():
    record = _record([U1], None, 0.0, status=529, error="overloaded_error")
    record["session"] = "conversation-7"
    record["provider"].pop("usage")
    record["provider"]["response"] = _sse({"input_tokens": 10, "cache_read_input_tokens": 0})
    record["client"]["response"] = {"usage": {"prompt_tokens": 10}}
    turn = turns_from_records([record])[0]
    assert turn.session == session_key("capture", "conversation-7")
    assert (turn.status, turn.error) == (529, "overloaded_error")
    assert turn.provider is not None and turn.provider.usage is not None and turn.provider.usage.total == 10
    assert turn.client.usage is not None and turn.client.usage.total == 10


def test_a_side_needs_a_body():
    with pytest.raises(ValueError, match="JSON object body"):
        turns_from_records([{"client": {"body": "[1, 2]"}}])


def test_paired_logs(tmp_path):
    client = tmp_path / "client.jsonl"
    provider = tmp_path / "provider.jsonl"
    client.write_text(
        "".join(
            json.dumps({"t": i, "path": "/v1/chat/completions", "body": chat_body(m)}) + "\n"
            for i, m in enumerate([[U1], [U1, A1, U2]])
        ),
        encoding="utf-8",
    )
    provider.write_text(
        json.dumps(
            {
                "path": "/v1/messages",
                "body": json.dumps(anthropic_body([U1])),
                "response": {"usage": {"input_tokens": 10, "cache_creation_input_tokens": 900}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    turns = load_pairs(str(client), str(provider), gateway="g", provider_kind="anthropic")
    assert len(turns) == 2
    assert turns[0].provider is not None and turns[1].provider is None
    assert turns[0].provider_kind == "anthropic"
