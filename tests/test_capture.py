"""Two-sided captures and paired logs."""

from __future__ import annotations

import gzip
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


def _lines(*records) -> str:
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records)


def test_gzipped_capture(tmp_path):
    path = tmp_path / "capture.jsonl.gz"
    path.write_bytes(gzip.compress(_lines(_record([U1], {"input_tokens": 10}, 0.0)).encode()))
    assert len(load_capture(str(path))) == 1


def test_unreadable_lines_are_skipped_and_named(tmp_path):
    path = tmp_path / "capture.jsonl"
    good = _record([U1], {"input_tokens": 10}, 0.0)
    path.write_text(
        _lines(
            good,
            "{not json",
            "[1, 2]",
            {"provider": good["provider"]},
            {**good, "t": "yesterday"},
            {"client": {"body": {"foo": 1}}},
            {"client": {"body": "{oops"}},
            "",
            _record([U1, A1, U2], {"input_tokens": 30}, 5.0),
        ),
        encoding="utf-8",
    )
    problems: list[str] = []
    turns = load_capture(str(path), problems=problems)
    assert [t.id for t in turns] == [f"{path}#1", f"{path}#9"]  # ids keep their line numbers
    assert [p.split(": ", 1)[0] for p in problems] == [f"{path} line {n}" for n in range(2, 8)]
    assert "not valid JSON" in problems[0] and "got an array" in problems[1] and '"client"' in problems[2]
    assert "Unix seconds" in problems[3] and "no prompt" in problems[4] and "not JSON" in problems[5]


def test_without_a_problem_list_the_first_unreadable_line_raises(tmp_path):
    path = tmp_path / "capture.jsonl"
    path.write_text(_lines(_record([U1], {"input_tokens": 10}, 0.0), "null"), encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2: expected a JSON object, got null"):
        load_capture(str(path))


def test_a_binary_file_is_refused(tmp_path):
    path = tmp_path / "capture.jsonl"
    path.write_bytes(b"\xff\xfe\x00binary")
    with pytest.raises(ValueError, match="not a text or gzipped"):
        load_capture(str(path))


def test_paired_logs_stay_aligned_after_a_bad_line(tmp_path):
    client, provider = tmp_path / "client.jsonl", tmp_path / "provider.jsonl"
    side = {"path": "/v1/messages", "body": anthropic_body([U1])}
    client.write_text(_lines(side, "{broken", {**side, "t": 7}), encoding="utf-8")
    provider.write_text(_lines(side, side, {**side, "model": "served-by-line-3"}), encoding="utf-8")
    problems: list[str] = []
    turns = load_pairs(str(client), str(provider), problems=problems)
    assert len(turns) == 2 and len(problems) == 1
    assert turns[1].provider is not None and turns[1].provider.prompt.model == "served-by-line-3"


def test_a_record_may_carry_the_gateway_price():
    priced = {**_record([U1], {"input_tokens": 10}, 0.0), "price": {"input": 3, "cache_read": 0.3}}
    turn = turns_from_records([priced])[0]
    assert turn.price is not None and (turn.price.input, turn.price.cache_read) == (3.0, 0.3)
    assert turn.price.match == "claude-sonnet-5-5"
    with pytest.raises(ValueError, match="USD per million"):
        turns_from_records([{**priced, "price": {"input": 3}}])
