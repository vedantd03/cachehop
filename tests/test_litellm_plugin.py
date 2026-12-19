"""The LiteLLM plugin, driven by kwargs shaped like LiteLLM 1.109.1's, without LiteLLM installed."""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime
from typing import Any

import pytest

from cachehop import litellm_plugin
from cachehop.litellm_plugin import CachehopCallback, provider_format, provider_kind
from cachehop.tracker import Tracker
from tests.builders import A1, U1, U2, anthropic_body, chat_body

START = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)


def _kwargs(
    call_id: str,
    client_body: dict[str, Any],
    provider_body: Any,
    *,
    call_type: str = "acompletion",
    url: str = "http://gw/v1/chat/completions",
    provider: str = "anthropic",
    usage: dict | None = None,
    headers: dict | None = None,
) -> dict[str, Any]:
    return {
        "litellm_call_id": call_id,
        "call_type": call_type,
        "custom_llm_provider": provider,
        "model": "claude-sonnet-5-5",
        "litellm_params": {"proxy_server_request": {"body": client_body, "url": url, "headers": headers or {}}},
        "additional_args": {"complete_input_dict": provider_body, "api_base": "https://api.example/v1/messages"},
        "original_response": json.dumps({"usage": usage}) if usage else None,
    }


@pytest.fixture
def make_plugin(tmp_path):
    """Plugins recording into one ledger file, closed after the test."""
    made: list[CachehopCallback] = []

    def make(**kw: Any) -> CachehopCallback:
        made.append(CachehopCallback(str(tmp_path / "ledger.db"), gateway="litellm-test", **kw))
        return made[-1]

    yield make
    for plugin in made:
        plugin.close()


def _call(
    plugin: CachehopCallback,
    call_id: str,
    messages: list[dict],
    usage: dict,
    *,
    at: float = 0.0,
    empty_at_success: bool = True,
) -> None:
    """One non-streamed Chat -> Anthropic call: pre-call hook, then the success callback."""
    kwargs = _kwargs(call_id, chat_body(messages), anthropic_body(messages), usage=usage)
    plugin.log_pre_api_call("claude-sonnet-5-5", messages, kwargs)
    if empty_at_success:  # what LiteLLM 1.109.1 passes the success callback on /v1/messages routes
        kwargs["additional_args"] = {"complete_input_dict": {}}
    start = START.timestamp() + at
    asyncio.run(plugin.async_log_success_event(kwargs, None, datetime.fromtimestamp(start, UTC), None))


def _verdicts(plugin: CachehopCallback) -> list[str]:
    plugin.flush()
    tracker = Tracker()
    return [tracker.add(t).cause for t in plugin.ledger.turns()]


def test_records_both_sides_when_the_success_body_is_empty(make_plugin):
    """An empty provider body at success time must not produce a false gateway_dropped_markers."""
    plugin = make_plugin()
    _call(plugin, "c1", [U1], {"input_tokens": 10, "cache_creation_input_tokens": 900})
    _call(plugin, "c2", [U1, A1, U2], {"input_tokens": 30, "cache_read_input_tokens": 900}, at=5)
    turns = plugin.ledger.turns()
    assert [t.gateway for t in turns] == ["litellm-test"] * 2
    assert turns[0].provider is not None and turns[0].provider.prompt.markers == 1
    assert _verdicts(plugin) == ["first_turn", "hit"]


def test_snapshot_survives_litellm_clearing_the_body(make_plugin):
    plugin = make_plugin()
    body = anthropic_body([U1])
    kwargs = _kwargs("c1", chat_body([U1]), body, usage={"input_tokens": 10, "cache_creation_input_tokens": 900})
    plugin.log_pre_api_call("m", [], kwargs)
    body.clear()
    plugin.log_success_event(kwargs, None, START, None)
    provider = plugin.ledger.turns()[0].provider
    assert provider is not None and provider.prompt.fmt == "anthropic" and provider.prompt.model == "claude-sonnet-5-5"


def test_body_sent_as_a_json_string(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", chat_body([U1]), json.dumps(anthropic_body([U1])), usage={"input_tokens": 10})
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_success_event(kwargs, None, START, None)
    assert plugin.ledger.turns()[0].provider is not None


def test_unknown_provider_body_records_nothing(make_plugin):
    plugin = make_plugin()
    plugin.log_success_event(_kwargs("c1", chat_body([U1]), {}, usage={"input_tokens": 10}), None, START, None)
    assert plugin.ledger.stats()["calls"] == 0


def test_non_generation_calls_are_ignored(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("e1", {"input": "x"}, {"input": "x"}, call_type="aembedding")
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_success_event(kwargs, None, START, None)
    assert plugin.ledger.stats()["calls"] == 0


class _ProviderError(Exception):
    status_code = 529


def test_failures_and_retries_are_recorded(make_plugin):
    plugin = make_plugin()
    _call(plugin, "c1", [U1], {"input_tokens": 10, "cache_creation_input_tokens": 900})
    kwargs = _kwargs("c2", chat_body([U1, A1, U2]), anthropic_body([U1, A1, U2]))
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_pre_api_call("m", [], kwargs)  # LiteLLM retried the request
    kwargs["exception"] = _ProviderError("overloaded")
    asyncio.run(plugin.async_log_failure_event(kwargs, None, START, None))
    plugin.log_pre_api_call("m", [], _kwargs("c3", chat_body([U1, A1, U2]), anthropic_body([U1, A1, U2])))
    plugin.log_failure_event(
        {**_kwargs("c3", chat_body([U1, A1, U2]), {}), "exception": TimeoutError()}, None, START, None
    )
    turns = plugin.ledger.turns()
    assert [(t.status, t.error) for t in turns] == [(200, ""), (529, "_ProviderError"), (None, "TimeoutError")]
    attempts = plugin.ledger._db.execute("SELECT attempts FROM calls WHERE call_id = 'c2'").fetchone()[0]
    assert attempts == 2
    assert _verdicts(plugin) == ["first_turn", "provider_error", "provider_error"]


def test_client_usage_before_or_after_the_success_event(make_plugin):
    plugin = make_plugin()
    told = {"usage": {"prompt_tokens": 2000, "prompt_tokens_details": {"cached_tokens": 900}}}
    asyncio.run(plugin.async_post_call_success_hook({"litellm_call_id": "c1", "call_type": "acompletion"}, None, told))
    _call(plugin, "c1", [U1], {"input_tokens": 10, "cache_creation_input_tokens": 900})
    _call(plugin, "c2", [U1, A1, U2], {"input_tokens": 30, "cache_read_input_tokens": 900}, at=5)
    response = asyncio.run(plugin.async_post_call_success_hook({"litellm_call_id": "c2"}, None, told))
    assert response is told
    plugin.flush()
    turns = plugin.ledger.turns()
    assert [t.client.usage.total if t.client.usage else None for t in turns] == [2000, 2000]
    tracker = Tracker()
    flags = [[f["flag"] for f in tracker.add(t).flags] for t in turns]
    assert "double_count" in flags[0] or "client_view_differs" in flags[0]


async def _stream(chunks: list[Any]):
    for chunk in chunks:
        yield chunk


def _drain(plugin: CachehopCallback, chunks: list[Any], request: dict) -> list[Any]:
    async def run() -> list[Any]:
        return [c async for c in plugin.async_post_call_streaming_iterator_hook(None, _stream(chunks), request)]

    out = asyncio.run(run())
    plugin.flush()
    return out


def test_streamed_bytes_pass_through_and_usage_is_read_from_head_and_tail(make_plugin):
    """Anthropic reports input usage in message_start, at the head of a stream that can be long."""
    plugin = make_plugin()
    _call(plugin, "s1", [U1], {"input_tokens": 10, "cache_creation_input_tokens": 900})
    start = {"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_creation_input_tokens": 900}}}
    delta = {"type": "content_block_delta", "delta": {"text": "x" * 500}}
    chunks = [f"data: {json.dumps(start)}\n\n".encode()]
    chunks += [f"data: {json.dumps(delta)}\n\n".encode() for _ in range(200)]  # ~110 KB, longer than the tail
    chunks += [b'data: {"type": "message_delta", "usage": {"output_tokens": 7}}\n\n']
    request = {"litellm_call_id": "s1", "proxy_server_request": {"url": "http://gw/v1/messages"}}
    assert _drain(plugin, chunks, request) == chunks
    usage = plugin.ledger.turns()[0].client.usage
    assert usage is not None and usage.total == 910


class _Chunk:
    def __init__(self, usage: dict | None):
        self.usage = usage

    def model_dump(self) -> dict:
        return {"usage": self.usage}


def test_streamed_chunk_objects(make_plugin):
    plugin = make_plugin()
    _call(plugin, "s2", [U1], {"input_tokens": 10, "cache_creation_input_tokens": 900})
    chunks = [_Chunk(None), _Chunk({"prompt_tokens": 910, "prompt_tokens_details": {"cached_tokens": 0}})]
    assert _drain(plugin, chunks, {"litellm_call_id": "s2"}) == chunks
    assert plugin.ledger.turns()[0].client.usage.total == 910  # type: ignore[union-attr]


def test_streamed_provider_usage_comes_from_litellm(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", chat_body([U1]), anthropic_body([U1]))
    kwargs["original_response"] = "<litellm stream iterator object>"
    plugin.log_pre_api_call("m", [], kwargs)
    response = {"usage": {"prompt_tokens": 910, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 900}}
    plugin.log_success_event(kwargs, response, START, None)
    usage = plugin.ledger.turns()[0].provider.usage  # type: ignore[union-attr]
    assert usage is not None and (usage.total, usage.write) == (910, 900)


def test_sdk_use_without_the_proxy(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", {}, anthropic_body([U1]), usage={"input_tokens": 10})
    kwargs["litellm_params"] = {}
    kwargs["messages"] = [{"role": "user", "content": "Fix calc.py"}]
    kwargs["tools"] = [{"type": "function", "function": {"name": "read_file"}}]
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_success_event(kwargs, None, START, None)
    client = plugin.ledger.turns()[0].client.prompt
    assert client.fmt == "chat" and client.section("tools")


def test_pending_bodies_are_bounded_by_age_and_count(make_plugin, monkeypatch):
    monkeypatch.setattr("time.monotonic", lambda: 1000.0)  # a clock that has not ticked, as on Windows
    plugin = make_plugin(pending_ttl=0.0)
    plugin.log_pre_api_call("m", [], _kwargs("old", chat_body([U1]), anthropic_body([U1])))
    plugin.log_pre_api_call("m", [], _kwargs("new", chat_body([U1]), anthropic_body([U1])))
    assert list(plugin._pending) == ["new"]
    monkeypatch.undo()
    plugin = make_plugin(max_pending=2)
    for i in range(5):
        plugin.log_pre_api_call("m", [], _kwargs(f"c{i}", chat_body([U1]), anthropic_body([U1])))
    assert list(plugin._pending) == ["c3", "c4"]


def test_a_failing_hook_never_raises(make_plugin, caplog):
    plugin = make_plugin()
    plugin.ledger.close()
    _call(plugin, "c1", [U1], {"input_tokens": 10})
    _call(plugin, "c2", [U1], {"input_tokens": 10})
    asyncio.run(plugin.async_post_call_success_hook({"litellm_call_id": "c1"}, None, {"usage": {"prompt_tokens": 1}}))
    assert _drain(plugin, [b"data: x\n\n"], {"litellm_call_id": "c1"}) == [b"data: x\n\n"]
    warnings = [r for r in caplog.records if "could not record" in r.message and r.levelname == "WARNING"]
    assert len(warnings) == 1


def test_shared_handler_uses_the_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CACHEHOP_DB", str(tmp_path / "env.db"))
    monkeypatch.setattr(litellm_plugin, "_handler", None)
    handler = litellm_plugin.handler
    assert handler is litellm_plugin.handler
    assert handler.ledger.path == str(tmp_path / "env.db")
    assert capsys.readouterr().err.count(f"cachehop report --db {tmp_path / 'env.db'}") == 1  # printed once
    handler.close()
    with pytest.raises(AttributeError):
        _ = litellm_plugin.no_such_thing


@pytest.mark.parametrize(
    ("provider", "body", "expected"),
    [
        ("anthropic", {"messages": []}, ("anthropic", "anthropic")),
        ("bedrock", {"messages": [], "inferenceConfig": {}}, ("converse", "bedrock")),
        ("bedrock", {"anthropic_version": "bedrock-2023-05-31", "messages": []}, ("anthropic", "bedrock")),
        ("gemini", {"contents": []}, ("gemini", "gemini")),
        ("openai", {"input": []}, ("responses", "openai")),
        ("azure", {"messages": []}, ("chat", "openai")),
        ("hosted_vllm", {"messages": []}, ("chat", "engine")),
        ("custom", {"messages": [], "system": "s"}, ("anthropic", "anthropic")),
    ],
)
def test_provider_format_and_kind(provider, body, expected):
    fmt = provider_format(provider, body)
    assert (fmt, provider_kind(provider, fmt)) == expected


def test_async_callbacks_record_off_the_event_loop(make_plugin, monkeypatch):
    plugin = make_plugin()
    threads = []
    monkeypatch.setattr(plugin, "_record", lambda *args: threads.append(threading.get_ident()))

    async def run() -> int:
        await plugin.async_log_success_event({}, None, START, None)
        await plugin.async_log_failure_event({}, None, START, None)
        return threading.get_ident()

    loop_thread = asyncio.run(run())
    assert len(threads) == 2 and loop_thread not in threads


# ------------------------------------------------------------------- the writer thread, snapshots, retries and failures
def test_a_locked_ledger_does_not_hold_the_response(make_plugin, tmp_path):
    """The post-call hook runs before LiteLLM returns the response; it must not wait for the ledger."""
    import sqlite3
    import time

    plugin = make_plugin()
    blocker = sqlite3.connect(str(tmp_path / "ledger.db"), isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")  # another worker holds the write lock
    try:
        told = {"usage": {"prompt_tokens": 10}}
        start = time.perf_counter()
        response = asyncio.run(plugin.async_post_call_success_hook({"litellm_call_id": "c1"}, None, told))
        assert response is told
        assert time.perf_counter() - start < 0.5
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    plugin.flush()
    assert plugin.ledger.stats()["calls"] == 1


def test_non_generation_calls_leave_no_snapshot_and_no_row(make_plugin):
    plugin = make_plugin(max_pending=2)
    for i in range(5):
        plugin.log_pre_api_call("m", [], _kwargs(f"e{i}", {"input": "x"}, {"input": "x"}, call_type="aembedding"))
    assert list(plugin._pending) == []
    data = {"litellm_call_id": "e0", "call_type": "aembedding"}
    asyncio.run(plugin.async_post_call_success_hook(data, None, {"usage": {"prompt_tokens": 3}}))
    plugin.flush()
    assert plugin.ledger.stats()["calls"] == 0


def test_a_skipped_call_releases_its_snapshot(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", chat_body([U1]), anthropic_body([U1]), call_type="")
    plugin.log_pre_api_call("m", [], kwargs)  # call type unknown at pre-call: kept
    plugin.log_success_event(kwargs, None, START, None)  # and unrecordable at success: released
    assert list(plugin._pending) == []


def test_a_retry_after_a_logged_failure_counts_and_succeeds(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", chat_body([U1]), anthropic_body([U1]), usage={"input_tokens": 10})
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_failure_event({**kwargs, "exception": _ProviderError("overloaded")}, None, START, None)
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_success_event(kwargs, None, START, None)
    row = plugin.ledger._db.execute("SELECT status, attempts FROM calls WHERE call_id = 'c1'").fetchone()
    assert row == (200, 2)


def test_a_late_failure_does_not_replace_a_success(make_plugin):
    plugin = make_plugin()
    kwargs = _kwargs("c1", chat_body([U1]), anthropic_body([U1]), usage={"input_tokens": 10})
    plugin.log_pre_api_call("m", [], kwargs)
    plugin.log_success_event(kwargs, None, START, None)
    plugin.log_failure_event({**kwargs, "exception": _ProviderError("overloaded")}, None, START, None)
    assert plugin.ledger.turns()[0].status == 200


def test_bedrock_invoke_is_bedrock(make_plugin):
    assert provider_kind("bedrock", "anthropic") == "bedrock"


def _billed(call_id: str, usage: dict, model_info: dict | None) -> dict[str, Any]:
    """Success kwargs carrying LiteLLM's standard logging payload, with its model map entry for the deployment."""
    kwargs = _kwargs(call_id, chat_body([U1]), anthropic_body([U1]), usage=usage)
    value = None if model_info is None else {"key": "claude-sonnet-5-5", "output_cost_per_token": 1.5e-5, **model_info}
    kwargs["standard_logging_object"] = {
        "model": "claude-sonnet-5-5",
        "model_map_information": {"model_map_key": "claude-sonnet-5-5", "model_map_value": value},
    }
    return kwargs


def test_records_the_price_litellm_bills_each_call_at(make_plugin):
    plugin = make_plugin()
    billed = {
        "input_cost_per_token": 3e-6,
        "cache_read_input_token_cost": 3e-7,
        "cache_creation_input_token_cost": 3.75e-6,
        "cache_creation_input_token_cost_above_1hr": 6e-6,
        "input_cost_per_token_above_200k_tokens": 6e-6,
        "cache_read_input_token_cost_above_200k_tokens": 6e-7,
    }
    calls = {
        "small": ({"input_tokens": 1_000}, billed),
        "large": ({"input_tokens": 250_000}, billed),
        "unpriced": ({"input_tokens": 1_000}, None),
        "no-read-price": ({"input_tokens": 1_000}, {"input_cost_per_token": 3e-6}),
    }
    for call_id, (usage, model_info) in calls.items():
        kwargs = _billed(call_id, usage, model_info)
        asyncio.run(plugin.async_log_success_event(kwargs, None, START, None))
    plugin.flush()
    prices = {t.id: t.price for t in plugin.ledger.turns()}
    small, large = prices["small"], prices["large"]
    assert small is not None and large is not None
    assert (small.match, small.source) == ("claude-sonnet-5-5", "gateway")
    assert (small.input, small.cache_read) == pytest.approx((3.0, 0.3))
    assert small.cache_write == pytest.approx({"5m": 3.75, "1h": 6.0})
    assert (large.input, large.cache_read) == pytest.approx((6.0, 0.6))  # the tier above 200K prompt tokens
    assert prices["unpriced"] is None and prices["no-read-price"] is None


def test_a_ledger_that_cannot_be_opened_never_stops_litellm(tmp_path, caplog):
    """The ledger opens on first use, on the writer thread: LiteLLM starts and serves whatever happens to it."""
    plugin = CachehopCallback(str(tmp_path / "missing-dir" / "ledger.db"))
    _call(plugin, "c1", [U1], {"input_tokens": 10})
    told = {"usage": {"prompt_tokens": 10}}
    assert asyncio.run(plugin.async_post_call_success_hook({"litellm_call_id": "c1"}, None, told)) is told
    plugin.flush()
    assert any("could not record" in r.message for r in caplog.records)
    plugin.close()
