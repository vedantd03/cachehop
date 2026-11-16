"""Sessions, lanes and choosing the previous turn."""

from __future__ import annotations

from cachehop.tracker import Tracker, session_key, session_of
from tests.builders import A1, U1, U2, anthropic_body, anthropic_usage, chat_body, make_turn


def test_session_sources_in_order_and_hashed():
    body = {"metadata": {"user_id": "user_abc_account_x_session_12345678-aaaa-bbbb"}, "user": "u1"}
    assert session_of(body, {"X-Session-Id": "s-1"}) == session_key("header", "s-1")
    assert session_of(body) == session_key("claude-code", "12345678-aaaa-bbbb")
    assert session_of({"metadata": {"user_id": "someone"}}) == session_key("user", "someone")
    assert session_of({"user": "u1"}) == session_key("user", "u1")
    assert session_of({"prompt_cache_key": "k"}) == session_key("cache-key", "k")
    assert session_of({}) == "default"
    assert "s-1" not in session_of(body, {"x-session-id": "s-1"})


def test_conversations_with_one_opening_stay_apart():
    tracker = Tracker()
    reply_a, reply_b = {"role": "assistant", "content": "A"}, {"role": "assistant", "content": "B"}
    a1 = make_turn(1, chat_body([U1]), "chat", anthropic_body([U1]), provider_usage=anthropic_usage(10, 0, 900), t=0)
    b2 = make_turn(
        2,
        chat_body([U1, reply_b, U2]),
        "chat",
        anthropic_body([U1, reply_b, U2]),
        provider_usage=anthropic_usage(30, 900),
        t=1,
    )
    a3 = make_turn(
        3,
        chat_body([U1, reply_a, U2]),
        "chat",
        anthropic_body([U1, reply_a, U2]),
        provider_usage=anthropic_usage(30, 900),
        t=2,
    )
    tracker.add(a1)
    tracker.add(b2)
    verdict = tracker.add(a3)
    assert verdict.where == "none" and verdict.client_div == "append-only"


def test_failed_turn_is_not_a_parent():
    tracker = Tracker()
    tracker.add(
        make_turn(
            1, anthropic_body([U1]), "anthropic", anthropic_body([U1]), provider_usage=anthropic_usage(10, 0, 900)
        )
    )
    failed = make_turn(2, anthropic_body([U1, A1, U2]), "anthropic", anthropic_body([U1, A1, U2]), status=529)
    assert tracker.add(failed).where == "error"
    retry = make_turn(
        3,
        anthropic_body([U1, A1, U2]),
        "anthropic",
        anthropic_body([U1, A1, U2]),
        provider_usage=anthropic_usage(30, 900),
    )
    verdict = tracker.add(retry)
    assert verdict.cause == "hit" and retry.lane


def test_lanes_are_bounded():
    tracker = Tracker(keep_per_lane=2, max_lanes=3)
    for i in range(5):
        body = anthropic_body([{"role": "user", "content": f"task {i}"}])
        tracker.add(make_turn(i, body, "anthropic", body, provider_usage=anthropic_usage(10, 0, 900)))
    assert len(tracker) == 3
