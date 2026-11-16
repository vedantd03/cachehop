"""One test per false alarm or parsing bug cachehop has had.

The plugin's empty provider body is covered in test_litellm_plugin.py.
"""

from __future__ import annotations

from cachehop.attribute import attribute
from cachehop.diff import first_divergence
from cachehop.formats import parse
from cachehop.tracker import Tracker
from tests.builders import A1, EPHEMERAL, SYSTEM, U1, U2, anthropic_body, anthropic_usage, chat_body, make_turn


def test_key_order_inside_a_message_is_not_a_change():
    """new-api re-serialises message objects; providers parse message JSON, so the order never reaches the prompt."""
    first = {"role": "user", "content": [{"type": "text", "text": "Fix calc.py"}]}
    reordered = {"content": [{"text": "Fix calc.py", "type": "text"}], "role": "user"}
    prev = make_turn(1, chat_body([U1]), "chat", anthropic_body([first]), provider_usage=anthropic_usage(10, 0, 900))
    cur = make_turn(
        2,
        chat_body([U1, A1, U2]),
        "chat",
        anthropic_body([reordered, A1, U2]),
        provider_usage=anthropic_usage(30, 0, 0),
    )
    verdict = attribute(prev, cur)
    assert verdict.where != "gateway" and verdict.provider_div == "append-only"


def test_one_part_text_list_equals_plain_string():
    """Bifrost alternates between the two encodings; they render the same."""
    as_list = parse(anthropic_body([{"role": "user", "content": [{"type": "text", "text": "Fix calc.py"}]}]))
    as_string = parse(anthropic_body([U1]))
    assert first_divergence(as_list, as_string) is None


def test_chat_part_markers_survive_normalisation():
    marked = parse(
        chat_body([{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": EPHEMERAL}]}])
    )
    plain = parse(chat_body([{"role": "user", "content": "hi"}]))
    assert marked.blocks[-1].marked and not plain.blocks[-1].marked
    assert first_divergence(marked, plain) is None


def test_prompt_cache_breakpoint_is_a_marker():
    part = {"type": "input_text", "text": "hi", "prompt_cache_breakpoint": {"mode": "explicit"}}
    assert parse({"model": "gpt-6.1", "input": [{"role": "user", "content": [part]}]}).markers == 1


def test_runs_with_their_own_session_do_not_pair():
    """Each conversation with its own session id starts fresh: its first turn never pairs with another's last."""
    tracker = Tracker()
    for run in ("run-a", "run-b"):
        turn = make_turn(
            1,
            anthropic_body([U1]),
            "anthropic",
            anthropic_body([U1]),
            provider_usage=anthropic_usage(10, 0, 900),
            session=run,
        )
        assert tracker.add(turn).cause == "first_turn"


def test_timestamp_zero_is_a_timestamp():
    prev = make_turn(
        1, anthropic_body([U1]), "anthropic", anthropic_body([U1]), provider_usage=anthropic_usage(10, 0, 900), t=0.0
    )
    cur = make_turn(
        2,
        anthropic_body([U1, A1, U2]),
        "anthropic",
        anthropic_body([U1, A1, U2]),
        provider_usage=anthropic_usage(930),
        t=400.0,
    )
    assert attribute(prev, cur).cause == "ttl_expired"


def test_usage_decides_over_a_volatile_system_line():
    """Claude Code's billing line changes every request, yet reads stay high: when usage shows a hit, it is a hit."""

    def body(n, messages):
        return anthropic_body(messages, system=f"billing cch={n:05x}; " + SYSTEM)

    prev = make_turn(1, body(1, [U1]), "anthropic", body(1, [U1]), provider_usage=anthropic_usage(10, 0, 900))
    cur = make_turn(
        2, body(2, [U1, A1, U2]), "anthropic", body(2, [U1, A1, U2]), provider_usage=anthropic_usage(30, 880, 20)
    )
    verdict = attribute(prev, cur)
    assert verdict.cause == "hit"
    assert verdict.client_div.startswith("volatile")
