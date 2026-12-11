"""Attribution rules, one scenario per cause, on small synthetic conversations."""

from __future__ import annotations

from cachehop.attribute import attribute
from cachehop.formats import parse
from cachehop.providers import min_tokens, ttl_seconds
from cachehop.usage import parse_usage
from tests.builders import (
    A1,
    EPHEMERAL,
    LATE,
    TOOL_ANTHROPIC,
    U1,
    U2,
    anthropic_body,
    anthropic_usage,
    chat_body,
    hoisted,
    make_turn,
    marked_last,
)


def _pair(prev_body, cur_body, prev_usage, cur_usage, *, client=None, **kw):
    """Two Anthropic-format turns where the gateway passes the body through unchanged."""
    prev_client, cur_client = client or (prev_body, cur_body)
    prev = make_turn(1, prev_client, "anthropic", prev_body, provider_usage=prev_usage, t=kw.pop("t_prev", 0.0))
    cur = make_turn(2, cur_client, "anthropic", cur_body, provider_usage=cur_usage, t=kw.pop("t_cur", 10.0))
    return attribute(prev, cur)


def test_first_turn_and_error():
    first = make_turn(
        1, anthropic_body([U1]), "anthropic", anthropic_body([U1]), provider_usage=anthropic_usage(10, 0, 900)
    )
    assert attribute(None, first).cause == "first_turn"
    failed = make_turn(2, anthropic_body([U1, A1, U2]), "anthropic", anthropic_body([U1, A1, U2]), status=400)
    verdict = attribute(first, failed)
    assert (verdict.where, verdict.cause) == ("error", "provider_error")


def test_error_names_a_breakpoint_limit_breach():
    tools = tuple(dict(TOOL_ANTHROPIC, name=f"t{i}", cache_control=EPHEMERAL) for i in range(4))
    body = anthropic_body(marked_last([U1, A1, U2]), tools=tools)  # 4 marked tools + system + newest message
    verdict = attribute(None, make_turn(1, anthropic_body([U1]), "anthropic", body, status=400))
    assert "accepts 4" in verdict.evidence


def test_hit():
    v = _pair(anthropic_body([U1]), anthropic_body([U1, A1, U2]), anthropic_usage(10, 0, 900), anthropic_usage(30, 900))
    assert (v.where, v.cause, v.lost_tokens) == ("none", "hit", 0)


def test_gateway_moved_message():
    m1, m2 = [U1], [U1, A1, LATE, U2]
    prev = make_turn(1, chat_body(m1), "chat", hoisted(m1), provider_usage=anthropic_usage(10, 0, 900))
    cur = make_turn(2, chat_body(m2), "chat", hoisted(m2), provider_usage=anthropic_usage(60, 780, 160))
    v = attribute(prev, cur)
    assert (v.where, v.cause) == ("gateway", "gateway_moved_message")
    assert v.lost_tokens and v.lost_tokens > 0


def test_late_system_message_kept_in_place_is_a_hit():
    m1, m2 = [U1], [U1, A1, LATE, U2]
    prev = make_turn(1, chat_body(m1), "chat", anthropic_body(m1), provider_usage=anthropic_usage(10, 0, 900))
    in_place = anthropic_body([U1, A1, {"role": "user", "content": "[operator note] Plan mode is on."}, U2])
    cur = make_turn(2, chat_body(m2), "chat", in_place, provider_usage=anthropic_usage(60, 900, 40))
    assert attribute(prev, cur).cause == "hit"


def test_dropped_markers_vs_no_markers():
    unmarked = (anthropic_body([U1], marks=False), anthropic_body([U1, A1, U2], marks=False))
    v = _pair(
        *unmarked,
        anthropic_usage(900),
        anthropic_usage(930),
        client=(anthropic_body([U1]), anthropic_body([U1, A1, U2])),
    )
    assert (v.where, v.cause) == ("gateway", "gateway_dropped_markers")
    v = _pair(*unmarked, anthropic_usage(900), anthropic_usage(930))
    assert (v.where, v.cause) == ("client", "client_no_markers")
    assert v.lost_tokens and v.lost_tokens > 0


def test_dropped_auto_cache():
    auto = {"cache_control": EPHEMERAL}
    client = (anthropic_body([U1], marks=False, **auto), anthropic_body([U1, A1, U2], marks=False, **auto))
    v = _pair(
        anthropic_body([U1], marks=False),
        anthropic_body([U1, A1, U2], marks=False),
        anthropic_usage(900),
        anthropic_usage(930),
        client=client,
    )
    assert v.cause == "gateway_dropped_auto_cache"


def test_client_changed_tools():
    tool = dict(TOOL_ANTHROPIC, description="Read any file")
    v = _pair(
        anthropic_body([U1]),
        anthropic_body([U1, A1, U2], tools=(tool,)),
        anthropic_usage(10, 0, 900),
        anthropic_usage(930),
    )
    assert (v.where, v.cause) == ("client", "client_tools_changed")


def test_gateway_reordered_tools():
    a, b = dict(TOOL_ANTHROPIC, name="a"), dict(TOOL_ANTHROPIC, name="b")
    client = (anthropic_body([U1], tools=(a, b)), anthropic_body([U1, A1, U2], tools=(a, b)))
    v = _pair(
        anthropic_body([U1], tools=(a, b)),
        anthropic_body([U1, A1, U2], tools=(b, a)),
        anthropic_usage(10, 0, 900),
        anthropic_usage(930),
        client=client,
    )
    assert (v.where, v.cause) == ("gateway", "gateway_reordered_tools")


def test_gateway_regenerated_ids_in_responses():
    def responses(call_id):
        return {
            "model": "gpt-6.1",
            "input": [
                {"role": "user", "content": "x " * 3000},
                {"type": "function_call", "id": call_id, "call_id": "c1", "name": "run", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            ],
        }

    usage = parse_usage("responses", {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 0}})
    prev = make_turn(
        1,
        anthropic_body([U1]),
        "anthropic",
        responses("fc_aaaaaaaaaa"),
        "responses",
        kind="openai",
        provider_usage=usage,
    )
    cur = make_turn(
        2,
        anthropic_body([U1, A1, U2]),
        "anthropic",
        responses("fc_bbbbbbbbbb"),
        "responses",
        kind="openai",
        provider_usage=usage,
    )
    assert attribute(prev, cur).cause == "gateway_regenerated_ids"


def test_gateway_moved_markers():
    m1, m2 = [U1], [U1, A1, U2]
    prev = make_turn(
        1, anthropic_body(marked_last(m1)), "anthropic", anthropic_body(m1), provider_usage=anthropic_usage(400, 0, 900)
    )
    cur = make_turn(
        2, anthropic_body(marked_last(m2)), "anthropic", anthropic_body(m2), provider_usage=anthropic_usage(430, 900, 0)
    )
    assert attribute(prev, cur).cause == "gateway_moved_markers"


def test_params_changed_by_client_or_gateway():
    think1, think2 = {"type": "enabled", "budget_tokens": 1024}, {"type": "enabled", "budget_tokens": 4096}
    prev_body, cur_body = anthropic_body([U1], thinking=think1), anthropic_body([U1, A1, U2], thinking=think2)
    v = _pair(prev_body, cur_body, anthropic_usage(10, 0, 900), anthropic_usage(930))
    assert (v.where, v.cause) == ("client", "client_params_changed")
    v = _pair(
        prev_body,
        cur_body,
        anthropic_usage(10, 0, 900),
        anthropic_usage(930),
        client=(anthropic_body([U1]), anthropic_body([U1, A1, U2])),
    )
    assert (v.where, v.cause) == ("gateway", "gateway_changed_params")


def test_no_usage():
    usage = parse_usage("chat", {"prompt_tokens": 1000})
    prev = make_turn(1, chat_body([U1]), "chat", chat_body([U1]), "chat", provider_usage=usage, kind="engine")
    cur = make_turn(
        2, chat_body([U1, A1, U2]), "chat", chat_body([U1, A1, U2]), "chat", provider_usage=usage, kind="engine"
    )
    assert attribute(prev, cur).cause == "no_usage"


def test_gateway_shortened_ttl():
    def one_hour(body):
        body["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        return body

    v = _pair(
        anthropic_body([U1]),
        anthropic_body([U1, A1, U2]),
        anthropic_usage(10, 0, 900),
        anthropic_usage(930),
        client=(one_hour(anthropic_body([U1])), one_hour(anthropic_body([U1, A1, U2]))),
        t_cur=400.0,
    )
    assert (v.where, v.cause) == ("gateway", "gateway_shortened_ttl")


def test_ttl_expired_and_hit():
    late = _pair(
        anthropic_body([U1]),
        anthropic_body([U1, A1, U2]),
        anthropic_usage(10, 0, 900),
        anthropic_usage(930),
        t_cur=400.0,
    )
    assert (late.where, late.cause) == ("provider", "ttl_expired")
    soon = _pair(
        anthropic_body([U1]),
        anthropic_body([U1, A1, U2]),
        anthropic_usage(10, 0, 900),
        anthropic_usage(30, 900),
        t_cur=10.0,
    )
    assert soon.where == "none"


def test_lookback_exceeded():
    """The client marks only its newest block; 25 new parts push it beyond Anthropic's 20-block lookback."""
    results = [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"result {i}"} for i in range(25)]
    prev_body = anthropic_body(marked_last([U1]), system=None)
    cur_messages = [U1, A1, {"role": "user", "content": results}]
    cur_messages[-1]["content"][-1] = dict(results[-1], cache_control=EPHEMERAL)
    cur_body = anthropic_body(cur_messages, system=None)
    v = _pair(prev_body, cur_body, anthropic_usage(10, 0, 900), anthropic_usage(930))
    assert (v.where, v.cause) == ("provider", "lookback_exceeded")


def test_below_minimum():
    small = "Answer briefly. " * 80  # ~300 tokens: above the served-test slack, below Claude 5.x's 512 minimum
    v = _pair(
        anthropic_body([U1], system=small),
        anthropic_body([U1, A1, U2], system=small),
        anthropic_usage(10, 0, 300),
        anthropic_usage(330),
    )
    assert (v.where, v.cause) == ("provider", "below_minimum")


def test_gemini_missing_cached_count_reads_zero_and_below_minimum():
    def gemini(texts):
        return {
            "model": "gemini-3.8-flash",
            "systemInstruction": {"parts": [{"text": "s" * 4000}]},
            "contents": [{"role": r, "parts": [{"text": t}]} for r, t in texts],
        }

    prev = make_turn(
        1,
        chat_body([U1]),
        "chat",
        gemini([("user", "a")]),
        "gemini",
        kind="gemini",
        provider_usage=parse_usage("gemini", {"promptTokenCount": 1000}),
    )
    cur = make_turn(
        2,
        chat_body([U1, A1, U2]),
        "chat",
        gemini([("user", "a"), ("model", "b"), ("user", "c")]),
        "gemini",
        kind="gemini",
        provider_usage=parse_usage("gemini", {"promptTokenCount": 1010}),
    )
    v = attribute(prev, cur)
    assert v.read == 0 and v.cause == "below_minimum"


def test_gateway_dropped_cache_key():
    big = "x " * 4000
    usage0 = parse_usage("chat", {"prompt_tokens": 2100, "prompt_tokens_details": {"cached_tokens": 0}})
    client1 = chat_body([{"role": "user", "content": big}], prompt_cache_key="k1")
    client2 = chat_body([{"role": "user", "content": big}, A1, U2], prompt_cache_key="k1")
    prev = make_turn(
        1, client1, "chat", chat_body([{"role": "user", "content": big}]), "chat", kind="openai", provider_usage=usage0
    )
    cur = make_turn(
        2,
        client2,
        "chat",
        chat_body([{"role": "user", "content": big}, A1, U2]),
        "chat",
        kind="openai",
        provider_usage=usage0,
    )
    assert attribute(prev, cur).cause == "gateway_dropped_cache_key"


def test_provider_not_read_is_inferred():
    v = _pair(anthropic_body([U1]), anthropic_body([U1, A1, U2]), anthropic_usage(10, 0, 900), anthropic_usage(930))
    assert (v.where, v.cause) == ("provider", "not_read")
    assert v.inferred and "inferred" in v.evidence


def test_a_miss_without_the_provider_side_blames_no_one():
    prev = make_turn(1, anthropic_body([U1]), "anthropic", client_usage=anthropic_usage(10, 0, 900))
    cur = make_turn(2, anthropic_body([U1, A1, U2]), "anthropic", client_usage=anthropic_usage(930), t=10.0)
    v = attribute(prev, cur)
    assert (v.where, v.cause, v.provider_div) == ("unknown", "no_provider_side", "not recorded")
    assert v.lost_tokens and v.lost_tokens > 0


def test_one_side_still_shows_client_causes():
    edited = dict(TOOL_ANTHROPIC, description="Read a file, then summarise it.")
    prev = make_turn(1, anthropic_body([U1]), "anthropic", client_usage=anthropic_usage(10, 0, 900))
    cur = make_turn(2, anthropic_body([U1, A1, U2], tools=(edited,)), "anthropic", client_usage=anthropic_usage(930))
    assert attribute(prev, cur).cause == "client_tools_changed"


def test_a_parent_without_its_provider_side_is_compared_on_the_client_side():
    """A client prompt against a provider prompt would look like the gateway moved the late system message."""
    m1, m2 = [U1, A1, LATE, U2], [U1, A1, LATE, U2, A1, U2]
    prev = make_turn(1, chat_body(m1), "chat", client_usage=None)
    cur = make_turn(2, chat_body(m2), "chat", hoisted(m2), provider_usage=anthropic_usage(60, 0, 900))
    v = attribute(prev, cur)
    assert v.where != "gateway" and v.provider_div == "not recorded"


def test_provider_minimums_and_ttls():
    assert min_tokens("anthropic", "claude-opus-4-5-20251101") == 4096
    assert min_tokens("anthropic", "claude-opus-4.7") == 2048
    assert min_tokens("anthropic", "claude-sonnet-4-5-20250929") == 1024
    assert min_tokens("anthropic", "claude-sonnet-5") == 1024
    assert min_tokens("bedrock", "us.anthropic.claude-sonnet-5-5") == 512
    assert min_tokens("anthropic", "claude-fable-5-1") == 512
    assert min_tokens("gemini", "gemini-2.5-flash") == 1024
    assert min_tokens("gemini", "gemini-2.5-pro") == 2048
    assert min_tokens("gemini", "gemini-3.8-flash") == 4096
    assert min_tokens("openai", "gpt-6.1") == 1024
    assert min_tokens("engine", "qwen") == 0
    one_hour = anthropic_body([U1])
    one_hour["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    assert ttl_seconds("anthropic", parse(one_hour)) == 3600
    assert ttl_seconds("anthropic", parse(anthropic_body([U1]))) == 300
    assert ttl_seconds("openai", parse(chat_body([U1], prompt_cache_retention="24h"))) == 86400
    assert ttl_seconds("openai", parse(chat_body([U1]))) is None
    assert ttl_seconds("gemini", parse(chat_body([U1]))) is None


# --------------------------------------------------------------------------------- cache lifetimes and unmarked parents
def _one_hour(body):
    body["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    return body


def test_cache_lifetime_is_the_previous_requests():
    """The entry was written by the previous request, so its lifetime is the one that request asked for."""
    prev_1h, cur_5m = _one_hour(anthropic_body([U1])), anthropic_body([U1, A1, U2])
    v = _pair(prev_1h, cur_5m, anthropic_usage(10, 0, 900), anthropic_usage(930), t_cur=600.0)
    assert v.cause != "ttl_expired"
    prev_5m, cur_1h = anthropic_body([U1]), _one_hour(anthropic_body([U1, A1, U2]))
    v = _pair(prev_5m, cur_1h, anthropic_usage(10, 0, 900), anthropic_usage(930), t_cur=600.0)
    assert v.cause == "ttl_expired"


def test_shortened_ttl_looks_at_the_previous_request():
    client = (_one_hour(anthropic_body([U1])), anthropic_body([U1, A1, U2]))
    v = _pair(anthropic_body([U1]), anthropic_body([U1, A1, U2]), anthropic_usage(10, 0, 900), anthropic_usage(930),
              client=client, t_cur=600.0)  # fmt: skip
    assert v.cause == "gateway_shortened_ttl"


def test_a_previous_request_without_markers_left_nothing_to_read():
    """The gateway stripped the markers of a first turn (which has no verdict to show it); the next turn pays."""
    marked, unmarked = anthropic_body([U1]), anthropic_body([U1], marks=False)
    v = _pair(unmarked, anthropic_body([U1, A1, U2]), anthropic_usage(900), anthropic_usage(930),
              client=(marked, anthropic_body([U1, A1, U2])))  # fmt: skip
    assert (v.where, v.cause) == ("gateway", "gateway_dropped_markers")
    assert v.lost_tokens
    v = _pair(unmarked, anthropic_body([U1, A1, U2]), anthropic_usage(900), anthropic_usage(930),
              client=(unmarked, anthropic_body([U1, A1, U2])))  # fmt: skip
    assert (v.where, v.cause) == ("client", "client_no_markers")
