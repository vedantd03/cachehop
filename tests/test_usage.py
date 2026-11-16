"""Usage normalisation per format, streamed usage, and the integrity flags."""

from __future__ import annotations

import json

import pytest

from cachehop.integrity import check
from cachehop.usage import Usage, parse_usage, sse_usage, usage_from_response


def _usage(fmt: str, raw: dict) -> Usage:
    usage = parse_usage(fmt, raw)
    assert usage is not None
    return usage


@pytest.mark.parametrize(
    ("fmt", "raw", "expected"),
    [
        (
            "anthropic",
            {"input_tokens": 10, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 90},
            (1000, 900, 90),
        ),
        ("converse", {"inputTokens": 10, "cacheReadInputTokens": 900, "cacheWriteInputTokens": 90}, (1000, 900, 90)),
        (
            "chat",
            {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 90}},
            (1000, 900, 90),
        ),
        (
            "chat",
            {"prompt_tokens": 1000, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 90},
            (1000, 900, 90),
        ),
        ("chat", {"prompt_tokens": 1000}, (1000, None, None)),
        ("responses", {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 900}}, (1000, 900, None)),
        ("gemini", {"promptTokenCount": 1000, "cachedContentTokenCount": 900}, (1000, 900, None)),
        ("gemini", {"promptTokenCount": 1000}, (1000, 0, None)),
    ],
)
def test_parse_usage(fmt, raw, expected):
    usage = _usage(fmt, raw)
    assert (usage.total, usage.read, usage.write) == expected


def test_anthropic_ttl_split_and_uncached():
    usage = _usage(
        "anthropic",
        {
            "input_tokens": 10,
            "cache_creation_input_tokens": 900,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 900},
        },
    )
    assert usage.write_1h == 900 and usage.uncached == 10


def test_unknown_and_malformed():
    assert parse_usage("soap", {}) is None
    assert parse_usage("chat", None) is None
    assert _usage("chat", {"prompt_tokens": "lots"}).total is None
    assert _usage("anthropic", {"input_tokens": None}).total is None


def test_usage_from_response():
    assert usage_from_response("gemini", {"usageMetadata": {"promptTokenCount": 5}}).total == 5  # type: ignore[union-attr]
    completed = {"type": "response.completed", "response": {"usage": {"input_tokens": 7}}}
    assert usage_from_response("responses", completed).total == 7  # type: ignore[union-attr]
    assert usage_from_response("chat", "not a dict") is None


def _sse(*events: dict) -> str:
    return "".join(f"event: x\ndata: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def test_sse_usage_per_format():
    anthropic = _sse(
        {"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 900}}},
        {"type": "content_block_delta"},
        {"type": "message_delta", "usage": {"output_tokens": 5, "cache_creation_input_tokens": 90}},
    )
    usage = sse_usage("anthropic", anthropic)
    assert usage is not None and (usage.total, usage.read, usage.write) == (1000, 900, 90)
    chat = _sse({"choices": []}, {"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 900}}})
    assert sse_usage("chat", chat).read == 900  # type: ignore[union-attr]
    responses = _sse({"type": "response.completed", "response": {"usage": {"input_tokens": 1000}}})
    assert sse_usage("responses", responses).total == 1000  # type: ignore[union-attr]
    gemini = _sse({"usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 600}})
    assert sse_usage("gemini", gemini).read == 600  # type: ignore[union-attr]
    assert sse_usage("chat", "data: not json\n\n") is None


# ---------------------------------------------------------------------------------------------- integrity
PROVIDER = _usage("chat", {"prompt_tokens": 930, "prompt_tokens_details": {"cached_tokens": 890}})


def _flags(provider: Usage | None, client: Usage | None, est: int = 930, **kw) -> set[str]:
    return {f["flag"] for f in check(provider, client, est, **kw)}


def test_double_count():
    """LLM-Rosetta style: input includes the cached part, and the cached part is added again."""
    client = _usage("anthropic", {"input_tokens": 930, "cache_read_input_tokens": 890})
    assert "double_count" in _flags(PROVIDER, client)


def test_undercount_and_cached_dropped():
    assert _flags(PROVIDER, _usage("chat", {"prompt_tokens": 40})) >= {"undercount", "cached_dropped"}


def test_cached_changed_and_view_differs():
    client = _usage("chat", {"prompt_tokens": 1200, "prompt_tokens_details": {"cached_tokens": 700}})
    assert _flags(PROVIDER, client) == {"cached_changed", "client_view_differs"}


def test_write_dropped_and_ttl_split_dropped():
    provider = _usage(
        "anthropic",
        {
            "input_tokens": 10,
            "cache_creation_input_tokens": 900,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 900},
        },
    )
    assert "ttl_split_dropped" in _flags(
        provider, _usage("anthropic", {"input_tokens": 10, "cache_creation_input_tokens": 900})
    )
    assert "write_dropped" in _flags(provider, _usage("anthropic", {"input_tokens": 910}))


def test_prompt_mismatch_respects_server_side_prompts():
    provider = _usage("chat", {"prompt_tokens": 5000})
    assert "prompt_mismatch" in _flags(provider, None, est=1000)
    assert "prompt_mismatch" not in _flags(provider, None, est=1000, body_holds_prompt=False)
    assert _flags(provider, None, est=100) == set()


def test_consistent_usage_raises_nothing():
    assert _flags(PROVIDER, PROVIDER) == set()
