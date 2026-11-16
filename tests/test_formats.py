"""Parsing each wire format into blocks in provider prefix order, with markers and cache fields."""

from __future__ import annotations

import pytest

from cachehop.formats import detect, model_from_path, parse
from cachehop.prompt import digest
from tests.builders import EPHEMERAL, SYSTEM, TOOL_CHAT, U1, anthropic_body, chat_body


@pytest.mark.parametrize(
    ("body", "path", "expected"),
    [
        ({"contents": []}, None, "gemini"),
        ({"input": "hi"}, None, "responses"),
        ({"messages": [], "toolConfig": {}}, None, "converse"),
        ({"messages": [], "system": "s"}, None, "anthropic"),
        (
            {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}]},
            None,
            "anthropic",
        ),
        ({"messages": [{"role": "user", "content": [{"toolResult": {}}]}]}, None, "converse"),
        ({"messages": [{"role": "user", "content": "hi"}]}, None, "chat"),
        ({"messages": []}, "/v1/messages", "anthropic"),
        ({"messages": []}, "/v1/chat/completions", "chat"),
        ({}, "/v1/responses", "responses"),
        ({}, "/v1beta/models/gemini-3:streamGenerateContent", "gemini"),
        ({}, "/model/anthropic.claude/converse", "converse"),
    ],
)
def test_detect(body, path, expected):
    assert detect(body, path) == expected


def test_model_from_path():
    assert model_from_path("/v1beta/models/gemini-3.8-flash:generateContent") == "gemini-3.8-flash"
    assert model_from_path("/model/us.anthropic.claude-sonnet-5-5/converse") == "us.anthropic.claude-sonnet-5-5"
    assert model_from_path(None) == ""
    assert parse({"contents": []}, path="/v1beta/models/gemini-3.8-flash:generateContent").model == "gemini-3.8-flash"


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError, match="unknown wire format"):
        parse({}, "soap")


def test_anthropic_order_markers_and_mid_system():
    body = anthropic_body([U1, {"role": "system", "content": "late"}], cache_control={"type": "ephemeral", "ttl": "1h"})
    prompt = parse(body)
    assert [b.section for b in prompt.blocks] == ["tools", "system", "msg", "msg"]
    assert prompt.blocks[0].role == "read_file"
    assert prompt.blocks[1].marked
    assert prompt.auto_cache and prompt.auto_ttl == "1h"
    assert prompt.mid_system == [1]
    assert prompt.markers == 2


def test_anthropic_string_system_equals_one_text_block():
    string_body = anthropic_body([U1], system=None)
    string_body["system"] = SYSTEM
    as_string = parse(string_body)
    as_list = parse(anthropic_body([U1], marks=False))
    assert [b.raw for b in as_string.blocks] == [b.raw for b in as_list.blocks]


def test_anthropic_one_hour_marker_ttl():
    body = anthropic_body([U1])
    body["system"][0]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    assert parse(body).blocks[1].ttl == "1h"


def test_chat_order_and_engine_order():
    body = chat_body([U1])
    assert [b.section for b in parse(body).blocks] == ["tools", "system", "msg"]
    assert [b.section for b in parse(body, engine=True).blocks] == ["system", "tools", "msg"]


def test_chat_tool_calls_render_after_text():
    body = chat_body(
        [
            U1,
            {
                "role": "assistant",
                "content": "Reading.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file text"},
        ]
    )
    prompt = parse(body)
    roles = [(b.section, b.role) for b in prompt.blocks]
    assert roles == [
        ("tools", "read_file"),
        ("system", "system"),
        ("msg", "user"),
        ("msg", "assistant"),
        ("msg", "assistant"),
        ("msg", "tool"),
        ("msg", "tool"),
    ]


def test_chat_cache_fields_are_hashed():
    prompt = parse(chat_body([U1], prompt_cache_key="team-42", prompt_cache_retention="24h"))
    assert prompt.cache_key == digest("team-42")
    assert prompt.retention == "24h"


def test_chat_mid_conversation_system_message():
    prompt = parse(chat_body([U1, {"role": "developer", "content": "late"}]))
    assert prompt.mid_system == [2]
    assert [b.section for b in prompt.blocks].count("system") == 1


def test_responses_string_input_instructions_and_items():
    prompt = parse({"model": "gpt-6.1", "instructions": "Be brief.", "input": "hi"})
    assert [(b.section, b.role) for b in prompt.blocks] == [("system", "instructions"), ("msg", "user")]
    body = {
        "model": "gpt-6.1",
        "input": [
            {"role": "developer", "content": "rules"},
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call", "id": "fc_abc123456", "call_id": "c1", "name": "x", "arguments": "{}"},
            {"role": "developer", "content": "late"},
        ],
        "previous_response_id": "resp_abc",
    }
    prompt = parse(body)
    assert [b.section for b in prompt.blocks] == ["system", "msg", "msg", "msg"]
    assert prompt.mid_system == [3]
    assert prompt.prev_response == digest("resp_abc")
    assert not prompt.holds_whole_prompt


def test_responses_explicit_breakpoints():
    body = {
        "model": "gpt-6.1",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "hi", "prompt_cache_breakpoint": {"mode": "explicit"}}],
            }
        ],
        "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
    }
    prompt = parse(body)
    assert prompt.markers == 1 and prompt.cache_mode == "explicit" and prompt.retention == "12h"


def test_gemini_order_and_cached_content():
    body = {
        "systemInstruction": {"parts": [{"text": "s"}]},
        "tools": [{"functionDeclarations": [{"name": "a"}, {"name": "b"}]}],
        "contents": [{"role": "user", "parts": [{"text": "hi"}, {"text": "there"}]}],
        "cachedContent": "cachedContents/abc",
    }
    prompt = parse(body)
    assert [(b.section, b.role) for b in prompt.blocks] == [
        ("system", "system"),
        ("tools", "a"),
        ("tools", "b"),
        ("msg", "user"),
        ("msg", "user"),
    ]
    assert prompt.cached_content == digest("cachedContents/abc")
    assert not prompt.holds_whole_prompt


def test_converse_cache_points_mark_the_previous_block():
    body = {
        "toolConfig": {
            "tools": [{"toolSpec": {"name": "t"}}, {"cachePoint": {"type": "default"}}],
            "toolChoice": {"auto": {}},
        },
        "system": [{"text": "s"}, {"cachePoint": {"type": "default"}}],
        "messages": [{"role": "user", "content": [{"text": "hi"}, {"cachePoint": {"type": "default"}}]}],
    }
    prompt = parse(body, "converse")
    assert [(b.section, b.marked) for b in prompt.blocks] == [("tools", True), ("system", True), ("msg", True)]
    assert "toolChoice" in prompt.params


def test_params_are_hashed():
    a = parse(anthropic_body([U1], thinking={"type": "enabled", "budget_tokens": 1024}))
    b = parse(anthropic_body([U1], thinking={"type": "enabled", "budget_tokens": 2048}))
    assert set(a.params) == {"thinking"} and a.params != b.params


def test_chat_tool_marker_is_read():
    tool = dict(TOOL_CHAT, cache_control=EPHEMERAL)
    assert parse(chat_body([U1], tools=[tool])).blocks[0].marked


def test_a_marker_on_a_whole_message_closes_its_last_block():
    """LiteLLM accepts cache_control on a Chat message itself, not only on its content parts."""
    message = {"role": "user", "content": "Fix calc.py", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    prompt = parse(chat_body([message]))
    assert prompt.blocks[-1].marked and prompt.blocks[-1].ttl == "1h"
    assert prompt.markers == 1
    item = {"role": "user", "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}],
            "prompt_cache_breakpoint": {"mode": "explicit"}}  # fmt: skip
    responses = parse({"model": "gpt-6.1", "input": [item]})
    assert [b.marked for b in responses.blocks] == [False, True]


def test_converse_thinking_is_a_parameter():
    def body(budget: int) -> dict:
        return {"messages": [], "inferenceConfig": {},
                "additionalModelRequestFields": {"thinking": {"type": "enabled", "budget_tokens": budget}}}  # fmt: skip

    a, b = parse(body(1024), "converse"), parse(body(4096), "converse")
    assert "thinking" in a.params and a.params != b.params
