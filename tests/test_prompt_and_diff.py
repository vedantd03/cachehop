"""Block hashing and first-divergence kinds."""

from __future__ import annotations

from cachehop.diff import common_prefix, describe, first_divergence, same
from cachehop.formats import parse
from cachehop.prompt import estimate_tokens, make_block
from tests.builders import A1, SYSTEM, TOOL_ANTHROPIC, U1, U2, anthropic_body


def test_markers_do_not_change_hashes():
    plain = make_block("msg", "user", {"type": "text", "text": "hi"})
    marked = make_block("msg", "user", {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}})
    assert (plain.raw, plain.canon) == (marked.raw, marked.canon)


def test_hash_levels():
    a = make_block("msg", "assistant", {"id": "msg_aaaaaaaa", "text": "Run at 2026-11-12"})
    reordered = make_block("msg", "assistant", {"text": "Run at 2026-11-12", "id": "msg_aaaaaaaa"})
    new_id = make_block("msg", "assistant", {"id": "msg_bbbbbbbb", "text": "Run at 2026-11-12"})
    new_date = make_block("msg", "assistant", {"id": "msg_aaaaaaaa", "text": "Run at 2026-11-13"})
    assert a.raw != reordered.raw and a.canon == reordered.canon
    assert a.canon != new_id.canon and a.masked == new_id.masked
    assert a.masked != new_date.masked and a.volmask == new_date.volmask


def test_tools_are_never_unwrapped():
    tool = {"name": "t", "content": [{"type": "text", "text": "x"}]}
    flat = {"name": "t", "content": "x"}
    assert make_block("tools", "t", tool).canon != make_block("tools", "t", flat).canon
    assert make_block("msg", "t", tool).canon == make_block("msg", "t", flat).canon


def test_estimate_tokens():
    assert estimate_tokens(4000) == 1000


def test_equivalent_encodings_are_equal_but_tool_key_order_is_not():
    a = parse(anthropic_body([{"role": "user", "content": [{"type": "text", "text": "hi"}]}]))
    b = parse(anthropic_body([{"role": "user", "content": "hi"}]))
    assert first_divergence(a, b) is None
    c = parse(anthropic_body([{"role": "user", "content": [{"text": "hi", "type": "text"}]}]))
    assert first_divergence(a, c) is None
    tool = {"description": "Read a file", "name": "read_file", "input_schema": TOOL_ANTHROPIC["input_schema"]}
    div = first_divergence(parse(anthropic_body([U1])), parse(anthropic_body([U1], tools=(tool,))))
    assert div is not None and div.section == "tools" and div.kind == "reserialized"


def test_extended_message_is_append_only():
    """A gateway that merges a new user part into the previous message keeps the earlier parts as a prefix."""
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
    prev = parse(anthropic_body([U1, A1, {"role": "user", "content": [result]}]))
    cur = parse(anthropic_body([U1, A1, {"role": "user", "content": [result, {"type": "text", "text": "next"}]}]))
    assert first_divergence(prev, cur) is None
    assert common_prefix(prev, cur) == len(prev.blocks)


def test_divergence_kinds():
    t1, t2 = dict(TOOL_ANTHROPIC, name="a"), dict(TOOL_ANTHROPIC, name="b")
    div = first_divergence(parse(anthropic_body([U1], tools=(t1, t2))), parse(anthropic_body([U1], tools=(t2, t1))))
    assert div is not None and div.kind == "reordered"

    v1 = parse(anthropic_body([U1], system="Today is 2026-11-12. " + SYSTEM))
    v2 = parse(anthropic_body([U1], system="Today is 2026-11-13. " + SYSTEM))
    div = first_divergence(v1, v2)
    assert div is not None and div.kind == "volatile"

    call = {"type": "function_call", "id": "fc_abc123456", "call_id": "c1", "name": "x", "arguments": "{}"}
    r1 = parse({"model": "gpt", "input": [call]}, "responses")
    r2 = parse({"model": "gpt", "input": [dict(call, id="fc_zzz999999")]}, "responses")
    div = first_divergence(r1, r2)
    assert div is not None and div.kind == "ids"

    edited = parse(anthropic_body([{"role": "user", "content": "Fix calc.py now"}]))
    div = first_divergence(parse(anthropic_body([U1])), edited)
    assert div is not None and div.kind == "content" and div.section == "msg"


def test_removed_and_inserted():
    long = parse(anthropic_body([U1, A1, U2]))
    short = parse(anthropic_body([U1]))
    div = first_divergence(long, short)
    assert div is not None and div.kind == "removed"

    no_system = parse(anthropic_body([U1], system=None))
    with_system = parse(anthropic_body([U1]))
    div = first_divergence(no_system, with_system)
    assert div is not None and div.kind == "inserted" and div.section == "system"
    assert describe(div).startswith("inserted at block 1 (system")
    assert describe(None) == "append-only"


def test_same_requires_bytes_for_tools():
    a = make_block("tools", "t", {"a": 1, "b": 2})
    b = make_block("tools", "t", {"b": 2, "a": 1})
    assert not same(a, b)
    assert same(make_block("system", "s", {"a": 1, "b": 2}), make_block("system", "s", {"b": 2, "a": 1}))
