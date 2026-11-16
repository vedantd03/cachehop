"""A self-contained demonstration: invented conversations through a simulated gateway and provider.

Nothing here is a measurement. The provider's cache is simulated with Anthropic's documented rules (entries at cache
markers, a 20-block lookback, a 5-minute lifetime) and the gateway's faults are scripted, so the demo shows what
cachehop reports, not how any real gateway or provider behaves. See docs/VALIDATION.md for what was measured.
"""

from __future__ import annotations

import copy
from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.formats import parse
from cachehop.prompt import Block, Prompt, estimate_tokens
from cachehop.providers import ANTHROPIC_LOOKBACK_BLOCKS
from cachehop.tracker import session_key
from cachehop.usage import Usage

__all__ = ["SCENARIOS", "demo_turns"]

_MODEL = "claude-sonnet-5-5"
_EPHEMERAL = {"type": "ephemeral"}
_SYSTEM = "\n".join(
    f"Rule {i}: work in small steps, explain each change in one line, and run the tests before you finish."
    for i in range(1, 90)
)


def _tool(name: str, description: str, *params: str) -> dict[str, Any]:
    properties = {p: {"type": "string"} for p in params}
    return {"name": name, "description": description, "input_schema": {"type": "object", "properties": properties}}


_TOOLS = [
    _tool("read_file", "Read a file.", "path"),
    _tool("write_file", "Write a file.", "path", "content"),
    _tool("run", "Run a shell command.", "cmd"),
]
_STEPS = [
    ("user", "test_stats.py fails. Find the bug in stats.py and fix it."),
    ("assistant", "I'll read stats.py first."),
    ("user", "def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n"),
    ("assistant", "The divisor is off by one. Fixing it."),
    ("user", "written 1 file"),
    ("assistant", "Running the tests."),
    ("user", "3 passed in 0.02s"),
    ("assistant", "Fixed: mean now divides by len(xs)."),
    ("user", "Thanks. Now add a median function with tests."),
    ("assistant", "Adding median and two tests."),
    ("user", "written 2 files"),
]
_LATE_SYSTEM = "The user switched approvals to on-request: ask before running commands."

SCENARIOS = {
    "healthy": "the gateway passes requests through: every turn should read the cache",
    "late-system": "the client sends a system message mid-conversation; the gateway moves it, and its marker, away",
    "dropped-markers": "the gateway removes every cache_control marker",
    "tool-edit": "the client edits a tool description at its third request",
    "double-count": "the gateway passes requests through but reports cached tokens to the client twice",
}


def demo_turns() -> list[Turn]:
    """Every scenario's turns, each scenario its own session."""
    turns: list[Turn] = []
    for name in SCENARIOS:
        turns.extend(_scenario(name, start=1_794_844_800.0 + 3600 * len(turns)))
    return turns


def _scenario(name: str, start: float) -> list[Turn]:
    provider_cache = _SimulatedCache()
    turns = []
    for k, cut in enumerate((1, 3, 5, 7, 9, 11)):
        client = _client_request(name, k, cut)
        upstream = _gateway(name, client)
        provider_prompt = parse(upstream, "anthropic")
        t = start + 20.0 * k
        usage = provider_cache.serve(provider_prompt, t)
        told = _usage_told(name, usage)
        turns.append(
            Turn(
                id=f"{name}#{k + 1}",
                t=t,
                client=Side(parse(client, "anthropic"), told),
                provider=Side(provider_prompt, usage),
                provider_kind="anthropic",
                gateway="demo-gateway",
                session=session_key("demo", name),
            )
        )
    return turns


def _client_request(name: str, k: int, cut: int) -> dict[str, Any]:
    tools = copy.deepcopy(_TOOLS)
    if name == "tool-edit" and k >= 2:
        tools[0]["description"] = "Read a file from the working directory."
    messages: list[dict[str, Any]] = [{"role": role, "content": text} for role, text in _STEPS[:cut]]
    if name == "late-system" and cut >= 7:  # after a user turn, as Anthropic requires
        messages.insert(7, {"role": "system", "content": _LATE_SYSTEM})
    last = messages[-1]
    last["content"] = [{"type": "text", "text": last["content"], "cache_control": _EPHEMERAL}]
    return {
        "model": _MODEL,
        "max_tokens": 1024,
        "system": [{"type": "text", "text": _SYSTEM, "cache_control": _EPHEMERAL}],
        "tools": tools,
        "messages": messages,
    }


def _gateway(name: str, client: dict[str, Any]) -> dict[str, Any]:
    body = copy.deepcopy(client)
    if name == "late-system":  # hoisted with its text only: a cache marker it carried is lost on the way
        late = [m for m in body["messages"] if m["role"] == "system"]
        body["messages"] = [m for m in body["messages"] if m["role"] != "system"]
        body["system"] += [{"type": "text", "text": _text(m["content"])} for m in late]
    if name == "dropped-markers":
        body = _without_markers(body)
    return body


def _usage_told(name: str, usage: Usage) -> Usage:
    if name == "double-count" and usage.total is not None:
        return Usage("anthropic", usage.total + (usage.read or 0), usage.read, usage.write, usage.write_5m, 0)
    return Usage("anthropic", usage.total, usage.read, usage.write, usage.write_5m, usage.write_1h)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def _without_markers(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _without_markers(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_without_markers(x) for x in obj]
    return obj


class _SimulatedCache:
    """Anthropic-style prefix caching: an entry ends at each marked block; a breakpoint finds the longest cached prefix
    within 20 blocks before it; entries live 5 minutes from their last use."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, ...], float] = {}

    def serve(self, prompt: Prompt, t: float) -> Usage:
        keys = [_key(b) for b in prompt.blocks]
        self.entries = {k: expiry for k, expiry in self.entries.items() if expiry >= t}
        breakpoints = [i + 1 for i, b in enumerate(prompt.blocks) if b.marked]
        read_end = 0
        for m in breakpoints:
            for end in range(m, max(0, m - ANTHROPIC_LOOKBACK_BLOCKS) - 1, -1):
                if tuple(keys[:end]) in self.entries:
                    read_end = max(read_end, end)
                    self.entries[tuple(keys[:end])] = t + 300
                    break
        write_end = max(breakpoints, default=0)
        for m in breakpoints:
            self.entries[tuple(keys[:m])] = t + 300
        total = estimate_tokens(prompt.size)
        read = _tokens(prompt.blocks[:read_end])
        write = max(0, _tokens(prompt.blocks[:write_end]) - read) if write_end > read_end else 0
        return Usage("anthropic", total, read, write, write, 0)


def _key(block: Block) -> str:
    return block.raw if block.section == "tools" else block.canon


def _tokens(blocks: list[Block]) -> int:
    return estimate_tokens(sum(b.size for b in blocks))
