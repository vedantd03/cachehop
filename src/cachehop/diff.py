"""Where, and how, a prompt stopped matching the previous one.

A provider's prefix cache can only serve the part of a request that is identical to something it cached, from the
start. So the first block that differs from the previous request bounds what could be read, and the kind of that
difference names the cause.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from cachehop.prompt import Block, Prompt, Section

__all__ = ["Divergence", "DivergenceKind", "common_prefix", "describe", "first_divergence", "same"]

DivergenceKind = Literal["reordered", "reserialized", "ids", "volatile", "content", "removed", "inserted"]


@dataclass(frozen=True, slots=True)
class Divergence:
    """The first block at which two prompts differ.

    kinds:
      reordered     tools: the same set in another order
      reserialized  same content, other bytes (key order, separators)
      ids           only message or call ids differ
      volatile      only digits differ (dates, times, counters, hashes)
      content       the content changed
      removed       the previous request had a block here that this one lacks
      inserted      a block of another section appears where the previous request had this section
    """

    index: int
    section: Section
    kind: DivergenceKind
    prev_block: Block | None
    cur_block: Block | None

    def describe(self) -> str:
        block = self.cur_block or self.prev_block
        where = f"{self.section}[{block.role}]" if block else self.section
        return f"{self.kind} at block {self.index} ({where})"


def same(a: Block, b: Block) -> bool:
    """Two blocks render the same prompt.

    Tool blocks must match byte for byte, because tool definitions are rendered as written. Message and system blocks
    match on content: providers parse message JSON, so key order inside a message never reaches the prompt."""
    return a.raw == b.raw or (a.section != "tools" and a.section == b.section and a.canon == b.canon)


def common_prefix(a: Prompt, b: Prompt) -> int:
    """Number of leading blocks the two prompts share."""
    n = 0
    for x, y in zip(a.blocks, b.blocks, strict=False):
        if not same(x, y):
            break
        n += 1
    return n


def first_divergence(prev: Prompt, cur: Prompt) -> Divergence | None:
    """None when `cur` starts with every block of `prev` (append-only growth), else the first difference."""
    pb, cb = prev.blocks, cur.blocks
    for i, a in enumerate(pb):
        if i >= len(cb):
            return Divergence(i, a.section, "removed", a, None)
        b = cb[i]
        if same(a, b):
            continue
        if a.section != b.section:
            grew = _count(cb, a.section) > _count(pb, a.section) or _count(cb, b.section) > _count(pb, b.section)
            if grew:
                return Divergence(i, b.section, "inserted", a, b)
            return Divergence(i, a.section, "removed", a, b)
        return Divergence(i, a.section, _kind(prev, cur, a, b), a, b)
    return None


def describe(div: Divergence | None) -> str:
    return "append-only" if div is None else div.describe()


def _kind(prev: Prompt, cur: Prompt, a: Block, b: Block) -> DivergenceKind:
    same_set = a.section == "tools" and _tool_set(prev) == _tool_set(cur)
    if same_set and [x.canon for x in prev.section("tools")] != [x.canon for x in cur.section("tools")]:
        return "reordered"
    if a.canon == b.canon:
        return "reserialized"
    if a.masked == b.masked:
        return "ids"
    if a.volmask == b.volmask:
        return "volatile"
    return "content"


def _count(blocks: list[Block], section: Section) -> int:
    return sum(1 for b in blocks if b.section == section)


def _tool_set(prompt: Prompt) -> Counter[str]:
    return Counter(b.canon for b in prompt.blocks if b.section == "tools")
