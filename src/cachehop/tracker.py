"""Pair each request with the previous turn of its own conversation, and attribute it.

Conversations are found from the client side, since that is what the user controls:

- session: an explicit header (x-cachehop-session, x-session-id, session_id, x-claude-code-session-id,
  conversation_id), Claude Code's metadata.user_id, OpenAI `user`, or prompt_cache_key; otherwise one default
  session. Session ids are kept only as hashes.
- lane: (session, client model, canonical hash of the first conversation block).
- previous turn: among the lane's recent turns, one this request fully extends, then the longest common prefix,
  then the most recent. Earlier turns stay in the lane, so two conversations with one opening each find their own
  parent.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from cachehop.attribute import Turn, Verdict, attribute
from cachehop.diff import common_prefix
from cachehop.prompt import Prompt, digest

__all__ = ["SESSION_HEADERS", "Tracker", "session_key", "session_matches", "session_of"]

SESSION_HEADERS = ("x-cachehop-session", "x-session-id", "session_id", "x-claude-code-session-id", "conversation_id")
_CLAUDE_CODE_SESSION = re.compile(r"session_([0-9a-fA-F-]{8,})")


def session_key(source: str, value: str) -> str:
    """The stored form of a session id: its source and a hash, never the id itself."""
    return f"{source}:{digest(value)[:12]}"


def session_matches(stored: str, query: str) -> bool:
    """Does a stored session key belong to `query`, given either as the key itself or as the raw session id?"""
    return stored == query or stored.endswith(":" + digest(query)[:12])


def session_of(body: Mapping[str, Any], headers: Mapping[str, Any] | None = None) -> str:
    """The session a client request belongs to."""
    lowered = {str(k).lower(): v for k, v in (headers or {}).items()}
    for name in SESSION_HEADERS:
        if lowered.get(name):
            return session_key("header", str(lowered[name]))
    metadata = body.get("metadata")
    user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
    if isinstance(user_id, str) and user_id:
        match = _CLAUDE_CODE_SESSION.search(user_id)
        return session_key("claude-code", match.group(1)) if match else session_key("user", user_id)
    if isinstance(body.get("user"), str) and body["user"]:
        return session_key("user", body["user"])
    if body.get("prompt_cache_key"):
        return session_key("cache-key", str(body["prompt_cache_key"]))
    return "default"


class Tracker:
    """Keeps the last few turns per lane and attributes each new turn against its parent."""

    def __init__(self, keep_per_lane: int = 8, max_lanes: int = 5000) -> None:
        self._lanes: OrderedDict[tuple[str, str, str], list[Turn]] = OrderedDict()
        self.keep_per_lane = keep_per_lane
        self.max_lanes = max_lanes

    def __len__(self) -> int:
        return len(self._lanes)

    def add(self, turn: Turn) -> Verdict:
        prompt = turn.client.prompt
        key = (turn.session, prompt.model, _opening(prompt))
        candidates = self._lanes.get(key, [])
        prev = max(candidates, key=lambda t: _rank(t, prompt)) if candidates else None
        turn.lane = f"{turn.session}|{prompt.model}|{key[2][:8]}"
        verdict = attribute(prev, turn)
        if verdict.where == "error":
            return verdict  # nothing was cached; the next turn compares with the last request that went through
        candidates.append(turn)
        self._lanes[key] = candidates[-self.keep_per_lane :]
        self._lanes.move_to_end(key)
        while len(self._lanes) > self.max_lanes:
            self._lanes.popitem(last=False)
        return verdict


def _opening(prompt: Prompt) -> str:
    for block in prompt.blocks:
        if block.section == "msg":
            return block.canon
    return "-"


def _rank(candidate: Turn, prompt: Prompt) -> tuple[bool, int, float]:
    """A turn this request fully extends beats a longer partial match; then the most recent wins."""
    shared = common_prefix(candidate.client.prompt, prompt)
    return shared == len(candidate.client.prompt.blocks), shared, candidate.t if candidate.t is not None else 0.0
