"""A fake LLM provider for the end-to-end run: Anthropic Messages, OpenAI Chat Completions and OpenAI Responses,
streamed or not, with prompt caching simulated the way each provider documents it. Standard library only.

    python fake_provider.py PORT

Anthropic caches only at marked blocks: each `cache_control` (or a top-level one, on the last block) writes an entry
for the prefix ending there, and each breakpoint reads the longest entry within 20 blocks before it. OpenAI caches
automatically: the longest prefix seen before, from 1,024 tokens up, in steps of 128. A token is four characters of
the block's JSON. Replies, ids and timestamps derive from the request, so the same request always gets the same bytes.

A newest message containing [fail-once] fails the first time its request is seen (Anthropic 529, OpenAI 500), and
[fail-always] always gets a 400.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

LOOKBACK = 20
CREATED = 1_800_000_000

_lock = threading.Lock()
_anthropic_entries: set[str] = set()
_openai_prefixes: dict[str, int] = {}
_failed_once: set[str] = set()


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _tokens(value: Any) -> int:
    return max(1, len(_canon(value)) // 4)


def _unmarked(block: Any) -> Any:
    return {k: v for k, v in block.items() if k != "cache_control"} if isinstance(block, dict) else block


def _prefixes(blocks: list[Any]) -> list[tuple[str, int]]:
    """(hash of the prefix ending at each block, its size in tokens)."""
    out, digest, size = [], hashlib.sha256(), 0
    for block in blocks:
        digest.update(_canon(_unmarked(block)).encode())
        size += _tokens(_unmarked(block))
        out.append((digest.copy().hexdigest(), size))
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def _anthropic_blocks(body: dict[str, Any]) -> list[Any]:
    blocks: list[Any] = list(body.get("tools") or [])
    system = body.get("system")
    blocks += [{"type": "text", "text": system}] if isinstance(system, str) else list(system or [])
    for message in body.get("messages") or []:
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        blocks += [{"role": message.get("role"), **p} for p in parts]
    return blocks


def anthropic_usage(body: dict[str, Any]) -> dict[str, int]:
    blocks = _anthropic_blocks(body)
    prefixes = _prefixes(blocks)
    marks = [i for i, b in enumerate(blocks) if isinstance(b, dict) and b.get("cache_control")]
    if body.get("cache_control") and blocks:
        marks.append(len(blocks) - 1)
    total = prefixes[-1][1] if prefixes else 0
    with _lock:
        read = 0
        for m in marks:
            for i in range(m, max(-1, m - LOOKBACK - 1), -1):
                if prefixes[i][0] in _anthropic_entries:
                    read = max(read, prefixes[i][1])
                    break
        write = max(0, prefixes[max(marks)][1] - read) if marks else 0
        _anthropic_entries.update(prefixes[m][0] for m in marks)
    return {
        "input_tokens": total - read - write,
        "cache_creation_input_tokens": write,
        "cache_read_input_tokens": read,
        "output_tokens": 5,
    }


def anthropic_reply(body: dict[str, Any], key: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    usage = anthropic_usage(body)
    text = f"ok {key[:8]}"
    message = {
        "id": f"msg_{key[:24]}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model"),
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    start = {**message, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 1}}
    events = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": usage["output_tokens"]},
        },
        {"type": "message_stop"},
    ]
    return message, events


# ------------------------------------------------------------------------------------------------ OpenAI
def openai_cached(blocks: list[Any]) -> tuple[int, int]:
    """(prompt tokens, cached tokens) under automatic prefix caching."""
    prefixes = _prefixes(blocks)
    total = prefixes[-1][1] if prefixes else 0
    with _lock:
        seen = max((size for digest, size in prefixes if digest in _openai_prefixes), default=0)
        _openai_prefixes.update(prefixes)
    cached = 0 if seen < 1024 else 1024 + (seen - 1024) // 128 * 128
    return total, cached


def chat_reply(body: dict[str, Any], key: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total, cached = openai_cached(list(body.get("tools") or []) + list(body.get("messages") or []))
    usage = {
        "prompt_tokens": total,
        "completion_tokens": 5,
        "total_tokens": total + 5,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    text, ident, model = f"ok {key[:8]}", f"chatcmpl-{key[:24]}", body.get("model")
    completion = {
        "id": ident,
        "object": "chat.completion",
        "created": CREATED,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": usage,
    }
    chunk = {"id": ident, "object": "chat.completion.chunk", "created": CREATED, "model": model}
    events = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    if (body.get("stream_options") or {}).get("include_usage"):
        events.append({**chunk, "choices": [], "usage": usage})
    return completion, events


def responses_reply(body: dict[str, Any], key: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    items = body.get("input")
    items = [{"role": "user", "content": items}] if isinstance(items, str) else list(items or [])
    instructions = [{"instructions": body["instructions"]}] if body.get("instructions") else []
    total, cached = openai_cached(list(body.get("tools") or []) + instructions + items)
    text = f"ok {key[:8]}"
    part = {"type": "output_text", "text": text, "annotations": []}
    item = {"type": "message", "id": f"msg_{key[:24]}", "status": "completed", "role": "assistant", "content": [part]}
    response = {
        "id": f"resp_{key[:24]}",
        "object": "response",
        "created_at": CREATED,
        "status": "completed",
        "model": body.get("model"),
        "output": [item],
        "usage": {
            "input_tokens": total,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": total + 5,
        },
    }
    pending = {**response, "status": "in_progress", "output": [], "usage": None}
    events = [
        {"type": "response.created", "response": pending},
        {"type": "response.in_progress", "response": pending},
        {"type": "response.output_item.added", "output_index": 0,
         "item": {**item, "status": "in_progress", "content": []}},
        {"type": "response.content_part.added", "item_id": item["id"], "output_index": 0, "content_index": 0,
         "part": {**part, "text": ""}},
        {"type": "response.output_text.delta", "item_id": item["id"], "output_index": 0, "content_index": 0,
         "delta": text},
        {"type": "response.output_text.done", "item_id": item["id"], "output_index": 0, "content_index": 0,
         "text": text},
        {"type": "response.content_part.done", "item_id": item["id"], "output_index": 0, "content_index": 0,
         "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]  # fmt: skip
    return response, [{**e, "sequence_number": n} for n, e in enumerate(events)]


# ------------------------------------------------------------------------------------------------ server
def _newest_texts(body: dict[str, Any]) -> Iterator[str]:
    """The text of the newest message: a marker in the history must not fail later turns too."""
    history = body.get("messages") or body.get("input") or []
    newest = history[-1] if isinstance(history, list) and history else {}
    content = newest.get("content") if isinstance(newest, dict) else None
    if isinstance(content, str):
        yield content
    for part in content if isinstance(content, list) else []:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            yield part["text"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        key = hashlib.sha256(_canon(body).encode()).hexdigest()
        anthropic = self.path.rstrip("/").endswith("/messages")
        failure = self._failure(body, key, anthropic)
        if failure is not None:
            self._json(*failure)
            return
        if anthropic:
            reply, events = anthropic_reply(body, key)
        elif self.path.rstrip("/").endswith("/responses"):
            reply, events = responses_reply(body, key)
        elif self.path.rstrip("/").endswith("/chat/completions"):
            reply, events = chat_reply(body, key)
        else:
            self._json(404, {"error": {"message": f"no route {self.path}"}})
            return
        if body.get("stream"):
            self._stream(events, anthropic or "/responses" in self.path)
        else:
            self._json(200, reply)

    def _failure(self, body: dict[str, Any], key: str, anthropic: bool) -> tuple[int, dict[str, Any]] | None:
        texts = list(_newest_texts(body))
        if any("[fail-always]" in t for t in texts):
            if anthropic:
                return 400, {"type": "error", "error": {"type": "invalid_request_error", "message": "rejected"}}
            return 400, {"error": {"type": "invalid_request_error", "message": "rejected"}}
        if any("[fail-once]" in t for t in texts):
            with _lock:
                first = key not in _failed_once
                _failed_once.add(key)
            if first:
                if anthropic:
                    return 529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
                return 500, {"error": {"type": "server_error", "message": "try again"}}
        return None

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, events: list[dict[str, Any]], named: bool) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        lines = [(f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events]
        if not named:
            lines.append("data: [DONE]\n\n")
        for line in lines:
            chunk = line.encode()
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"fake-provider {self.address_string()} {format % args}\n")


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
