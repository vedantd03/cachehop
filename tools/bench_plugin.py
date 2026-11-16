"""Time what the LiteLLM plugin adds to a request, at two prompt sizes, without LiteLLM.

    python tools/bench_plugin.py [--rounds 200] [--json OUT.json]

Each round is one turn of a growing coding-agent conversation (a new one every 10 turns), driven through the
plugin's hooks with LiteLLM-shaped kwargs and recorded into a fresh ledger. Three costs are timed separately:

- pre-call: log_pre_api_call, which runs in the request path, before the provider is called. This is the latency the
  plugin adds to a request.
- logging: the success callback (parse both sides, write the ledger). LiteLLM runs it after the response, as a
  background task, so it costs CPU and event-loop time but does not delay the response.
- per chunk: the streaming hook's work for each chunk it passes through.

LiteLLM's own cost of invoking callbacks is not included; measuring that needs LiteLLM, run isolated (docs/ROADMAP.md).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

from cachehop import __version__
from cachehop.litellm_plugin import CachehopCallback

SIZES = {"2k": 2_000, "100k": 100_000}
_SYSTEM = "You are a coding agent working in a repository. Keep changes minimal and explain them. " * 20  # ~420 tokens


def conversation(tokens: int, turn: int) -> list[dict[str, Any]]:
    """Turn `turn` of a series of 10-turn conversations whose prompts average about `tokens` tokens."""
    filler = "The test output shows one failing assertion in the parser; reading the module next. " * 6  # ~130 tokens
    number, step = divmod(turn, 10)
    exchanges = max(1, round((tokens - 420) / 280 - 4.5)) + step  # one exchange (~280 tokens) more per turn
    messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM}]
    messages.append({"role": "user", "content": f"Task {number}: fix the failing parser test."})
    for i in range(exchanges):
        messages.append({"role": "user", "content": f"step {i}: {filler}"})
        messages.append({"role": "assistant", "content": f"done {i}: {filler}"})
    messages.append({"role": "user", "content": "continue"})
    return messages


def anthropic(messages: list[dict[str, Any]]) -> dict[str, Any]:
    system = [{"type": "text", "text": messages[0]["content"], "cache_control": {"type": "ephemeral"}}]
    rest = [{"role": m["role"], "content": m["content"]} for m in messages[1:]]
    rest[-1]["content"] = [{"type": "text", "text": "continue", "cache_control": {"type": "ephemeral"}}]
    return {"model": "claude-sonnet-5-5", "max_tokens": 1024, "system": system, "messages": rest}


def bench(tokens: int, rounds: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        plugin = CachehopCallback(os.path.join(tmp, "ledger.db"), gateway="bench")
        pre, logging, sizes = [], [], []
        for turn in range(rounds):
            messages = conversation(tokens, turn)
            client = {"model": "claude-sonnet-5-5", "messages": messages}
            provider = anthropic(messages)
            sizes.append(len(json.dumps(provider)) // 4)
            kwargs = {
                "litellm_call_id": f"call-{turn}",
                "call_type": "acompletion",
                "custom_llm_provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "litellm_params": {"proxy_server_request": {"body": client, "url": "/v1/chat/completions"}},
                "additional_args": {"complete_input_dict": provider, "api_base": "https://provider/v1/messages"},
                "original_response": json.dumps({"usage": {"input_tokens": 10, "cache_read_input_tokens": sizes[-1]}}),
            }
            start = time.perf_counter()
            plugin.log_pre_api_call("claude-sonnet-5-5", messages, kwargs)
            pre.append(time.perf_counter() - start)
            start = time.perf_counter()
            asyncio.run(plugin.async_log_success_event(kwargs, None, datetime.now(UTC), None))
            logging.append(time.perf_counter() - start)
        chunk = _per_chunk(plugin)
        plugin.ledger.close()
    return {
        "prompt_tokens": int(statistics.median(sizes)),
        "rounds": rounds,
        "pre_call_ms": _summary(pre),
        "logging_ms": _summary(logging),
        "per_chunk_us": round(chunk * 1e6, 2),
    }


def _per_chunk(plugin: CachehopCallback, n: int = 20_000) -> float:
    event = b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello world"}}\n\n'

    async def stream() -> Any:
        for _ in range(n):
            yield event

    async def drain() -> None:
        async for _ in plugin.async_post_call_streaming_iterator_hook(None, stream(), {"litellm_call_id": "s"}):
            pass

    async def baseline() -> None:
        async for _ in stream():
            pass

    start = time.perf_counter()
    asyncio.run(baseline())
    plain = time.perf_counter() - start
    start = time.perf_counter()
    asyncio.run(drain())
    return max(0.0, (time.perf_counter() - start - plain) / n)


def _summary(seconds: list[float]) -> dict[str, float]:
    ms = sorted(s * 1000 for s in seconds)
    return {
        "median": round(statistics.median(ms), 3),
        "p95": round(ms[int(0.95 * (len(ms) - 1))], 3),
        "max": round(ms[-1], 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=200, help="turns per size (the 100k size uses a tenth)")
    parser.add_argument("--json", metavar="OUT", help="also write the results as JSON")
    args = parser.parse_args(argv)
    results = {
        "cachehop": __version__,
        "date": datetime.now(UTC).date().isoformat(),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "sizes": {name: bench(tokens, args.rounds if tokens < 50_000 else max(10, args.rounds // 10))
                  for name, tokens in SIZES.items()},
    }  # fmt: skip
    print(f"cachehop {results['cachehop']}, Python {results['python']}, {results['machine']}, {results['date']}")
    print(f"{'size':>6} {'prompt tokens':>14} {'pre-call median / p95 (ms)':>28} {'logging median / p95 (ms)':>27} "
          f"{'per chunk (us)':>15}")  # fmt: skip
    for name, r in results["sizes"].items():
        pre, log = r["pre_call_ms"], r["logging_ms"]
        print(f"{name:>6} {r['prompt_tokens']:>14,} {pre['median']:>17.3f} / {pre['p95']:<8.3f} "
              f"{log['median']:>16.3f} / {log['p95']:<8.3f} {r['per_chunk_us']:>15.2f}")  # fmt: skip
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
