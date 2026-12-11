"""The LiteLLM plugin inside a real LiteLLM proxy, against a fake provider.

Two proxies serve the same conversations, each with its own fake provider: one with the plugin (two workers sharing
one ledger) and one without. The run checks that the plugin loads from the config line, records every call shape on
both sides, prices calls at LiteLLM's rates (custom pricing included), counts retries and failures, reaches the
expected verdicts, and never changes a response. It runs inside the container built by run.sh and writes its logs,
the ledger and the report to /out.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cachehop.ledger import Ledger
from cachehop.pricing import PriceTable
from cachehop.report import attribute_turns, render_text, summarize
from cachehop.tracker import session_key

OUT = Path(os.environ.get("OUT", "/out"))
HERE = Path(__file__).parent
PLUGIN, BASELINE = 4001, 4002
LEDGER = OUT / "cachehop.db"
SYSTEM = "You are a careful coding agent working in a repository. Read before you edit. " * 110
MARK = {"type": "ephemeral"}
VOLATILE = {"id", "created", "created_at", "system_fingerprint"}
MASTER_KEY = "sk-" + secrets.token_hex(24)  # LiteLLM refuses to start without one; this run's only, never stored

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        failures.append(what)


# ---------------------------------------------------------------------------------------------- conversations
@dataclass
class Conversation:
    name: str
    path: str
    requests: list[dict[str, Any]]
    verdicts: list[str]  # expected, turn by turn; "error" for a call the provider rejects
    statuses: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.statuses = self.statuses or [200] * len(self.requests)


def _user(i: int, extra: str = "") -> str:
    return f"Step {i}: run the tests and fix what fails in module_{i}.py. {extra}".strip()


def chat(
    turns: int,
    *,
    stream: bool = False,
    late_system_at: int | None = None,
    tool_change_at: int | None = None,
    note: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Chat Completions requests for a Claude model, marked the way Claude Code marks them."""
    history: list[dict[str, Any]] = []
    out = []
    for i in range(1, turns + 1):
        if late_system_at == i:
            history.append({"role": "system", "content": "Plan mode is on: propose before you edit."})
        history.append({"role": "user", "content": _user(i, (note or {}).get(i, ""))})
        messages = [m if m is not history[-1] else _marked_chat(m) for m in history]
        changed = tool_change_at is not None and i >= tool_change_at
        description = "Read a file from the repository." + (" Paths are relative." if changed else "")
        body: dict[str, Any] = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [{"role": "system", "content": [{"type": "text", "text": SYSTEM, "cache_control": MARK}]},
                         *messages],
            "tools": [{"type": "function", "function": {"name": "read_file", "description": description,
                       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
        }  # fmt: skip
        if stream:
            body |= {"stream": True, "stream_options": {"include_usage": True}}
        out.append(body)
        history.append({"role": "assistant", "content": f"Done with step {i}."})
    return out


def _marked_chat(message: dict[str, Any]) -> dict[str, Any]:
    return {"role": message["role"], "content": [{"type": "text", "text": message["content"], "cache_control": MARK}]}


def messages(turns: int, *, model: str = "claude-sonnet-5-5", stream_from: int | None = None) -> list[dict[str, Any]]:
    """Anthropic Messages requests, as Claude Code sends them."""
    history: list[dict[str, Any]] = []
    out = []
    for i in range(1, turns + 1):
        history.append({"role": "user", "content": _user(i)})
        last = {"role": "user", "content": [{"type": "text", "text": history[-1]["content"], "cache_control": MARK}]}
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 64,
            "system": [{"type": "text", "text": SYSTEM, "cache_control": MARK}],
            "messages": [*history[:-1], last],
        }
        if stream_from and i >= stream_from:
            body["stream"] = True
        out.append(body)
        history.append({"role": "assistant", "content": f"Done with step {i}."})
    return out


def responses(turns: int, *, stream_from: int | None = None) -> list[dict[str, Any]]:
    """OpenAI Responses requests, as Codex sends them."""
    history: list[dict[str, Any]] = []
    out = []
    for i in range(1, turns + 1):
        history.append({"role": "user", "content": _user(i)})
        body: dict[str, Any] = {"model": "gpt-5.1", "instructions": SYSTEM, "input": list(history)}
        if stream_from and i >= stream_from:
            body["stream"] = True
        out.append(body)
        history.append({"role": "assistant", "content": f"Done with step {i}."})
    return out


CONVERSATIONS = [
    Conversation("chat", "/v1/chat/completions", chat(4), ["first_turn", "hit", "hit", "hit"]),
    Conversation("chat-streamed", "/v1/chat/completions", chat(4, stream=True),
                 ["first_turn", "hit", "hit", "hit"]),
    Conversation("chat-late-system", "/v1/chat/completions", chat(4, late_system_at=3),
                 ["first_turn", "hit", "hit", "hit"]),
    Conversation("chat-tool-change", "/v1/chat/completions", chat(4, tool_change_at=3),
                 ["first_turn", "hit", "client_tools_changed", "hit"]),
    Conversation("messages", "/v1/messages", messages(4, stream_from=3), ["first_turn", "hit", "hit", "hit"]),
    Conversation("custom-priced", "/v1/messages", messages(2, model="custom-priced"),
                 ["first_turn", "hit"]),
    Conversation("responses", "/v1/responses", responses(4, stream_from=3),
                 ["first_turn", "hit", "hit", "hit"]),
    Conversation("retried", "/v1/chat/completions", chat(3, note={2: "[fail-once]"}),
                 ["first_turn", "hit", "hit"]),
    Conversation("rejected", "/v1/chat/completions", chat(2, note={2: "[fail-always]"}),
                 ["first_turn", "error"], [200, 400]),
]  # fmt: skip


# ---------------------------------------------------------------------------------------------- processes
def config(fake_port: int, *, plugin: bool) -> dict[str, Any]:
    base = {"api_base": f"http://127.0.0.1:{fake_port}", "api_key": "fake"}
    settings: dict[str, Any] = {"num_retries": 1, "request_timeout": 30}
    if plugin:
        settings["callbacks"] = "cachehop.litellm_plugin.handler"
    return {
        "model_list": [
            {"model_name": "claude-sonnet-5-5", "litellm_params": {"model": "anthropic/claude-sonnet-5-5", **base}},
            {"model_name": "gpt-5.1",
             "litellm_params": {"model": "openai/gpt-5.1", **base, "api_base": f"http://127.0.0.1:{fake_port}/v1"}},
            {"model_name": "custom-priced",
             "litellm_params": {"model": "anthropic/claude-sonnet-5-5", **base, "input_cost_per_token": 1e-5,
                                "output_cost_per_token": 5e-5, "cache_read_input_token_cost": 1e-6,
                                "cache_creation_input_token_cost": 1.25e-5}},
        ],
        "router_settings": {"num_retries": 1, "retry_after": 0},
        "litellm_settings": settings,
    }  # fmt: skip


def start(name: str, argv: list[str], env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
    log = (OUT / f"{name}.log").open("wb")
    return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})},
                            start_new_session=True)  # fmt: skip


def wait_until_up(port: int, path: str, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                if r.status < 500:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    raise SystemExit(f"nothing answered on port {port} within {timeout:.0f}s; see the logs in {OUT}")


def stop(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        os.killpg(process.pid, signal.SIGKILL)


@dataclass
class Answer:
    status: int
    body: bytes
    call_id: str


def send(port: int, path: str, body: dict[str, Any], session: str) -> Answer:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={
            "content-type": "application/json",
            "authorization": f"Bearer {MASTER_KEY}",
            "x-session-id": session,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as r:
            return Answer(r.status, r.read(), r.headers.get("x-litellm-call-id", ""))
    except urllib.error.HTTPError as e:
        return Answer(e.code, e.read(), e.headers.get("x-litellm-call-id", ""))


# ---------------------------------------------------------------------------------------------- comparison
def normalised(body: bytes) -> Any:
    """A response with the fields LiteLLM fills from the clock or a fresh uuid removed; a stream as its events."""
    text = body.decode("utf-8", "replace")
    try:
        return _strip(json.loads(text))
    except ValueError:
        events = []
        for line in text.splitlines():
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                events.append(_strip(json.loads(line[5:])))
            elif line.startswith("event:"):
                events.append(line)
        return events


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


# ---------------------------------------------------------------------------------------------- the run
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.unlink(missing_ok=True)
    env = {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_TELEMETRY": "False", "LITELLM_MASTER_KEY": MASTER_KEY}
    processes = [start(f"fake-{p}", [sys.executable, str(HERE / "fake_provider.py"), str(p)]) for p in (9101, 9102)]
    for name, port, fake, plugin, workers in (("litellm-plugin", PLUGIN, 9101, True, 2),
                                               ("litellm-baseline", BASELINE, 9102, False, 1)):  # fmt: skip
        path = OUT / f"{name}.yaml"
        path.write_text(json.dumps(config(fake, plugin=plugin), indent=2))  # JSON is YAML
        argv = ["litellm", "--config", str(path), "--port", str(port), "--num_workers", str(workers)]
        processes.append(start(name, argv, {**env, "CACHEHOP_DB": str(LEDGER)} if plugin else env))
    try:
        for port in (PLUGIN, BASELINE):
            wait_until_up(port, "/health/liveliness")
        return run()
    finally:
        for process in processes:
            stop(process)


def run() -> int:
    print("conversations through both proxies:")
    answers: dict[str, list[Answer]] = {}
    for conv in CONVERSATIONS:
        answers[conv.name] = []
        for n, body in enumerate(conv.requests):
            with_plugin = send(PLUGIN, conv.path, body, conv.name)
            without = send(BASELINE, conv.path, body, conv.name)
            answers[conv.name].append(with_plugin)
            same = with_plugin.status == without.status and normalised(with_plugin.body) == normalised(without.body)
            check(same, f"{conv.name} #{n + 1}: response unchanged by the plugin ({with_plugin.status})")
            check(with_plugin.status == conv.statuses[n], f"{conv.name} #{n + 1}: status {conv.statuses[n]}")
    time.sleep(3)  # the plugin writes on a background thread in each worker

    log = (OUT / "litellm-plugin.log").read_text(errors="replace")
    print("\nthe plugin inside LiteLLM:")
    check(f"cachehop: recording to {LEDGER}" in log, "loaded from the config line and said where it records")
    check("could not record" not in log, "recorded every call without an error")

    with Ledger(str(LEDGER)) as ledger:
        turns = ledger.turns()
    table = PriceTable.load()
    rows = attribute_turns([turns], table)
    by_session: dict[str, list[Any]] = {}
    for row in rows:
        by_session.setdefault(row.turn.session, []).append(row)
    db = sqlite3.connect(LEDGER)
    attempts = dict(db.execute("SELECT call_id, attempts FROM calls"))
    statuses = dict(db.execute("SELECT call_id, status FROM calls"))
    for conv in CONVERSATIONS:
        got = by_session.get(session_key("header", conv.name), [])
        causes = [r.verdict.cause if r.verdict.where != "error" else "error" for r in got]
        check(causes == conv.verdicts, f"{conv.name}: verdicts {causes}")
        ok = [r for r in got if r.verdict.where != "error"]
        check(all(r.turn.provider is not None for r in ok), f"{conv.name}: provider side recorded on every turn")
        check(all(r.turn.client.usage is not None for r in ok), f"{conv.name}: usage told to the client recorded")
        flags = sorted({f["flag"] for r in got for f in r.verdict.flags})
        if flags:
            print(f"  note  {conv.name}: usage flags {flags}")
    retried = answers["retried"][1].call_id
    check(attempts.get(retried) == 2, f"retried: two attempts counted (got {attempts.get(retried)})")
    rejected = answers["rejected"][1].call_id
    check(statuses.get(rejected) == 400, f"rejected: failure recorded with status 400 (got {statuses.get(rejected)})")

    priced = {r.turn.session: r.turn.price for r in rows if r.turn.price is not None}
    sonnet = priced.get(session_key("header", "chat"))
    check(sonnet is not None and (sonnet.input, sonnet.cache_read) == (2.0, 0.1),
          f"chat: priced at LiteLLM's rates for claude-sonnet-5-5 ({sonnet})")  # fmt: skip
    custom = priced.get(session_key("header", "custom-priced"))
    check(custom is not None and (custom.input, custom.cache_read) == (10.0, 1.0),
          f"custom-priced: priced at the config's custom rates ({custom})")  # fmt: skip

    report = render_text(summarize(rows, prices=table))
    (OUT / "report.txt").write_text(report + "\n")
    print("\n" + report)
    print(f"\n{len(failures)} check(s) failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
