"""The observation ledger: round trips, content-addressed storage, several writer processes, pruning."""

from __future__ import annotations

import multiprocessing
import os
import sqlite3
import stat
import sys
import time
from typing import Any

import pytest

from cachehop.attribute import Turn
from cachehop.ledger import SCHEMA_VERSION, Ledger
from cachehop.pricing import Price
from cachehop.tracker import Tracker
from cachehop.usage import parse_usage
from tests.builders import A1, U1, anthropic_body, anthropic_usage, chat_body, make_turn


def _conversation(name: str, turns: int, start: float = 0.0) -> list[Turn]:
    """A growing conversation whose every turn after the first is a cache hit."""
    messages = [{"role": "user", "content": f"task {name}"}]
    out = []
    for i in range(turns):
        body = anthropic_body(list(messages))
        usage = anthropic_usage(10, 0, 900) if i == 0 else anthropic_usage(30, 900 + 20 * (i - 1), 20)
        turn = make_turn(i, chat_body(list(messages)), "chat", body, provider_usage=usage, t=start + i, session=name)
        turn.id = f"{name}-{i}"
        out.append(turn)
        messages += [A1, {"role": "user", "content": f"step {i}"}]
    return out


def test_round_trip_keeps_prompts_usage_and_verdicts(tmp_path):
    turns = _conversation("a", 4)
    direct = [Tracker().add(t) for t in [*turns[:1]]]
    with Ledger(tmp_path / "ledger.db") as ledger:
        for turn in turns:
            ledger.record(turn)
        loaded = ledger.turns()
    assert [t.id for t in loaded] == [t.id for t in turns]
    for original, back in zip(turns, loaded, strict=True):
        assert back.client.prompt == original.client.prompt
        assert back.provider is not None and original.provider is not None
        assert back.provider.prompt == original.provider.prompt
        assert back.provider.usage == original.provider.usage
        assert (back.session, back.provider_kind) == (original.session, original.provider_kind)
    tracker = Tracker()
    verdicts = [tracker.add(t) for t in loaded]
    assert verdicts[0].cause == direct[0].cause == "first_turn"
    assert [v.cause for v in verdicts[1:]] == ["hit"] * 3


def test_client_usage_in_either_order(tmp_path):
    turn = _conversation("a", 1)[0]
    client_usage = parse_usage("chat", {"prompt_tokens": 910, "prompt_tokens_details": {"cached_tokens": 0}})
    with Ledger(tmp_path / "ledger.db") as ledger:
        ledger.record_client_usage("early", client_usage)
        assert ledger.turns() == []  # nothing complete yet
        turn.id = "early"
        ledger.record(turn)
        assert ledger.turns()[0].client.usage == client_usage
        turn.id = "late"
        ledger.record(turn)
        ledger.record_client_usage("late", client_usage)
        ledger.record_client_usage("late", None)
        assert ledger.turns()[1].client.usage == client_usage
        assert ledger.stats() == {"calls": 2, "incomplete": 0, "blocks": ledger.stats()["blocks"]}


def test_shared_prefixes_are_stored_once(tmp_path):
    turns = _conversation("a", 6)
    with Ledger(tmp_path / "ledger.db") as ledger:
        ledger.record(turns[0])
        first = ledger.stats()["blocks"]
        for turn in turns[1:]:
            ledger.record(turn)
        final = ledger.stats()["blocks"]
    # each later turn adds its two new messages on each side, not a copy of the whole prompt
    assert final - first <= 5 * 2 * 2 + 2


def test_session_filter_accepts_raw_id(tmp_path):
    turn = make_turn(1, chat_body([U1], user="alice"), "chat", anthropic_body([U1]), provider_usage=anthropic_usage(9))
    from cachehop.tracker import session_of

    turn.session = session_of({"user": "alice"})
    with Ledger(tmp_path / "ledger.db") as ledger:
        ledger.record(turn)
        assert len(ledger.turns(session="alice")) == 1
        assert len(ledger.turns(session=turn.session)) == 1
        assert ledger.turns(session="bob") == []
        assert len(ledger.turns(since=0.5)) == 1
        assert ledger.turns(since=2.0) == []


def test_ledger_file_is_private_and_bodies_are_off_by_default(tmp_path):
    path = tmp_path / "ledger.db"
    with Ledger(path) as ledger:
        ledger.record_bodies("x", {"client": {"secret": "prompt text"}})
        count = ledger._db.execute("SELECT COUNT(*) FROM bodies").fetchone()[0]
    assert count == 0
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    with Ledger(path, store_bodies=True) as ledger:
        ledger.record_bodies("x", {"client": {"debug": True}, "provider": None})
        assert ledger._db.execute("SELECT COUNT(*) FROM bodies").fetchone()[0] == 1


def test_prune_removes_old_calls_and_orphaned_blocks(tmp_path):
    old, new = _conversation("old", 2, start=0.0), _conversation("new", 2, start=100.0)
    with Ledger(tmp_path / "ledger.db") as ledger:
        for turn in old + new:
            ledger.record(turn)
        before = ledger.stats()["blocks"]
        assert ledger.prune(before=50.0) == 2
        assert [t.id for t in ledger.turns()] == ["new-0", "new-1"]
        assert ledger.stats()["blocks"] < before
        tracker = Tracker()
        assert [tracker.add(t).cause for t in ledger.turns()] == ["first_turn", "hit"]


def _write(path: str, turns: list[Turn], start: Any = None) -> None:
    if start is not None:
        start.wait()
    with Ledger(path) as ledger:
        for turn in turns:
            ledger.record(turn)


@pytest.mark.skipif(sys.platform == "win32", reason="spawned workers are slow to start on Windows CI")
def test_workers_starting_together_can_all_create_the_ledger(tmp_path):
    """Gateway workers start at once and open the same new file; without retries about half of them failed."""
    path = str(tmp_path / "ledger.db")
    context = multiprocessing.get_context("spawn")
    start = context.Barrier(8)
    workers = [context.Process(target=_write, args=(path, _conversation(f"w{i}", 1), start)) for i in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
    assert [w.exitcode for w in workers] == [0] * 8
    with Ledger(path) as ledger:
        assert len(ledger.turns()) == 8


@pytest.mark.skipif(sys.platform == "win32", reason="spawned workers are slow to start on Windows CI")
def test_turns_from_several_worker_processes_pair_at_report_time(tmp_path):
    """With several gateway workers, each turn of a conversation can land in another process."""
    path = str(tmp_path / "ledger.db")
    Ledger(path).close()
    conversations = [_conversation(name, 5) for name in "abcd"]
    # worker w records turn i of every conversation where i % 4 == w, so no conversation stays in one process
    shards: list[list[Turn]] = [[] for _ in range(4)]
    for turns in conversations:
        for i, turn in enumerate(turns):
            shards[i % 4].append(turn)
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_write, args=(path, shard)) for shard in shards]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
        assert worker.exitcode == 0
    with Ledger(path) as ledger:
        loaded = ledger.turns()
    assert len(loaded) == 20
    tracker = Tracker()
    causes = [tracker.add(t).cause for t in loaded]
    assert causes.count("first_turn") == 4
    assert causes.count("hit") == 16


def test_prune_removes_rows_that_only_hold_client_usage(tmp_path):
    with Ledger(tmp_path / "ledger.db") as ledger:
        ledger.record_client_usage("orphan", parse_usage("chat", {"prompt_tokens": 5}))
        assert ledger.prune(before=time.time() + 1) == 1
        assert ledger.stats()["calls"] == 0


def test_the_gateway_price_round_trips(tmp_path):
    turn = _conversation("priced", 1)[0]
    turn.price = Price("claude-sonnet-5-5", "gateway", 3.0, 0.3, {"5m": 3.75})
    with Ledger(str(tmp_path / "ledger.db")) as ledger:
        ledger.record(turn)
        assert ledger.turns()[0].price == turn.price


def test_a_ledger_from_before_prices_is_upgraded_in_place(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema', '1');
        CREATE TABLE calls (call_id TEXT PRIMARY KEY, t REAL, session TEXT, gateway TEXT, provider_kind TEXT,
          client_prompt TEXT, provider_prompt TEXT, provider_usage TEXT, client_usage TEXT, status INTEGER,
          error TEXT, attempts INTEGER NOT NULL DEFAULT 0, recorded_at REAL NOT NULL);
        """
    )
    db.close()
    turn = _conversation("upgraded", 1)[0]
    turn.price = Price("claude-sonnet-5-5", "gateway", 3.0, 0.3)
    with Ledger(str(path)) as ledger:
        ledger.record(turn)
        assert ledger.turns()[0].price == turn.price
        assert ledger._db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()[0] == str(SCHEMA_VERSION)
    with Ledger(str(path)) as again:  # opening it again changes nothing
        assert again.turns()[0].price == turn.price
