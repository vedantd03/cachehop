"""SQLite ledger of observations: what each side of the gateway sent and was told, as hashes, sizes and counts.

Verdicts are not stored. They are computed when a report is made, by pairing the recorded turns of every worker
process, so a gateway that runs several workers is attributed as one, and an old ledger can be re-scored when the rules
improve.

Prompts are stored content-addressed: each distinct block once, and each run of up to 32 block ids once. A turn of a
long conversation shares almost all of its blocks and runs with the turn before it, so it adds little.

Nothing here stores prompt text, unless the ledger is opened with `store_bodies=True` for debugging.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from types import TracebackType
from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.pricing import Price
from cachehop.prompt import Block, Prompt, digest
from cachehop.usage import Usage

__all__ = ["SCHEMA_VERSION", "Ledger"]

SCHEMA_VERSION = 2  # 2: calls.price
_RUN_LENGTH = 32
_OPEN_PATIENCE = 30.0  # seconds to keep trying while other processes create or upgrade the same ledger
_CHUNK = 500  # ids per SELECT, well under SQLite's variable limit

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blocks (
  id INTEGER PRIMARY KEY,
  digest TEXT NOT NULL UNIQUE,
  section TEXT NOT NULL,
  role TEXT NOT NULL,
  raw TEXT NOT NULL,
  canon TEXT NOT NULL,
  masked TEXT NOT NULL,
  volmask TEXT NOT NULL,
  size INTEGER NOT NULL,
  marked INTEGER NOT NULL,
  ttl TEXT,
  src INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY,
  digest TEXT NOT NULL UNIQUE,
  block_ids TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calls (
  call_id TEXT PRIMARY KEY,
  t REAL,
  session TEXT,
  gateway TEXT,
  provider_kind TEXT,
  client_prompt TEXT,
  provider_prompt TEXT,
  provider_usage TEXT,
  client_usage TEXT,
  status INTEGER,
  error TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  recorded_at REAL NOT NULL,
  price TEXT
);
CREATE INDEX IF NOT EXISTS calls_by_time ON calls (t);
CREATE TABLE IF NOT EXISTS bodies (
  call_id TEXT NOT NULL,
  side TEXT NOT NULL,
  body TEXT NOT NULL,
  PRIMARY KEY (call_id, side)
);
"""

_PROMPT_FIELDS = tuple(f.name for f in dataclasses.fields(Prompt) if f.name != "blocks")
_BLOCK_COLUMNS = ("section", "role", "raw", "canon", "masked", "volmask", "size", "marked", "ttl", "src")
_INSERT_BLOCK = (
    f"INSERT OR IGNORE INTO blocks (digest, {', '.join(_BLOCK_COLUMNS)}) "
    f"VALUES (?, {', '.join('?' * len(_BLOCK_COLUMNS))})"
)


class Ledger:
    """A ledger file shared by every process that records into it."""

    def __init__(self, path: str | os.PathLike[str], *, store_bodies: bool = False) -> None:
        self.path = os.fspath(path)
        self.store_bodies = store_bodies
        if self.path != ":memory:" and not os.path.exists(self.path):
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))  # observations are private by default
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=10.0)
        deadline = time.monotonic() + _OPEN_PATIENCE
        while True:
            try:
                self._prepare()
                break
            except sqlite3.OperationalError as e:
                # Several gateway workers start at once and open the same new file: switching it to WAL and creating
                # the tables need it to themselves, and SQLite can refuse without waiting. Every step is idempotent.
                if ("locked" not in str(e) and "busy" not in str(e)) or time.monotonic() > deadline:
                    self._db.close()
                    raise
                time.sleep(0.05)

    def _prepare(self) -> None:
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._upgrade()
        self._db.execute("INSERT OR REPLACE INTO meta VALUES ('schema', ?)", (str(SCHEMA_VERSION),))

    def _upgrade(self) -> None:
        """Bring a ledger from an earlier version up to this one, in place."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(calls)")}
        if "price" not in columns:
            with contextlib.suppress(sqlite3.OperationalError):  # another worker added it first
                self._db.execute("ALTER TABLE calls ADD COLUMN price TEXT")

    # ------------------------------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    # ------------------------------------------------------------------------------------------ writes
    def record(self, turn: Turn, *, attempts: int = 1) -> None:
        """Record a turn's observations. Client usage already recorded for this call is kept unless the turn has its
        own, and a failed attempt never replaces a recorded success."""
        with self._lock, _Transaction(self._db) as cur:
            client_prompt = _encode_prompt(cur, turn.client.prompt)
            provider_prompt = _encode_prompt(cur, turn.provider.prompt) if turn.provider else None
            provider_usage = _encode_usage(turn.provider.usage) if turn.provider else None
            cur.execute(
                """
                INSERT INTO calls (call_id, t, session, gateway, provider_kind, client_prompt, provider_prompt,
                                   provider_usage, client_usage, status, error, attempts, recorded_at, price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (call_id) DO UPDATE SET
                  t = excluded.t, session = excluded.session, gateway = excluded.gateway,
                  provider_kind = excluded.provider_kind, client_prompt = excluded.client_prompt,
                  provider_prompt = excluded.provider_prompt, provider_usage = excluded.provider_usage,
                  client_usage = COALESCE(excluded.client_usage, calls.client_usage),
                  status = excluded.status, error = excluded.error,
                  attempts = MAX(calls.attempts, excluded.attempts), recorded_at = excluded.recorded_at,
                  price = COALESCE(excluded.price, calls.price)
                WHERE NOT (COALESCE(calls.status, 0) BETWEEN 200 AND 399
                           AND COALESCE(excluded.status, 0) NOT BETWEEN 200 AND 399)
                """,
                (
                    turn.id,
                    turn.t,
                    turn.session,
                    turn.gateway,
                    turn.provider_kind,
                    client_prompt,
                    provider_prompt,
                    provider_usage,
                    _encode_usage(turn.client.usage),
                    turn.status,
                    turn.error,
                    attempts,
                    time.time(),
                    _encode_price(turn.price),
                ),
            )

    def record_client_usage(self, call_id: str, usage: Usage | None) -> None:
        """Record the usage the client was sent. It may arrive before or after the rest of the call."""
        if usage is None:
            return
        with self._lock, _Transaction(self._db) as cur:
            cur.execute(
                """
                INSERT INTO calls (call_id, client_usage, recorded_at) VALUES (?, ?, ?)
                ON CONFLICT (call_id) DO UPDATE SET client_usage = excluded.client_usage
                """,
                (call_id, _encode_usage(usage), time.time()),
            )

    def record_bodies(self, call_id: str, bodies: dict[str, Any]) -> None:
        """Debugging only: keep the raw request bodies. Does nothing unless the ledger was opened with
        store_bodies=True."""
        if not self.store_bodies:
            return
        with self._lock, _Transaction(self._db) as cur:
            cur.executemany(
                "INSERT OR REPLACE INTO bodies (call_id, side, body) VALUES (?, ?, ?)",
                [(call_id, side, json.dumps(body, default=str)) for side, body in bodies.items() if body is not None],
            )

    def prune(self, before: float) -> int:
        """Delete calls recorded before `before` (unix seconds) and the blocks no other call uses. Returns the number of
        calls deleted."""
        with self._lock, _Transaction(self._db) as cur:
            # a row holding only a client's usage has no start time, so its recording time stands in
            old = "COALESCE(t, recorded_at) < ?"
            cur.execute(f"DELETE FROM bodies WHERE call_id IN (SELECT call_id FROM calls WHERE {old})", (before,))
            deleted = cur.execute(f"DELETE FROM calls WHERE {old}", (before,)).rowcount
            used_runs: set[int] = set()
            for (encoded,) in cur.execute(
                "SELECT client_prompt FROM calls UNION ALL SELECT provider_prompt FROM calls"
            ):
                if encoded:
                    used_runs.update(json.loads(encoded)["runs"])
            used_blocks: set[int] = set()
            stale_runs = []
            for run_id, block_ids in cur.execute("SELECT id, block_ids FROM runs").fetchall():
                if run_id in used_runs:
                    used_blocks.update(_ids(block_ids))
                else:
                    stale_runs.append((run_id,))
            cur.executemany("DELETE FROM runs WHERE id = ?", stale_runs)
            all_blocks = [row[0] for row in cur.execute("SELECT id FROM blocks")]
            cur.executemany("DELETE FROM blocks WHERE id = ?", [(b,) for b in all_blocks if b not in used_blocks])
        return deleted

    # ------------------------------------------------------------------------------------------ reads
    def turns(self, *, since: float | None = None, session: str | None = None) -> list[Turn]:
        """Every complete turn, oldest first. `session` is a stored session key or the raw session id.

        Turns before `since` are left out, and with them the parents of some later turns: to report on a time window,
        attribute every turn and filter the results, as `cachehop report --since` does."""
        query = (
            "SELECT call_id, t, session, gateway, provider_kind, client_prompt, provider_prompt, provider_usage, "
            "client_usage, status, error, price FROM calls WHERE client_prompt IS NOT NULL"
        )
        args: list[Any] = []
        if since is not None:
            query += " AND t >= ?"
            args.append(since)
        if session:
            query += " AND (session = ? OR session LIKE ?)"
            args.extend([session, f"%:{digest(session)[:12]}"])
        query += " ORDER BY t, rowid"
        with self._lock:
            rows = self._db.execute(query, args).fetchall()
            loader = _PromptLoader(self._db)
            return [_turn_from_row(row, loader) for row in rows]

    def stats(self) -> dict[str, int]:
        with self._lock:
            calls = self._db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            incomplete = self._db.execute("SELECT COUNT(*) FROM calls WHERE client_prompt IS NULL").fetchone()[0]
            blocks = self._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
        return {"calls": calls, "incomplete": incomplete, "blocks": blocks}


# ---------------------------------------------------------------------------------------------- encoding
class _Transaction:
    """BEGIN IMMEDIATE ... COMMIT, so concurrent writers from other processes queue instead of failing."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    def __enter__(self) -> sqlite3.Cursor:
        self._db.execute("BEGIN IMMEDIATE")
        return self._db.cursor()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._db.execute("ROLLBACK" if exc_type else "COMMIT")


def _block_digest(b: Block) -> str:
    return digest("|".join(str(getattr(b, c)) for c in _BLOCK_COLUMNS))


def _encode_prompt(cur: sqlite3.Cursor, prompt: Prompt) -> str:
    digests = [_block_digest(b) for b in prompt.blocks]
    unique = dict(zip(digests, prompt.blocks, strict=True))
    cur.executemany(_INSERT_BLOCK, [(d, *(getattr(b, c) for c in _BLOCK_COLUMNS)) for d, b in unique.items()])
    block_ids = _lookup(cur, "blocks", list(unique))
    ids = [block_ids[d] for d in digests]
    runs = [",".join(map(str, ids[i : i + _RUN_LENGTH])) for i in range(0, len(ids), _RUN_LENGTH)]
    run_digests = [digest(r) for r in runs]
    cur.executemany("INSERT OR IGNORE INTO runs (digest, block_ids) VALUES (?, ?)", zip(run_digests, runs, strict=True))
    run_ids = _lookup(cur, "runs", run_digests)
    record = {f: getattr(prompt, f) for f in _PROMPT_FIELDS}
    record["runs"] = [run_ids[d] for d in run_digests]
    return json.dumps(record, separators=(",", ":"))


def _lookup(cur: sqlite3.Cursor, table: str, digests: Sequence[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for i in range(0, len(digests), _CHUNK):
        chunk = list(dict.fromkeys(digests[i : i + _CHUNK]))
        marks = ", ".join("?" * len(chunk))
        found.update({d: n for n, d in cur.execute(f"SELECT id, digest FROM {table} WHERE digest IN ({marks})", chunk)})
    return found


def _encode_usage(usage: Usage | None) -> str | None:
    return None if usage is None else json.dumps(dataclasses.asdict(usage), separators=(",", ":"))


def _decode_usage(encoded: str | None) -> Usage | None:
    return None if not encoded else Usage(**json.loads(encoded))


def _encode_price(price: Price | None) -> str | None:
    if price is None:
        return None
    return json.dumps({"match": price.match, "input": price.input, "cache_read": price.cache_read,
                       "cache_write": price.cache_write}, separators=(",", ":"))  # fmt: skip


def _decode_price(encoded: str | None) -> Price | None:
    if not encoded:
        return None
    data = json.loads(encoded)
    return Price(data["match"], "gateway", data["input"], data["cache_read"], data.get("cache_write") or {})


def _ids(text: str) -> Iterator[int]:
    return (int(x) for x in text.split(",") if x)


class _PromptLoader:
    """Rebuilds prompts from their runs, fetching each run and block once per read."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        self._runs: dict[int, list[int]] = {}
        self._blocks: dict[int, Block] = {}

    def load(self, encoded: str) -> Prompt:
        record = json.loads(encoded)
        run_ids: list[int] = record.pop("runs")
        self._fetch_runs(run_ids)
        block_ids = [b for r in run_ids for b in self._runs[r]]
        self._fetch_blocks(block_ids)
        return Prompt(blocks=[self._blocks[b] for b in block_ids], **record)

    def _fetch_runs(self, run_ids: Iterable[int]) -> None:
        missing = [r for r in dict.fromkeys(run_ids) if r not in self._runs]
        for i in range(0, len(missing), _CHUNK):
            chunk = missing[i : i + _CHUNK]
            rows = self._db.execute(
                f"SELECT id, block_ids FROM runs WHERE id IN ({', '.join('?' * len(chunk))})", chunk
            )
            self._runs.update({run_id: list(_ids(block_ids)) for run_id, block_ids in rows})

    def _fetch_blocks(self, block_ids: Iterable[int]) -> None:
        missing = [b for b in dict.fromkeys(block_ids) if b not in self._blocks]
        columns = ", ".join(_BLOCK_COLUMNS)
        for i in range(0, len(missing), _CHUNK):
            chunk = missing[i : i + _CHUNK]
            marks = ", ".join("?" * len(chunk))
            for row in self._db.execute(f"SELECT id, {columns} FROM blocks WHERE id IN ({marks})", chunk):
                values = dict(zip(_BLOCK_COLUMNS, row[1:], strict=True))
                values["marked"] = bool(values["marked"])
                self._blocks[row[0]] = Block(**values)


def _turn_from_row(row: tuple[Any, ...], loader: _PromptLoader) -> Turn:
    (call_id, t, session, gateway, kind, client_prompt, provider_prompt, provider_usage, client_usage, status, error,
     price) = row  # fmt: skip
    provider = Side(loader.load(provider_prompt), _decode_usage(provider_usage)) if provider_prompt else None
    return Turn(
        id=call_id,
        t=t,
        client=Side(loader.load(client_prompt), _decode_usage(client_usage)),
        provider=provider,
        provider_kind=kind or "",
        gateway=gateway or "",
        session=session or "default",
        status=status,
        error=error or "",
        price=_decode_price(price),
    )
