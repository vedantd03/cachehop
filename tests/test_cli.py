"""The command line, the report and the demo."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime

import pytest

from cachehop import __version__
from cachehop.causes import CAUSES, FLAG_DESCRIPTIONS
from cachehop.cli import main
from cachehop.demo import SCENARIOS, demo_turns
from cachehop.importers import turns_from_records
from cachehop.ledger import Ledger
from cachehop.pricing import PriceTable
from cachehop.report import attribute_turns, render_text, summarize
from tests.builders import A1, U1, U2, anthropic_body, anthropic_usage, chat_body, make_turn


def run(capsys, *argv: str) -> tuple[int, str]:
    code = main(list(argv))
    return code, capsys.readouterr().out


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_python_dash_m_runs_the_command_line():
    done = subprocess.run([sys.executable, "-m", "cachehop", "--version"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    assert __version__ in done.stdout


def test_demo_names_every_scenario_cause():
    rows = attribute_turns([demo_turns()])
    causes = {(r.turn.id.split("#")[0], r.verdict.cause) for r in rows}
    assert ("healthy", "hit") in causes
    assert ("late-system", "gateway_moved_message") in causes
    assert ("dropped-markers", "gateway_dropped_markers") in causes
    assert ("tool-edit", "client_tools_changed") in causes
    flags = {f["flag"] for r in rows if r.turn.id.startswith("double-count") for f in r.verdict.flags}
    assert "double_count" in flags
    healthy = [r.verdict.where for r in rows if r.turn.id.startswith("healthy")]
    assert healthy == ["first"] + ["none"] * 5
    assert set(SCENARIOS) == {r.turn.id.split("#")[0] for r in rows}


def test_demo_text_and_json(capsys):
    code, out = run(capsys, "demo")
    assert code == 0
    assert "simulated" in out and "gateway_dropped_markers" in out and "what to do" in out
    code, out = run(capsys, "demo", "--json", "--turns")
    data = json.loads(out)
    assert data["turns"] == 30 and data["prices_checked"] == "2026-11-16"
    assert data["lost_usd"] > 0 and len(data["rows"]) == 30
    assert {g["key"][0] for g in data["by_gateway"]} == {"demo-gateway"}


def test_report_from_a_ledger(tmp_path, capsys, monkeypatch):
    path = tmp_path / "ledger.db"
    now = time.time()
    with Ledger(path) as ledger:  # the client marks its prompt; the gateway sends the provider no markers
        ledger.record(
            make_turn(
                1,
                anthropic_body([U1]),
                "anthropic",
                anthropic_body([U1], marks=False),
                t=now - 10,
                provider_usage=anthropic_usage(900),
            )
        )
        ledger.record(
            make_turn(
                2,
                anthropic_body([U1, A1, U2]),
                "anthropic",
                anthropic_body([U1, A1, U2], marks=False),
                provider_usage=anthropic_usage(930),
                t=now,
            )
        )
    code, out = run(capsys, "report", "--db", str(path), "--turns")
    assert code == 0 and "gateway_dropped_markers" in out and "anthropic -> anthropic" in out
    monkeypatch.setenv("CACHEHOP_DB", str(path))
    code, out = run(capsys, "report", "--since", "1h", "--json")
    assert json.loads(out)["turns"] == 2
    code, out = run(capsys, "report", "--since", "2000-01-01", "--session", "nobody")
    assert out.strip() == "no turns recorded"


def test_report_from_captures_and_pairs(tmp_path, capsys):
    records = [
        {
            "t": 0,
            "client": {"path": "/v1/chat/completions", "body": chat_body([U1])},
            "provider": {
                "path": "/v1/messages",
                "body": anthropic_body([U1]),
                "usage": {"input_tokens": 10, "cache_creation_input_tokens": 900},
            },
        },
        {
            "t": 5,
            "client": {"path": "/v1/chat/completions", "body": chat_body([U1, A1, U2])},
            "provider": {
                "path": "/v1/messages",
                "body": anthropic_body([U1, A1, U2]),
                "usage": {"input_tokens": 30, "cache_read_input_tokens": 900},
            },
        },
    ]
    capture = tmp_path / "capture.jsonl"
    capture.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    code, out = run(capsys, "report", "--capture", str(capture), "--gateway", "mine", "--json")
    data = json.loads(out)
    assert code == 0 and {tuple(g["key"]) for g in data["by_cause"]} == {("none", "hit"), ("first", "first_turn")}
    assert data["by_gateway"][0]["key"] == ["mine"]
    code, out = run(capsys, "report", "--capture", str(capture), "--since", "1970-01-01T00:00:03+00:00", "--json")
    assert json.loads(out)["turns"] == 1

    client = tmp_path / "client.jsonl"
    provider = tmp_path / "provider.jsonl"
    client.write_text("".join(json.dumps(r["client"] | {"t": r["t"]}) + "\n" for r in records), encoding="utf-8")
    provider.write_text("".join(json.dumps(r["provider"]) + "\n" for r in records), encoding="utf-8")
    code, out = run(capsys, "report", "--pair", str(client), str(provider))
    assert code == 0 and "hit" in out


def test_errors_are_reported_not_raised(tmp_path, capsys):
    assert main(["report", "--db", str(tmp_path / "missing.db")]) == 2
    assert main(["prune", "--older-than", "soon", "--db", str(tmp_path / "x.db")]) == 2
    assert "not an age" in capsys.readouterr().err


def test_prune(tmp_path, capsys):
    path = tmp_path / "ledger.db"
    with Ledger(path) as ledger:
        ledger.record(make_turn(1, chat_body([U1]), "chat", anthropic_body([U1]), t=0.0))
    code, out = run(capsys, "prune", "--db", str(path), "--older-than", "30d")
    assert code == 0 and "deleted 1" in out


def test_causes_and_prices(capsys):
    code, out = run(capsys, "causes")
    assert code == 0 and "gateway_moved_message" in out and "not_read (inferred)" in out
    data = json.loads(run(capsys, "causes", "--json")[1])
    assert any(c["cause"] == "lookback_exceeded" for c in data["causes"])
    code, out = run(capsys, "prices")
    assert code == 0 and "checked 2026-11-16" in out
    code, out = run(capsys, "prices", "claude-sonnet-5-5", "--json")
    assert json.loads(out)["claude-sonnet-5-5"]["input"] == 2.0
    code, out = run(capsys, "prices", "nonexistent-model")
    assert code == 1 and "unknown" in out
    assert json.loads(run(capsys, "prices", "--json")[1])["checked"] == "2026-11-16"


def test_empty_summary_renders():
    assert render_text(summarize([])) == "no turns recorded"


def test_causes_markdown_lists_every_cause_and_flag(capsys):
    code, out = run(capsys, "causes", "--markdown")
    assert code == 0
    assert all(f"`{name}`" in out for name in [*CAUSES, *FLAG_DESCRIPTIONS])


def test_since_filters_results_not_parents(tmp_path, capsys):
    """A turn inside the window keeps its verdict even when its parent is outside it."""
    records = [
        {"t": 0, "client": {"path": "/v1/messages", "body": anthropic_body([U1])},
         "provider": {"path": "/v1/messages", "body": anthropic_body([U1]),
                      "usage": {"input_tokens": 10, "cache_creation_input_tokens": 900}}},
        {"t": 100, "client": {"path": "/v1/messages", "body": anthropic_body([U1, A1, U2])},
         "provider": {"path": "/v1/messages", "body": anthropic_body([U1, A1, U2], marks=False),
                      "usage": {"input_tokens": 930}}},
    ]  # fmt: skip
    capture = tmp_path / "capture.jsonl"
    capture.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    code, out = run(capsys, "report", "--capture", str(capture), "--since", "1970-01-01T00:00:50+00:00", "--json")
    data = json.loads(out)
    assert code == 0 and data["turns"] == 1
    assert [g["key"] for g in data["by_cause"]] == [["gateway", "gateway_dropped_markers"]]


def test_price_lookup_uses_todays_price(capsys, monkeypatch):
    monkeypatch.setattr("cachehop.cli.time.time", lambda: datetime(2026, 12, 5, tzinfo=UTC).timestamp())
    code, out = run(capsys, "prices", "gemini-4-carbon", "--json")
    assert code == 0 and json.loads(out)["gemini-4-carbon"]["input"] == 4.0


def test_report_explains_a_missing_ledger(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CACHEHOP_DB", raising=False)
    assert main(["report"]) == 2
    err = capsys.readouterr().err
    assert "no ledger at cachehop.db" in err and "--db PATH" in err and "--capture FILE" in err


def test_report_explains_an_empty_ledger(tmp_path, capsys):
    path = tmp_path / "empty.db"
    Ledger(str(path)).close()
    assert main(["report", "--db", str(path)]) == 0
    captured = capsys.readouterr()
    assert "has no calls yet" in captured.err and "cachehop.litellm_plugin.handler" in captured.err
    assert captured.out.strip() == "no turns recorded"


def test_report_skips_unreadable_lines_and_says_so(tmp_path, capsys):
    path = tmp_path / "calls.jsonl"
    good = {"client": {"path": "/v1/messages", "body": anthropic_body([U1])}}
    path.write_text(json.dumps(good) + "\n" + "{broken\n" * 7, encoding="utf-8")
    assert main(["report", "--capture", str(path)]) == 0
    captured = capsys.readouterr()
    assert "1 turns in 1 session(s)" in captured.out
    assert "skipped 7 line(s)" in captured.err and f"{path} line 2: not valid JSON" in captured.err
    assert "... and 2 more" in captured.err


def test_since_explains_what_it_accepts(capsys):
    assert main(["report", "--capture", "unused.jsonl", "--since", "yesterday"]) == 2
    assert "not a time: 'yesterday'" in capsys.readouterr().err


def _miss(session: str, price: dict | None) -> list[dict]:
    """Two turns of one conversation: the second reads nothing it could have."""
    first, second = [U1], [U1, A1, U2]
    records = [
        {"t": 0, "session": session, "client": {"path": "/v1/messages", "body": anthropic_body(first)},
         "provider": {"path": "/v1/messages", "body": anthropic_body(first),
                      "usage": {"input_tokens": 10, "cache_creation_input_tokens": 900}}},
        {"t": 10, "session": session, "client": {"path": "/v1/messages", "body": anthropic_body(second)},
         "provider": {"path": "/v1/messages", "body": anthropic_body(second),
                      "usage": {"input_tokens": 930, "cache_read_input_tokens": 0}}},
    ]  # fmt: skip
    if price is not None:
        for record in records:
            record["price"] = price
    return records


def test_costs_use_the_gateway_price_and_fall_back_to_the_table():
    table = PriceTable.load()
    gateway_price = {"input": 10.0, "cache_read": 1.0}
    rows = attribute_turns([turns_from_records(_miss("a", gateway_price))], table)
    miss = rows[1]
    assert miss.priced_by == "gateway" and miss.verdict.lost_tokens
    assert miss.cost == pytest.approx(miss.verdict.lost_tokens * 9.0 / 1_000_000)
    assert "at the gateway's prices)" in render_text(summarize(rows, prices=table))

    rows += attribute_turns([turns_from_records(_miss("b", None))], table)
    assert rows[3].priced_by == "table"
    text = render_text(summarize(rows, prices=table))
    assert "at the gateway's prices, or list prices checked 2026-11-16 where it gave none" in text
    assert summarize(rows, prices=table)["priced_by"] == {"gateway": 1, "table": 1}
