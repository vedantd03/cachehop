"""The command line, the report and the demo."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cachehop import __version__
from cachehop.cli import main
from cachehop.demo import SCENARIOS, demo_turns
from cachehop.ledger import Ledger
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


def test_causes_doc_is_current(capsys):
    """docs/CAUSES.md is generated from the catalogue; regenerate it with `cachehop causes --markdown`."""
    code, out = run(capsys, "causes", "--markdown")
    assert code == 0
    assert out == (Path(__file__).parent.parent / "docs" / "CAUSES.md").read_text(encoding="utf-8")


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
