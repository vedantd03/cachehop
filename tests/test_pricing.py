"""The price table: lookups, tiers, validity windows, overrides."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from cachehop.pricing import PriceTable, miss_cost


@pytest.fixture(scope="module")
def table() -> PriceTable:
    return PriceTable.load()


def _at(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()


def test_bundled_table_is_dated_and_sourced(table):
    assert table.checked == "2026-11-16"
    assert set(table.sources) == {"anthropic", "openai", "gemini"}
    assert all(p.source in table.sources for p in table.prices)
    assert all(p.cache_read < p.input for p in table.prices)


def test_longest_name_wins(table):
    sonnet = table.find("claude-sonnet-5-5")
    assert sonnet is not None and (sonnet.input, sonnet.cache_read) == (2.0, 0.10)
    assert table.find("claude-sonnet-5").cache_read == 0.20  # type: ignore[union-attr]
    assert table.find("claude-sonnet-4-5-20250929").input == 3.0  # type: ignore[union-attr]
    assert table.find("us.anthropic.claude-opus-4-1-20250805-v1:0").input == 15.0  # type: ignore[union-attr]
    assert table.find("gpt-6.1-sol").match == "gpt-6.1-sol"  # type: ignore[union-attr]
    assert table.find("gpt-5-mini").match == "gpt-5-mini"  # type: ignore[union-attr]


def test_prompt_size_tiers(table):
    assert table.find("claude-haiku-5-5", prompt_tokens=50_000).input == 0.10  # type: ignore[union-attr]
    assert table.find("claude-haiku-5-5", prompt_tokens=150_000).input == 0.50  # type: ignore[union-attr]
    assert table.find("gpt-6.1-sol", prompt_tokens=300_000).input == 4.0  # type: ignore[union-attr]


def test_validity_windows(table):
    assert table.find("gemini-3.8-flash", at=_at("2026-11-16")).input == 0.75  # type: ignore[union-attr]
    assert table.find("gemini-3.8-flash", at=_at("2027-01-02")).input == 1.50  # type: ignore[union-attr]


def test_unknown_models_and_kinds_get_no_price(table):
    assert table.find("fx-anthropic") is None
    assert table.find("qwen3.6-35b", kind="engine") is None
    assert table.find("claude-sonnet-5-5", kind="bedrock") is None
    assert table.find("claude-sonnet-5-5", kind="anthropic") is not None


def test_miss_cost(table):
    assert miss_cost(table.find("claude-sonnet-5-5"), 1_000_000) == pytest.approx(1.90)
    assert miss_cost(None, 1000) is None
    assert miss_cost(table.find("claude-sonnet-5-5"), None) is None


def test_override_file(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "checked": "2026-12-01",
                "models": [{"match": "my-model", "source": "anthropic", "input": 1, "cache_read": 0.1}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CACHEHOP_PRICES", str(path))
    table = PriceTable.load()
    assert table.checked == "2026-12-01" and table.find("my-model") is not None
    path.write_text(json.dumps({"schema": 2, "models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        PriceTable.load()


def test_names_match_whole_not_as_prefixes(table):
    assert table.find("gpt-4.1-nano") is None
    assert table.find("gpt-5-pro") is None
    assert table.find("claude-opus-4-10") is None
    assert table.find("gemini-2.5-flash-preview-05-20") is None
    assert table.find("claude-sonnet-4-5@20250929").match == "claude-sonnet-4-5"  # type: ignore[union-attr]
    assert table.find("openai/gpt-5.6-sol").match == "gpt-5.6-sol"  # type: ignore[union-attr]
    assert table.find("gpt-5.5-2026-01-02").match == "gpt-5.5"  # type: ignore[union-attr]
