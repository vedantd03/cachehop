"""Known answers from traffic recorded through nine builds of seven gateways (November 2026).

Every fixture is replayed and checked turn by turn against tests/fixtures/known_answers.json. Each finding is then
asserted by name on the runs that showed it, so a change that loses one fails here with the finding's name.

Each runs/*.jsonl.gz holds one run as capture records, one turn per line; corpus.json holds the invented long texts the
records reference as «SYS1», «CALC» and so on. Runs named live__… went to real providers and carry their token counts;
the others went to a fake provider whose usage is marked simulated_usage. The request bodies are an invented
coding-agent conversation as each gateway transformed it; model output, provider ids, headers, URLs and error messages
were removed. When a rule change alters a verdict on purpose, edit its lines in known_answers.json.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from cachehop.attribute import Verdict
from cachehop.causes import CAUSES
from cachehop.importers import turns_from_records
from cachehop.tracker import Tracker

FIXTURES = Path(__file__).parent / "fixtures"
ANSWERS: dict[str, Any] = json.loads((FIXTURES / "known_answers.json").read_text(encoding="utf-8"))

# finding -> fixtures in which it must appear (cause on some turn, or integrity flag on some turn)
FINDINGS: dict[str, list[str]] = {
    "gateway_dropped_markers": [
        "agentgateway-1.7.0__chat2anthropic__convo-plain__n",
        "ccr-3.1.3__chat2anthropic__convo-plain__n",
        "new-api-1.0.0-rc.50__chat2anthropic__convo-plain__n",
        "live__agentgateway-1.7.0__L07_chat2claude_markers__convo-plain__n",
        "live__ccr-3.1.3__L08_chat2claude_markers__convo-plain__n",
    ],
    "gateway_moved_message": [
        "litellm-1.109.1__chat2gemini__convo-latesys__n",
        "litellm-1.109.1__resp2gemini__convo-latesys__n",
        "litellm-1.102.1__chat2anthropic__convo-latesys__n",
        "litellm-1.102.1__chat2bedrock__convo-latesys__n",
        "litellm-1.102.1__chat2bedrockconv__convo-latesys__n",
        "litellm-1.102.1__chat2gemini__convo-latesys__n",
        "litellm-1.102.1__ant2bedrockconv__convo-latesys__n",
        "litellm-1.102.1__ant2gemini__convo-latesys__n",
        "portkey-1.15.2__chat2anthropic__convo-latesys__n",
        "portkey-1.15.2__chat2bedrock__convo-latesys__n",
        "agentgateway-1.7.0__chat2gemini__convo-latesys__n",
        "ccr-3.1.3__chat2gemini__convo-latesys__n",
        "new-api-1.0.0-rc.50__chat2gemini__convo-latesys__n",
        "ccr-3.1.3__chat2openai__convo-latesys__n",
        "ccr-3.1.3__resp2vllm__convo-latesys__n",
        "live__litellm-1.102.1__L09a_chat2claude_latesys__convo-latesys__n",
        "live__agentgateway-1.7.0__L32_chat2gemini_latesys__convo-latesys__n",
    ],
    "gateway_moved_markers": ["live__litellm-1.102.1__L09a_chat2claude_latesys__convo-latesys__n"],
    "gateway_regenerated_ids": [
        "bifrost-2.5.1__ant2openai__convo-plain__n",
        "agentgateway-1.7.0__ant2openai__convo-plain__n",
    ],
    "gateway_rerendered_message": [
        "ccr-3.1.3__chat2gemini__convo-plain__n",
        "litellm-1.102.1__chat2gemini__convo-plain__n",
        "portkey-1.15.2__chat2gemini__convo-plain__n",
        "rosetta-0.13.0__chat2gemini__convo-plain__n",
        "ccr-3.1.3__chat2openai__convo-plain__n",
        "rosetta-0.13.0__chat2openai__convo-plain__n",
    ],
    "double_count": [
        "rosetta-0.13.0__ant2openai__convo-plain__n",
        "rosetta-0.13.0__ant2gemini__convo-plain__n",
        "rosetta-0.13.0__ant2vllm__convo-plain__n",
        "rosetta-main__ant2openai__convo-plain__n",
        "live__litellm-1.109.1__L27_chat2gemini_latesys__convo-latesys__n",
    ],
    "undercount": [
        "rosetta-0.13.0__chat2anthropic__convo-plain__n",
        "ccr-3.1.3__chat2anthropic__convo-plain__n",
        "portkey-1.15.2__chat2anthropic__convo-plain__n",
        "ccr-3.1.3__resp2anthropic__convo-plain__n",
        "live__rosetta-main__L06_chat2claude_nomark__convo-nomark__n",
    ],
    "ttl_split_dropped": ["rosetta-0.13.0__ant2anthropic__convo-plain__n"],
    "write_dropped": ["live__rosetta-main__L16_ant2gpt__convo-plain__n"],
    "client_no_markers": [
        "litellm-1.109.1__chat2anthropic__convo-nomark__n",
        "live__litellm-1.109.1__L05_chat2claude_nomark__convo-nomark__n",
    ],
    "client_system_volatile": ["litellm-1.109.1__ant2anthropic__convo-cch__n"],
    "below_minimum": ["live__litellm-1.109.1__L24_ant2gemini__convo-plain__n"],
}

# fixtures in which no turn may blame the gateway
NO_GATEWAY_BLAME = [
    "litellm-1.109.1__chat2anthropic__convo-latesys__n",  # LiteLLM 1.109.1 keeps the late message in place
    "live__litellm-1.109.1__L09b_chat2claude_latesys__convo-latesys__n",
    "live__direct__L01_ant2claude__convo-plain__n",
    "live__direct__L02_ant2claude_native_latesys__convo-latesys__n",
]


@cache
def _corpus() -> dict[str, str]:
    corpus: dict[str, str] = json.loads((FIXTURES / "corpus.json").read_text(encoding="utf-8"))
    return corpus


def _expand(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(x) for x in obj]
    if isinstance(obj, str) and "«" in obj:
        for name, text in _corpus().items():
            obj = obj.replace(f"«{name}»", text)
    return obj


@cache
def replay(name: str) -> tuple[Verdict, ...]:
    raw = gzip.decompress((FIXTURES / "runs" / f"{name}.jsonl.gz").read_bytes()).decode("utf-8")
    records = [_expand(json.loads(line)) for line in raw.splitlines()]
    tracker = Tracker()
    return tuple(tracker.add(turn) for turn in turns_from_records(records, name=name))


def test_every_fixture_has_an_answer():
    on_disk = {p.name.removesuffix(".jsonl.gz") for p in (FIXTURES / "runs").glob("*.jsonl.gz")}
    assert on_disk == set(ANSWERS)


@pytest.mark.parametrize("name", sorted(ANSWERS))
def test_fixture_reproduces_its_known_answer(name):
    got = [{"where": v.where, "cause": v.cause, "flags": sorted(f["flag"] for f in v.flags)} for v in replay(name)]
    assert got == ANSWERS[name]["expect"]
    assert all(v.cause in CAUSES for v in replay(name))


@pytest.mark.parametrize(("finding", "name"), [(f, n) for f, names in FINDINGS.items() for n in names])
def test_validated_finding(finding, name):
    verdicts = replay(name)
    seen = {v.cause for v in verdicts} | {f["flag"] for v in verdicts for f in v.flags}
    assert finding in seen, f"{finding} no longer found in {name}"


@pytest.mark.parametrize("name", NO_GATEWAY_BLAME)
def test_control_runs_blame_no_gateway(name):
    assert all(v.where != "gateway" for v in replay(name))
