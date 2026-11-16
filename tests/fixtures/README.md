# Fixtures

Traffic recorded through nine builds of seven gateways in November 2026, reduced to what can be published.
`tests/test_known_answers.py` replays every run and checks each turn against `known_answers.json`.

| File | What it holds |
| --- | --- |
| `known_answers.json` | Every run's expected verdict, turn by turn. This is the file to review. |
| `runs/*.jsonl.gz` | One run each: two-sided capture records (`docs/CAPTURE_FORMAT.md`), one turn per line. |
| `corpus.json` | The invented long texts that the records reference as `«SYS1»`, `«CALC»` and so on. |

Runs named `live__…` went to real providers (Claude, GPT and Gemini models, and one self-hosted engine) and carry the
providers' own token counts. The others went to a fake provider whose usage is fixed, so their verdicts are structural;
that usage is marked `simulated_usage` and used only for integrity checks. Runs through `direct` skip the gateway and
serve as controls.

## What was kept, and what was removed

Kept:

- Request bodies on both sides of each gateway. Their content is an invented coding-agent conversation, as each gateway
  transformed it.
- Token counts: the usage each provider reported and the usage each gateway told the client.
- The model that served each live request. A self-hosted deployment's name is replaced with `self-hosted-model`.

Removed:

- Model output, provider ids, headers, URLs, error messages, and timing and cost records.

## Reading a run

```bash
gzip -dc tests/fixtures/runs/ccr-3.1.3__chat2anthropic__convo-plain__n.jsonl.gz | head -1 | python -m json.tool
```

## Changing a known answer

`known_answers.json` holds one line per turn. When a rule change alters a verdict on purpose, edit the lines it changes
and explain why in the pull request; the failing test shows the verdict the fixture now gets.
