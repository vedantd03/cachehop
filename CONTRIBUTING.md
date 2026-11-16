# Contributing

Thanks for helping. cachehop's value is that its verdicts can be trusted, so most of this guide is about evidence.

## Setting up

```bash
git clone https://github.com/vedantd03/cachehop && cd cachehop
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pre-commit install              # optional: ruff and file checks on every commit
```

Before opening a pull request:

```bash
pytest                          # no network needed
ruff check . && ruff format --check .
mypy
```

## Rules

- **Evidence before claims.** A behaviour is found only when a recorded trace shows it. Say what was measured, on which
  version, on which date.
- **Suspect the measurement first.** When a result surprises you, read the raw request bodies before concluding
  anything: a recording or parsing error is likelier than a new gateway behaviour.
- **Show your work.** In the pull request, say what you ran to reach a conclusion: the input, the expected output, the
  actual output and what you make of it.
- **Nothing private in the repository.** No API keys, tokens, auth headers or internal hostnames, and no real client
  prompts (Claude Code's and Codex's system prompts included). Fixtures hold invented text only.
- **Run third-party code isolated and pinned.** Gateways under test run in containers or as an unprivileged user, at
  exact versions. LiteLLM's PyPI release was compromised in March 2026: install known-good versions only.
- **Keep the core pure.** `prompt`, `formats`, `usage`, `integrity`, `diff`, `providers`, `attribute` and `tracker` do
  no I/O and have no dependencies.

## Changing a verdict

1. Add or change the cause in `src/cachehop/causes.py` (its `where`, meaning and advice).
2. Change the rule in `src/cachehop/attribute.py`, in its place in the rule order, and update the order in
   `docs/DESIGN.md`.
3. Add a test with a known answer. For a provider rule, cite the provider's documentation and its date in
   `src/cachehop/providers.py`.
4. Regenerate the catalogue: `cachehop causes --markdown > docs/CAUSES.md`.
5. Run the known-answer tests (`pytest tests/test_known_answers.py`). If a fixture's verdict changes on purpose, update
   its lines in `tests/fixtures/known_answers.json` and explain the change in the pull request.

## Commits

Small, focused commits with a short message saying what changed and, when it is not obvious, why.
