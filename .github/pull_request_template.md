## What and why

<!-- What this changes, and the evidence that it is needed. -->

## Checklist

- [ ] `pytest`, `ruff check .`, `ruff format --check .` and `mypy` pass
- [ ] A changed or new verdict rule has a test with a known answer, and `docs/CAUSES.md` is regenerated
      (`cachehop causes --markdown > docs/CAUSES.md`)
- [ ] If a known answer in `tests/fixtures/known_answers.json` changes, the pull request explains why
- [ ] No secrets, real client prompts or private traces in the diff
