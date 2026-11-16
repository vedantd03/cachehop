# Roadmap

Each milestone ends with the tests and linters passing, the known answers unchanged or their changes explained, the
docs updated, and no secrets in the diff.

## Status

| Milestone | Status |
| --- | --- |
| M1. Golden fixtures and full test coverage | Done: 70 fixtures with known answers, 95% coverage; every finding and every fixed bug has a test; no network needed. |
| M2. Plugin robustness | Partly done. Done: failures, retries, multi-worker pairing, bounded memory, overhead benchmark. To do: run the plugin inside LiteLLM 1.102.1, 1.109.1 and the current release, isolated and pinned, and record what each version's hooks provide; a 200-request mixed run with injected provider errors and zero changed response bytes. |
| M3. Verdict quality | Partly done. Done: parameter changes, Anthropic's lookback and breakpoint limit, cost in money, JSON output with per-gateway and per-route summaries. To do: the live id-regeneration test, self-hosted engines' cached tokens, and a live confirmation of each new rule. |
| M4. Any gateway | Started: the capture format and paired logs. To do: decide how captures are made (below), and reproduce the findings for Bifrost and agentgateway from captures made that way. |
| M5. Ground-truth benchmark | Not started. |
| M6. Release | Partly done: packaging, CI and the release workflow are in place. To do: publish to PyPI. |

## Known gaps

| Gap | Status |
| --- | --- |
| LiteLLM fallbacks | Recorded as LiteLLM reports them, which has not been checked against LiteLLM itself. |
| The expected-read model is approximate | The lookback and breakpoint limits are modelled; tokens are still apportioned by characters, and Gemini explicit caches rely on usage alone. |
| Self-hosted engines report no cached tokens | Needs a check of what vLLM and SGLang expose. |
| Whether regenerated ids cost OpenAI reads | Needs a live test. |
| Bedrock has not been run live | Open. |
| Changed parameters that providers do not document as invalidating | Noted on a `not_read` verdict, not blamed. |
| One built-in integration | Any other gateway can be reported on from a capture file or two logs. |

## Next steps

1. **M2: the plugin inside LiteLLM.** Install LiteLLM 1.102.1, 1.109.1 and the current release, each pinned and in its
   own container or unprivileged environment, and run the 200-request mixed run against a local fake provider.
2. **M3: small live checks:** id regeneration on OpenAI; one parameter change and one lookback overrun on Claude.
3. **M4: captures.** Taps work with every gateway at the cost of two extra hops; gateway-log importers add no hop but
   need one per gateway and depend on what each gateway logs. A reasonable order is a tap pair first (it also gives M5
   its provider-side ground truth), then importers where gateways log both bodies.
4. **M5: the benchmark.** Pre-register labelled scenarios (client, gateway and provider causes, plus append-only
   controls) and their scoring before running them; publish cachehop's failures with its successes.
