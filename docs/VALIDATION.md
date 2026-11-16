# Validation

What cachehop has been checked against, on which version, and what has not been checked yet.

| Check | Version | Date | Result |
| --- | --- | --- | --- |
| Known-answer fixtures | 0.1.0 | 16 Nov 2026 | 70 recorded runs; every finding below asserted by name |
| Plugin overhead | 0.1.0 | 16 Nov 2026 | 0.42 ms added to a 100K-token request ([benchmarks](../benchmarks/README.md)) |
| Plugin inside a running LiteLLM | 0.1.0 | — | not yet run |

## The recorded traffic

A five-request coding-agent conversation, in three client formats and several variants, was recorded through nine
builds of seven gateways in November 2026:

| Gateway | Builds |
| --- | --- |
| LiteLLM | 1.109.1, 1.102.1 |
| LLM-Rosetta | 0.13.0, main |
| Bifrost | 2.5.1 |
| agentgateway | 1.7.0 |
| claude-code-router | 3.1.3 |
| new-api | 1.0.0-rc.50 |
| Portkey | 1.15.2 |

Most runs went to a fake provider that records what it receives and answers with fixed usage, so their verdicts are
structural. The runs named `live__…` went to real providers (Claude, GPT and Gemini models, and a self-hosted engine)
and carry the providers' own token counts. The conversation text is invented. Seventy runs ship as fixtures in
`tests/fixtures/`, each with its expected verdict for every turn.

## Findings reproduced

Each finding below is asserted by name in `tests/test_known_answers.py`, on the runs that showed it.

| Finding | Gateway and route |
| --- | --- |
| `gateway_dropped_markers` | agentgateway 1.7.0, claude-code-router 3.1.3, new-api rc.50: Chat → Claude (agentgateway and claude-code-router live as well) |
| `gateway_moved_message` | LiteLLM 1.109.1: Chat and Responses → Gemini. LiteLLM 1.102.1: Chat → Claude, → Bedrock (both APIs), → Gemini; Claude-format → Bedrock Converse, → Gemini. Portkey 1.15.2: Chat → Claude, → Bedrock. agentgateway, claude-code-router, new-api: → Gemini. claude-code-router: Chat → GPT, Responses → vLLM |
| no moved message | LiteLLM 1.109.1: Chat → Claude keeps the message in place, offline and live |
| `gateway_moved_markers` | LiteLLM 1.102.1, Chat → Claude, live: the turn after the moved message |
| `gateway_regenerated_ids` | Bifrost 2.5.1, agentgateway 1.7.0: Claude-format → OpenAI Responses |
| `gateway_rerendered_message` | claude-code-router, LiteLLM 1.102.1, Portkey, LLM-Rosetta: Chat → Gemini; claude-code-router and LLM-Rosetta: Chat → OpenAI |
| `double_count` | LLM-Rosetta 0.13.0 and main: Claude-format clients on OpenAI, Gemini and vLLM upstreams; LiteLLM 1.109.1 Chat → Gemini, live |
| `undercount` | LLM-Rosetta, claude-code-router, Portkey: Chat and Responses clients ← Claude |
| `ttl_split_dropped` | LLM-Rosetta: Claude-format → Claude |

**Why the moved message costs two turns.** In the recorded conversation, the late system message is the newest message
of request 4, so it carries the client's rolling cache marker. LiteLLM 1.102.1 moves the message, with that marker, into
the system prompt. Request 4 therefore reads only up to the system prompt (`gateway_moved_message`), and because nothing
marks its end, request 5 cannot read it either (`gateway_moved_markers`). The recorded live run shows both: the provider
read 3,244 of 3,642 tokens at request 4 and 3,279 of 3,708 at request 5.

## Not yet checked

- **The plugin inside a running LiteLLM.** It is tested against the arguments LiteLLM 1.109.1 passes its callbacks.
  Running it inside LiteLLM 1.102.1, 1.109.1 and the current release, each isolated and pinned, is next.
- **Whether regenerated ids cost OpenAI cache reads.** `gateway_regenerated_ids` is reported but may be harmless; a
  cheap live test would settle it.
- **Bedrock, live.** Converse parsing is tested only on traffic recorded from a fake provider.
- **Self-hosted engines' cached-token counts.** Which vLLM and SGLang versions report them, and how.
- **Some rules live:** `client_params_changed`, `gateway_changed_params` and `lookback_exceeded` are tested on
  synthetic conversations only.
- **The expected-read model** apportions tokens by characters and ignores Gemini explicit caches, whose verdicts rest
  on usage alone.
