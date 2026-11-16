# cachehop

[![CI](https://github.com/vedantd03/cachehop/actions/workflows/ci.yml/badge.svg)](https://github.com/vedantd03/cachehop/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Find which hop broke your prompt cache: the client, the gateway, or the provider.**

A provider's prompt cache only serves a request that starts with the same bytes as an earlier one. Agent traffic often
crosses a gateway (LiteLLM, Bifrost, agentgateway, new-api, claude-code-router, Portkey, LLM-Rosetta) that translates
one API format into another, and gateways break that sameness: they move system messages sent mid-conversation into the
system prompt, drop or move cache markers, reorder tools, regenerate message ids, and misreport cached tokens to the
client.

Tools that watch one side of the gateway blame the wrong party. From the client side, a miss the gateway caused looks
like the provider's routing. From the provider side, it looks like the application changed its prompt.

cachehop compares **both sides of every request**. For each turn of a conversation it says which hop broke the cache,
what exactly changed, and how many tokens (and dollars) it cost. It also checks the usage the gateway reports to the
client against what the provider reported.

## Try it

```bash
pip install cachehop          # not yet on PyPI: until then, pip install . from a clone
cachehop demo
```

The demo runs invented conversations through a simulated gateway and provider, one fault per conversation:

```text
30 turns in 5 session(s); prompt tokens 74,969, read from cache 46,785 (62%)
tokens that could have been read and were not: 15,106 (at least $0.0287 at list prices checked 2026-11-16)

where     cause                         turns   not read      cost
gateway   gateway_dropped_markers           5     12,363   $0.0235
client    client_tools_changed              1      2,430   $0.0046
gateway   gateway_moved_markers             1        189   $0.0004
gateway   gateway_moved_message             1        124   $0.0002
none      hit                              17          0         -
first     first_turn                        5          0         -

usage the client was told:
  double_count x5: the client was told a prompt total that counts cached tokens twice
```

## Use it with LiteLLM

Install cachehop into the environment LiteLLM runs in (it has no dependencies of its own), then add one line to the
proxy configuration:

```yaml
# config.yaml
litellm_settings:
  callbacks: cachehop.litellm_plugin.handler   # ledger: $CACHEHOP_DB, default ./cachehop.db
```

```bash
cachehop report                 # what broke the cache, by cause, gateway and route
cachehop report --turns         # turn by turn
cachehop report --since 24h --json
```

The plugin records every call shape agents send: Chat Completions, Anthropic Messages (what Claude Code sends) and
Responses (what Codex sends), streamed or not, including provider errors and retries. Recording never changes a
response and adds well under a millisecond to a request ([benchmarks](benchmarks/README.md)). Verdicts are computed when
you ask for a report, so a LiteLLM with several workers is attributed as one.
[docs/LITELLM.md](docs/LITELLM.md) has the details.

## Use it with any other gateway

Log both sides of each request as JSON Lines, one call per line, and report on the file:

```bash
cachehop report --capture calls.jsonl
cachehop report --pair client.jsonl provider.jsonl     # or one log per side
```

The format is in [docs/CAPTURE_FORMAT.md](docs/CAPTURE_FORMAT.md). cachehop reads OpenAI Chat, OpenAI Responses
(including explicit cache breakpoints), Anthropic Messages (including automatic caching), Gemini `generateContent`
(including explicit caches) and Bedrock Converse.

## What it reports

| `where` | Meaning | Causes |
| --- | --- | --- |
| `gateway` | the client's prefix was stable; the gateway's was not, or it removed what caching needs | `gateway_moved_message`, `gateway_dropped_markers`, `gateway_moved_markers`, `gateway_rerendered_message`, `gateway_regenerated_ids`, `gateway_reordered_tools`, `gateway_changed_params`, `gateway_shortened_ttl`, … |
| `client` | the client changed its own prefix, or never asked for caching | `client_no_markers`, `client_tools_changed`, `client_system_volatile`, `client_history_edited`, `client_params_changed`, … |
| `provider` | both prefixes were stable and caching was requested | `ttl_expired`, `lookback_exceeded`, `below_minimum`, `not_read` (inferred: routing and eviction cannot be observed) |
| `none`, `first`, `error` | nothing to blame | `hit`, `no_usage`, `first_turn`, `provider_error` |

Usage-integrity flags are raised alongside: `double_count`, `undercount`, `cached_dropped`, `cached_changed`,
`write_dropped`, `ttl_split_dropped`, `client_view_differs`, `prompt_mismatch`. Every cause, with what it means and what
to do about it, is in [docs/CAUSES.md](docs/CAUSES.md) (or run `cachehop causes`).

## How it works

```mermaid
flowchart LR
    C[client] -->|client body| G[gateway]
    G -->|provider body| P[provider]
    P -->|provider usage| G
    G -->|usage told to client| C
    G -.->|both bodies, both usages| L[(ledger: hashes, sizes, counts)]
    L --> R[report: pair turns, find the first divergence on each side, attribute]
```

Each request is parsed into the blocks the provider renders, in order, and every block is hashed four ways (as sent,
canonical, with ids masked, with digits masked). Comparing a turn with the previous turn of its conversation on both
sides of the gateway gives the first block that changed on each side, and what kind of change it was. If the client's
prefix was stable and the gateway's was not, the gateway broke the cache. [docs/DESIGN.md](docs/DESIGN.md) has the
rules, in order.

## How it was checked

- **Recorded traffic.** Seventy runs recorded through nine builds of seven gateways, and directly to the providers as
  controls, ship as fixtures with their expected verdicts. Each finding is asserted by name in the test suite, on the
  gateway and route that showed it.
- **The LiteLLM plugin** is tested against the arguments LiteLLM 1.109.1 passes its callbacks, without LiteLLM
  installed. It has not yet been run end to end inside a LiteLLM deployment.

[docs/VALIDATION.md](docs/VALIDATION.md) has the details and versions, and what has not been checked.

## Limits

- Routing and eviction at hosted providers cannot be observed, so `not_read` is always an inference.
- The expected read is apportioned from character counts, so verdicts near a threshold can go either way.
- Self-hosted engines often report no cached tokens; cachehop then gives structural verdicts only (`no_usage`).
- Costs use first-party list prices and are a lower bound; a model the price table does not know gets no cost.

## Privacy

The ledger stores hashes, roles, sizes, token counts and verdict inputs. It never stores prompt text, unless you turn on
`CACHEHOP_STORE_BODIES=1` for debugging. Session ids are stored as hashes, error messages as their type only, and the
ledger file is created readable by its owner only. See [SECURITY.md](SECURITY.md).

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest && ruff check . && ruff format --check . && mypy
```

The core (`formats`, `usage`, `diff`, `attribute`, `tracker`) is pure functions with no I/O and no dependencies. See
[CONTRIBUTING.md](CONTRIBUTING.md) before changing a verdict rule.

## License

Apache-2.0. See [LICENSE](LICENSE).
