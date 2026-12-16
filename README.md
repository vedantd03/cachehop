# cachehop

[![CI](https://github.com/vedantd03/cachehop/actions/workflows/ci.yml/badge.svg)](https://github.com/vedantd03/cachehop/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/vedantd03/cachehop/blob/main/LICENSE)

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

`cachehop demo --turns` lists every turn with what changed on each side of the gateway.

## Use it with LiteLLM

Install cachehop into the environment LiteLLM runs in (it has no dependencies of its own), then add one line to the
proxy configuration:

```yaml
# config.yaml
litellm_settings:
  callbacks: cachehop.litellm_plugin.handler
```

When LiteLLM starts, the plugin prints where it records and the command to report on it. Then:

```bash
cachehop report                 # what broke the cache, by cause, gateway and route
cachehop report --turns         # turn by turn
cachehop report --since 24h --json
cachehop prune --older-than 30d # keep the ledger small
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `CACHEHOP_DB` | `cachehop.db` in LiteLLM's working directory | Where the ledger is written. Every worker can share one file. |
| `CACHEHOP_STORE_BODIES` | unset | `1` also stores raw request bodies, for debugging. This stores prompt text. |
| `CACHEHOP_PRICES` | bundled list prices | A price table for calls the gateway did not price. |

To use the LiteLLM SDK without the proxy, register an instance:

```python
import litellm
from cachehop.litellm_plugin import CachehopCallback

litellm.callbacks = [CachehopCallback("cachehop.db")]
```

What the plugin records:

- **Calls:** Chat Completions, Anthropic Messages (what Claude Code sends) and Responses (what Codex sends), streamed or
  not. Embeddings, images and other call types are ignored.
- **Both requests:** the body the client sent, and the body LiteLLM sent the provider, snapshotted before it went out.
- **Both usages:** what the provider reported, and what LiteLLM told the client. On streamed calls the provider's usage
  is LiteLLM's own computation, so the usage checks on them are weaker.
- **Failures and retries:** the HTTP status and the exception's type (never its message), and the number of attempts.
- **Prices:** the price LiteLLM bills each call at, custom pricing from your config included, so costs match your
  bill. A model LiteLLM cannot price falls back to cachehop's bundled list prices.

Recording never changes a response: every hook is wrapped, and a failure is logged once and then skipped. The request
waits only for a snapshot of the provider body, 0.012 ms at 2K prompt tokens and 0.41 ms at 100K. Parsing and ledger
writes happen on a writer thread after the response, about 30 ms of CPU for a 100K-token request. The raw numbers are
in `benchmarks/`; `python benchmarks/bench_plugin.py` measures them on your machine.

Verdicts are computed when you ask for a report, so a conversation whose turns land in different LiteLLM workers is
still paired correctly.

## Use it with any other gateway

Log both sides of each request as JSON Lines (plain or gzipped), one call per line, and report on the file:

```bash
cachehop report --capture calls.jsonl
cachehop report --pair client.jsonl provider.jsonl     # or one log per side
```

Each line of a capture holds one call, in any order (calls are sorted by time):

```json
{
  "t": 1794513907.08,
  "gateway": "my-gateway-2.1",
  "provider_kind": "anthropic",
  "session": "optional: a conversation or session id",
  "client": {
    "path": "/v1/chat/completions",
    "body": {"model": "...", "messages": [...]},
    "headers": {"x-session-id": "optional"},
    "usage": {"prompt_tokens": 3436, "prompt_tokens_details": {"cached_tokens": 3340}}
  },
  "provider": {
    "path": "/v1/messages",
    "body": {"model": "...", "system": [...], "messages": [...]},
    "usage": {"input_tokens": 2, "cache_read_input_tokens": 3340, "cache_creation_input_tokens": 94},
    "status": 200
  }
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `t` | no | Unix seconds when the call started. Defaults to the line number, which gives order but no gaps. |
| `gateway` | no | The gateway's name and version, for per-gateway summaries. `--gateway` sets a default. |
| `provider_kind` | no | `anthropic`, `bedrock`, `openai`, `gemini` or `engine`. Inferred from the provider format when absent; set `engine` for self-hosted models. `--kind` sets a default. |
| `session` | no | Groups calls into conversations. Otherwise the session comes from the client's headers and body (below). |
| `id` | no | A call id, shown in turn-by-turn reports. |
| `client.body`, `provider.body` | `client.body` | The request bodies, as JSON objects or strings. Without a provider side, a call gets client-side verdicts only (below). |
| `path` | no | The request path. It decides the wire format, and supplies the model for Gemini and Bedrock. |
| `fmt` | no | The wire format, when the path cannot say: `anthropic`, `chat`, `responses`, `gemini` or `converse`. |
| `usage` | no | The usage on that side, in that side's wire format. |
| `response` | no | Instead of `usage`: the response body, or its server-sent events as text. |
| `model` | no | The model that served the request, when the body and path name another (a router rewrote it). |
| `status`, `error` | no | The provider's HTTP status, and an error type. A failed call caches nothing. |
| `price` | no | The gateway's price for the call: `{"input", "cache_read", "cache_write"}` in USD per million tokens. Without it, the bundled list prices are used. |
| `simulated_usage` | no | `true` when the provider's usage is a test double's: it is then used for usage checks only. |

With one log per side, `--pair` matches line *n* of one file with line *n* of the other. Each line is
`{"t", "path", "body", "response", "headers"}`.

A line that cannot be read is skipped, and the report lists it with its line number and the reason. A call logged
without its provider side still shows what the client changed, but a miss the client did not cause is reported as
`unknown` / `no_provider_side`: without the provider side, the gateway and the provider cannot be told apart.

cachehop reads OpenAI Chat, OpenAI Responses (including explicit cache breakpoints), Anthropic Messages (including
automatic caching), Gemini `generateContent` (including explicit caches) and Bedrock Converse.

**Sessions.** Without a `session` field, a call's conversation is taken from, in order: the headers
`x-cachehop-session`, `x-session-id`, `session_id`, `x-claude-code-session-id` and `conversation_id`; Claude Code's
`metadata.user_id`; the `user` field; `prompt_cache_key`. Headers are read for this only, and nothing from a capture
file is stored.

## Reading a report

| `where` | Meaning | Causes |
| --- | --- | --- |
| `gateway` | the client's prefix was stable; the gateway's was not, or it removed what caching needs | `gateway_moved_message`, `gateway_dropped_markers`, `gateway_moved_markers`, `gateway_rerendered_message`, `gateway_regenerated_ids`, `gateway_reordered_tools`, `gateway_changed_params`, `gateway_shortened_ttl`, … |
| `client` | the client changed its own prefix, or never asked for caching | `client_no_markers`, `client_tools_changed`, `client_system_volatile`, `client_history_edited`, `client_params_changed`, … |
| `provider` | both prefixes were stable and caching was requested | `ttl_expired`, `lookback_exceeded`, `below_minimum`, `not_read` (inferred: routing and eviction cannot be observed) |
| `unknown` | the client's prefix was stable, but the provider side was not recorded | `no_provider_side` |
| `none`, `first`, `error` | nothing to blame | `hit`, `no_usage`, `first_turn`, `provider_error` |

Usage checks are reported alongside: `double_count`, `undercount`, `cached_dropped`, `cached_changed`,
`write_dropped`, `ttl_split_dropped`, `client_view_differs`, `prompt_mismatch`.

`cachehop causes` lists every cause and flag with what it means and what to do about it (`--markdown` for a table,
`--json` for tools). `cachehop prices` shows the bundled list prices used when the gateway gives none.

## How it works

```text
client --- client body --> gateway --- provider body --> provider
client <-- its usage ----- gateway <-- provider usage -- provider
                              |
                              |  both bodies, both usages
                              v
               ledger: hashes, sizes, token counts
                              |
                              v
  report: pair turns, find the first change on each side, attribute
```

Each request is parsed into the blocks the provider renders, in order, and every block is hashed four ways (as sent,
canonical, with ids masked, with digits masked). Comparing a turn with the previous turn of its conversation on both
sides of the gateway gives the first block that changed on each side, and what kind of change it was. If the client's
prefix was stable and the gateway's was not, the gateway broke the cache.

## How it was checked

- **Recorded traffic.** Seventy runs recorded through nine builds of seven gateways, and directly to the providers as
  controls, ship as test fixtures with their expected verdicts, turn by turn.
- **The LiteLLM plugin** runs inside a LiteLLM 1.109.1 proxy with two workers, against a fake provider, in
  `e2e/litellm/run.sh`. Chat Completions, Anthropic Messages and Responses calls, streamed or not, with a retry and a
  rejected call, all get their expected verdicts and LiteLLM's prices; every response is byte for byte the same as
  from a proxy without the plugin. It has not yet run in production traffic.

## Limits

- Routing and eviction at hosted providers cannot be observed, so `not_read` is always an inference.
- The expected read is apportioned from character counts, so verdicts near a threshold can go either way.
- Self-hosted engines often report no cached tokens; cachehop then gives structural verdicts only (`no_usage`).
- Costs use the gateway's price for each call when it gives one (the LiteLLM plugin records it), else first-party
  list prices. Either way they are a lower bound: a missed prefix is usually written to the cache again, at a premium
  not counted. A model with no price gets no cost.

## Privacy and security

The LiteLLM plugin runs inside your gateway and sees every request, so it keeps as little as possible:

- **Stored:** per-block hashes, roles (tool names included), sizes and cache markers; model names; token counts; HTTP
  status codes and error types; session ids as hashes; timestamps and attempt counts.
- **Not stored:** prompt text, responses, headers, API keys, or error messages (which can echo request content), unless
  you set `CACHEHOP_STORE_BODIES=1`.

The ledger file is created readable and writable by its owner only. Hashes are not salted, so someone holding a ledger
can confirm a guess, such as whether a session id was a given value or a block was a well-known public system prompt.
Treat a ledger as you would the gateway's own logs.

Report a vulnerability privately through
[GitHub's private vulnerability reporting](https://github.com/vedantd03/cachehop/security/advisories/new), not as a
public issue.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . --group dev    # pip 25.1 or later
pytest && ruff check . && ruff format --check . && mypy
e2e/litellm/run.sh              # the plugin inside a real LiteLLM, in a container (Apple's container or Docker)
```

The core (`formats`, `usage`, `diff`, `attribute`, `tracker`) is pure functions with no I/O and no dependencies. A
change to a verdict rule needs a test with a known answer; the recorded runs in `tests/fixtures/` are checked turn by
turn against `tests/fixtures/known_answers.json`.

## License

Apache-2.0. See [LICENSE](https://github.com/vedantd03/cachehop/blob/main/LICENSE).
