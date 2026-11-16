# The LiteLLM plugin

## Setup

Install cachehop into the environment LiteLLM runs in. It has no dependencies, so it cannot conflict with LiteLLM's.

```yaml
# LiteLLM proxy config.yaml
litellm_settings:
  callbacks: cachehop.litellm_plugin.handler
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `CACHEHOP_DB` | `./cachehop.db` | Where the ledger is written. Every worker can share one file. |
| `CACHEHOP_STORE_BODIES` | unset | `1` also stores raw request bodies, for debugging. This stores prompt text. |
| `CACHEHOP_PRICES` | bundled table | A price table to use when reporting. |

Then run `cachehop report` on the same file. To keep the ledger small, prune it from time to time:
`cachehop prune --older-than 30d`.

For SDK use without the proxy, register an instance:

```python
import litellm
from cachehop.litellm_plugin import CachehopCallback

litellm.callbacks = [CachehopCallback("cachehop.db")]
```

## What the plugin records

| Data | Where LiteLLM provides it | Notes |
| --- | --- | --- |
| Client request | `litellm_params.proxy_server_request` (`body`, `url`, `headers`) | In SDK use, the messages and tools LiteLLM was called with. Headers are read for the session id only. |
| Provider request | `additional_args.complete_input_dict` in the pre-call hook | Snapshotted before the request goes out: in the success callback it is empty for non-streamed `/v1/messages` calls to Anthropic and OpenAI (LiteLLM 1.109.1). It is a JSON string on some streamed routes. |
| Provider usage | `original_response` when not streamed; LiteLLM's own usage when streamed | Streamed usage is LiteLLM's computation, not the provider's raw report, so integrity checks on streamed calls are weaker. |
| Usage told to the client | `async_post_call_success_hook`; `async_post_call_streaming_iterator_hook` | The streaming hook passes every chunk through unchanged as it arrives, and reads usage from the stream's head (Anthropic's `message_start`) and tail. |
| Call type | `call_type` | `acompletion`, `anthropic_messages` and `aresponses` are recorded; embeddings, images and the like are ignored by every hook. |
| Failures | `async_log_failure_event` | The status code and the exception's type, never its message. A call that gets no HTTP answer is recorded as failed with no status. A failure never replaces a success already recorded for the same call. |
| Retries | repeated pre-call hooks for one call id | Counted as `attempts`, also when LiteLLM logs the failed attempt in between; the last attempt's body is the one recorded. |

The provider's wire format is decided from LiteLLM's provider name first and the body's shape second. LiteLLM sends
Claude-format requests for OpenAI models to the Responses API, and turns client cache markers on Gemini routes into
explicit caches (13 upstream requests for a 5-turn conversation in LiteLLM 1.109.1).

## Guarantees

- **Recording never changes a response.** Every hook is wrapped; a failure is logged once and then skipped silently.
- **The request path stays cheap.** The pre-call hook only snapshots the provider body: 0.012 ms at 2K prompt tokens and
  0.41 ms at 100K ([benchmarks](../benchmarks/README.md)). The hook that sees the client's usage runs before LiteLLM
  returns the response, so it only reads the usage. Every ledger write, and all parsing, happens on one writer thread,
  so neither LiteLLM's event loop nor a response ever waits on the ledger file.
- **Unknown means unrecorded.** When the body sent to the provider is unknown, a successful call is not recorded; a
  failed one is recorded as a failure, since it cached nothing either way.
- **Bounded memory.** Snapshots of calls that never complete are dropped after 10 minutes, or beyond 10,000 pending
  calls.

## Several workers

Each worker process records into the shared ledger file. Verdicts are computed when a report is made, from every
worker's turns in time order, so a conversation whose turns land in different workers is still paired correctly.

## Versions

The plugin is tested against the arguments LiteLLM 1.109.1 passes its callbacks, without LiteLLM installed. Running it
inside LiteLLM 1.102.1, 1.109.1 and the current release, isolated and pinned, is the next step (`docs/ROADMAP.md`).
LiteLLM's PyPI release was compromised in March 2026: install exact, known-good versions only.
