# Design

cachehop tells you which hop broke your prompt cache (the client, the gateway, or the provider), what changed, and how
many tokens it cost. This document specifies how, module by module. The provider facts it relies on are dated in
`src/cachehop/providers.py`.

## Architecture

```text
client ──► gateway ──► provider
              │  client body, provider body, provider usage, usage told to the client
              ▼
   capture: LiteLLM plugin │ two-sided capture file │ paired logs
              ▼
   ledger (SQLite): observations as hashes, sizes and counts
              ▼
   report: pair turns into conversations ─► attribute each turn ─► price the miss ─► text or JSON
```

| Module | Role |
| --- | --- |
| `prompt` | Blocks, prompts and the four block hashes |
| `formats` | Parse a request body in any of five wire formats into its blocks, in provider prefix order |
| `usage` | Normalise usage reports per format, including streamed ones |
| `integrity` | Check the usage the client was told against the provider's and against the request |
| `diff` | The first divergence between two prompts, and its kind |
| `providers` | Provider rules: minimum cacheable prefix, cache lifetime, lookback, documented invalidations |
| `causes` | The catalogue of verdicts: where, meaning, advice |
| `attribute` | The verdict rules |
| `tracker` | Sessions, lanes and choosing each turn's parent |
| `ledger` | The SQLite store of observations |
| `importers` | Two-sided captures and paired logs |
| `litellm_plugin` | The LiteLLM callback |
| `pricing` | The dated price table and the cost of a miss |
| `report`, `cli`, `demo` | Summaries, the command line, the simulated demonstration |

The core (`prompt`, `formats`, `usage`, `integrity`, `diff`, `providers`, `attribute`, `tracker`) is pure functions with
no I/O and no dependencies, so the package installs into a LiteLLM environment without conflicts.

## Prompts as blocks

A prompt is the list of blocks a provider renders, in order. A block has a `section` (`tools`, `system` or `msg`), a
`role` (the tool name for tools), four hashes, a `size` (characters of its canonical form), whether a cache marker closes
it (`marked`, with its `ttl`), and `src`, its index in the request's own list.

| Hash | Over | Equal means |
| --- | --- | --- |
| `raw` | the block as sent, keys in sent order | same bytes |
| `canon` | keys sorted at every depth; a one-part text list unwrapped to its string (not for tools) | same content |
| `masked` | `canon` with id keys and id-shaped values replaced by `<id>` | only ids differ |
| `volmask` | `canon` with every token containing a digit replaced by `#` | only dates, counters or hashes differ |

Hashes are the first 16 hex characters of SHA-256, computed after cache markers are removed. Id keys are `id`,
`call_id`, `tool_call_id`, `tool_use_id`, `toolUseId` and `item_id`; id-shaped values match
`^(msg|fc|rs|call|toolu|chatcmpl|resp|ws|ctc|tooluse)_[A-Za-z0-9_-]{6,}$`.

**Equality.** Tool blocks are equal only when `raw` matches, because tool definitions are rendered as written. Message
and system blocks are equal when `raw` or `canon` matches, because providers parse message JSON and key order inside a
message never reaches the prompt.

**Messages are split into content parts**, one block per part, each with a `start` flag that is true for a message's
first part. A message that gains parts at its end keeps its earlier parts as a prefix, which matters because some
gateways merge a tool result and a new user turn into one message.

**Cache markers**, recorded on the block they close: Anthropic `cache_control` on a tool, system block or content part
(with optional `ttl: "1h"`); Anthropic top-level `cache_control` (automatic caching); Bedrock Converse `cachePoint`
entries, which mark the preceding block; OpenAI `prompt_cache_breakpoint` on a content part (GPT-5.6+ Responses).

**Other prompt fields:** the OpenAI `prompt_cache_key`, cache retention and mode; the Gemini explicit cache name; the
Responses `previous_response_id` (these three are kept as hashes); hashes of parameters that can change rendering
(`tool_choice`, `thinking`, `reasoning`, `reasoning_effort`, `response_format`, `output_config`, `text`, `toolChoice`,
`generationConfig`, `inferenceConfig`, `parallel_tool_calls`, `context_management`); and the positions of system or
developer messages sent after the conversation started.

| Format | Prefix order | Notes |
| --- | --- | --- |
| `anthropic` | tools, system, messages | a string `system` is one text block; `role: system` inside `messages` is a mid-conversation message |
| `chat` | tools, opening system/developer messages, messages | for self-hosted engines, system before tools, as their chat templates render it |
| `responses` | tools, `instructions`, input items | a string `input` is one user message |
| `gemini` | `systemInstruction`, function declarations, `contents` | the model comes from the URL path |
| `converse` | `toolConfig.tools`, `system`, `messages` | the model comes from the URL path |

The URL path decides the format when it is known; otherwise the body's shape does. Token counts are estimated as
characters / 4, only to sanity-check reported usage and to apportion a reported total across blocks.

## Usage

| Format | Total prompt tokens | Read | Write |
| --- | --- | --- | --- |
| `anthropic` | `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` | `cache_read_input_tokens` | `cache_creation_input_tokens`, split in `cache_creation` |
| `converse` | `inputTokens + cacheReadInputTokens + cacheWriteInputTokens` | `cacheReadInputTokens` | `cacheWriteInputTokens` |
| `chat` | `prompt_tokens` | `prompt_tokens_details.cached_tokens`, else `cache_read_input_tokens` | `prompt_tokens_details.cache_write_tokens`, else `cache_creation_input_tokens` |
| `responses` | `input_tokens` | `input_tokens_details.cached_tokens` | `input_tokens_details.cache_write_tokens` |
| `gemini` | `promptTokenCount` | `cachedContentTokenCount`, read as 0 when absent | not reported |

Integrity flags compare the provider's usage, the usage the client was told and the request's estimated size; the
thresholds are in `src/cachehop/integrity.py`. When part of the prompt lives server-side (a Gemini explicit cache, a
Responses previous response), ratios use the provider's total instead of the estimate.

## Attribution

Input: a turn and its parent, each with a client side and, when known, a provider side (prompt and usage), plus the
provider kind (`anthropic`, `bedrock`, `openai`, `gemini` or `engine`). The rules run in order and the first that
applies decides.

1. The provider answered with an error, or not at all → `error / provider_error`. The turn is not a parent for later
   turns.
2. No parent → `first / first_turn`.
3. Usage is known and the provider read what it could → `none / hit`.
4. The provider caches only on request (Anthropic, Bedrock, OpenAI explicit mode) and got no marker →
   `gateway_dropped_markers` (or `gateway_dropped_auto_cache`) if the client sent markers, else `client_no_markers`.
   The same holds when it was the previous request that reached the provider unmarked, leaving nothing to read.
5. The provider prefix diverged before the cacheable end → a gateway cause if the client prefix did not, else a client
   cause (mappings below).
6. A parameter the provider documents as invalidating cached messages changed (Anthropic and Bedrock: `tool_choice`,
   `thinking`) → `gateway_changed_params` if the client's parameters were unchanged, else `client_params_changed`.
7. Usage is unknown → `none / no_usage`.
8. The client marked the end of its previous request and the gateway did not pass a marker there →
   `gateway_moved_markers`.
9. The client asked for a 1-hour cache on its previous request, the gateway sent 5-minute markers, and more than 300 s
   passed → `gateway_shortened_ttl`.
10. The gap exceeded the lifetime the previous request asked for → `provider / ttl_expired`. (A cache entry lives as
    long as the request that wrote it asked, so lifetimes are always read from the previous request.)
11. The previous cache entry is more than 20 blocks before every breakpoint of this request, and the provider read what
    the lookback could reach → `provider / lookback_exceeded`.
12. The reusable part is below the provider's minimum → `provider / below_minimum`.
13. OpenAI, and the client's `prompt_cache_key` was not forwarded → `gateway_dropped_cache_key`.
14. Otherwise → `provider / not_read`, marked inferred: routing and eviction cannot be observed on hosted providers.

**Gateway transformations** (first match): a divergence in `system` when the client gained a mid-conversation system
message → `gateway_moved_message`; tools in another order → `gateway_reordered_tools`; same content, other bytes →
`gateway_reserialized`; only ids → `gateway_regenerated_ids`; only digits → `gateway_changed_prefix`; a message changed,
inserted or removed → `gateway_rerendered_message`; anything else → `gateway_changed_prefix`.

**Client changes:** tools → `client_tools_reordered` (reordered or re-serialised) or `client_tools_changed`; system →
`client_system_volatile` (digits only) or `client_system_changed`; messages → `client_history_removed` or
`client_history_edited`.

**Expected read.** The cacheable end is the end of the last marked block of the previous request for providers that
cache only on request (the whole previous request with automatic caching), and the whole previous request otherwise.
Rule 5 applies when the provider prefix diverges before that end; the read is then bounded by the shared prefix. The expected read is
the provider's reported total times the cacheable part's share of the prompt's characters, capped at the previous turn's
read plus write where the provider reports writes, and at its total otherwise. When rule 8's condition holds, the
expectation rises to the whole previous request.

**Served.** Gemini: a read of at least half the expectation (its implicit cache read 55–60% in recorded runs). Others: a
read within max(128 tokens for OpenAI or 64 otherwise, 3%) of the expectation.

**Lost tokens** are the expectation minus the read. For rule 4 they are the tokens the shared prefix would have yielded
had it been marked. Provider causes with nothing to fix (`ttl_expired`, `below_minimum`) report none.

## Pairing

- **Session**, in order: the headers `x-cachehop-session`, `x-session-id`, `session_id`, `x-claude-code-session-id`,
  `conversation_id`; Claude Code's `metadata.user_id` (its `session_<uuid>` part); `user`; `prompt_cache_key`;
  otherwise `default`. Session ids are kept only as hashes.
- **Lane:** (session, client model, canonical hash of the first conversation block).
- **Parent:** among the lane's recent turns, one this request fully extends, then the longest common prefix, then the
  most recent. Earlier turns stay in the lane so that two conversations with one opening each find their own parent.
  Eight turns are kept per lane and 5,000 lanes in all.

## Ledger

The LiteLLM plugin records observations, not verdicts: both prompts (as block hashes), both usages, the session, status,
error type and attempt count, keyed by LiteLLM's call id. Verdicts are computed at report time by pairing every recorded
turn in time order, so turns recorded by different worker processes pair correctly, and a ledger can be re-scored when
the rules change.

Blocks are stored content-addressed: each distinct block once, and each run of up to 32 block ids once, so a turn of a
long conversation adds only its new blocks and a handful of run references. Writers use `BEGIN IMMEDIATE` transactions
in WAL mode, so several processes can record into one file. The client's usage may arrive before or after the rest of
the call; both orders upsert into the same row.

## Cost

A missed read is priced at the model's input price minus its cache-read price, from a dated price table
(`src/cachehop/data/prices.json`) of first-party list prices with their sources. This is a lower bound: a missed prefix
is usually written to the cache again, at a premium it does not count. Models the table does not know, and providers it
does not cover (Bedrock, self-hosted engines), get no cost. `CACHEHOP_PRICES` points at a replacement table.
