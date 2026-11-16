# Design decisions

The choices behind cachehop that the problem did not force, each with the reason and the alternatives.

- **The core is pure Python with no runtime dependencies,** so it installs into a LiteLLM environment without
  conflicts. Alternative rejected: pydantic models, which would pin a version against LiteLLM's.
- **The first integration is a LiteLLM plugin.** LiteLLM is the most used gateway, and one callback sees both sides.
- **Prompts are stored as hashes, sizes and roles only.** Full bodies are an off-by-default debug option.
- **Verdicts are computed from the ledger at report time.** With several LiteLLM workers, the turns of one
  conversation land in different processes. The plugin records observations (block hashes, sizes, usage) to a shared
  SQLite file, and pairing runs when a report is made. Alternatives: pairing at record time through SQLite (real-time
  verdicts, but a read per request and races between workers); both. Consequence: no verdicts in real time; old ledgers
  can be re-scored when the rules change.
- **A client that sends no cache markers is blamed (`client_no_markers`).** The gateway could have injected
  markers (LiteLLM `cache_control_injection_points`, Anthropic automatic caching), and the advice says so. Alternative:
  a gateway cause.
- **Blocks are stored content-addressed in the ledger** (each distinct block once, each run of 32 block ids once), so
  long conversations do not store their prefix once per turn. Alternative: one serialised prompt per turn, which is
  simpler and grows quadratically with conversation length.
- **Session ids are stored as hashes, and provider errors as their type only.** Session ids can embed account ids;
  error messages can echo prompt text.
- **A call that gets no HTTP answer counts as failed.** It caches nothing, so it is not a parent turn.
- **The parameter rule covers only what providers document.** A changed `tool_choice` or `thinking` is a cause on
  Anthropic and Bedrock, which document that it invalidates cached messages. Elsewhere a changed parameter is noted on a
  `not_read` verdict but not blamed. Alternative: blame any changed parameter on any provider.
- **`lookback_exceeded` is a provider cause.** The requests were stable and the provider's 20-block lookback could not
  reach the previous entry, like `below_minimum`; the advice says the client or gateway can add a breakpoint.
  Alternative: a client cause.
- **Costs are a lower bound at first-party list prices**, and Bedrock and self-hosted engines get none. Unknown prices
  are reported as unknown, never guessed.
- **Fixtures ship as compressed capture files plus a readable answer file.** Uncompressed, the 70 runs are 1.7 MB of
  JSON; compressed, 120 KB. The expected verdicts, which are what a reviewer reads, stay plain text.
- **The demo is simulated and labelled so.** It names no real gateway and presents no measurement.
- **The plugin writes the ledger from one thread of its own.** Hooks that run before a response is returned only hand
  writes over, so a locked or slow ledger file can never delay a response. Alternative: one write per hook on
  LiteLLM's threads, which is simpler and can stall the event loop.
- **A previous request that reached the provider unmarked is blamed with the existing causes**
  (`gateway_dropped_markers` if the client had marked it, else `client_no_markers`) rather than a new cause, because
  the fault and its fix are the same.
- **Price-table names match model names as whole names** (allowing date, Bedrock and Vertex suffixes and routing
  prefixes). A variant the table does not list (`-nano`, `-pro`, `-preview`) gets no cost rather than its base model's
  price.
