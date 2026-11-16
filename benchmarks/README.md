# Benchmarks

## Plugin overhead

`tools/bench_plugin.py` times what the LiteLLM plugin adds to a request, at two prompt sizes, by driving its hooks with
LiteLLM-shaped arguments. Each run is a series of 10-turn coding-agent conversations recorded into a fresh ledger.

| Cost | Where it runs | 2K-token prompts | 100K-token prompts |
| --- | --- | --- | --- |
| pre-call hook (snapshot of the provider body) | request path, before the provider is called | 0.012 ms median, 0.018 ms p95 | 0.41 ms median, 0.41 ms p95 |
| logging (parse both sides, write the ledger) | after the response, on the plugin's writer thread | 0.83 ms median, 1.2 ms p95 | 30 ms median, 30 ms p95 |
| streaming hook | per chunk passed through | 1.1 µs | 1.0 µs |

Measured on 16 Nov 2026 with cachehop 0.1.0, Python 3.12.16, on an Apple-silicon Mac (Darwin arm64); the raw numbers are
in `2026-11-16-plugin-overhead.json`.

What this does and does not show:

- The latency a request gains from the plugin is the pre-call row: well under the 5 ms target at both sizes.
- The logging row is CPU time spent after the response. It grows with the prompt because every block is hashed four
  ways on both sides of the gateway. At 100K tokens it is about 30 ms per request, so a gateway serving ten such
  requests a second spends about a third of a core on it.
- LiteLLM's own cost of invoking callbacks is not included. Measuring that needs LiteLLM, which this project runs only
  isolated and pinned (see `docs/ROADMAP.md`).
