# Changelog

All notable changes to cachehop are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

The first release.

### Added

- Attribution of each cache miss to the client, the gateway or the provider, with the cause, the evidence and the tokens
  lost, from both sides of every request.
- Parsing of OpenAI Chat, OpenAI Responses, Anthropic Messages, Gemini `generateContent` and Bedrock Converse requests.
- Usage-integrity checks between what the provider reported and what the client was told.
- Causes for a changed `tool_choice` or `thinking` on Anthropic and Bedrock (`client_params_changed`,
  `gateway_changed_params`) and for a breakpoint beyond Anthropic's 20-block lookback (`lookback_exceeded`).
- A LiteLLM plugin that records Chat, Messages and Responses calls, streamed or not, including failures and retries.
- A SQLite ledger of observations, attributed at report time, so several LiteLLM workers can share one file.
- Reports by cause, gateway and route, as text or JSON, with the cost of missed reads from a dated price table.
- Reports from two-sided capture files and paired logs, for any gateway.
- `cachehop demo`, `cachehop causes`, `cachehop prices` and `cachehop prune`.
- Seventy fixtures from traffic recorded through nine gateway builds and directly, with their known answers.
