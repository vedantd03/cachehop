# Security

## Reporting a vulnerability

Please report security issues privately through
[GitHub's private vulnerability reporting](https://github.com/vedantd03/cachehop/security/advisories/new), not as public
issues. Expect an acknowledgement within a week.

## What cachehop stores

The LiteLLM plugin runs inside your gateway and sees every request, so it is built to keep as little as possible:

- **Stored:** per-block hashes, roles (tool names included), sizes and cache markers; model names; token counts; HTTP
  status codes and error types; session ids as hashes; timestamps and attempt counts.
- **Not stored:** prompt text, responses, headers, API keys, or error messages (which can echo request content).
- **Unless you ask:** `CACHEHOP_STORE_BODIES=1` also stores raw request bodies, for debugging. Turn it off afterwards.

The ledger file is created readable and writable by its owner only. Reports read only the ledger or the files you pass.

Hashes are not salted. Someone holding a ledger can confirm a guess: whether a session id was a given value (OpenAI's
`user` field is sometimes an email address), or whether a block was a well-known text such as a public system prompt.
Treat a ledger as you would the gateway's own logs.

## Supported versions

Security fixes go into the latest release.
