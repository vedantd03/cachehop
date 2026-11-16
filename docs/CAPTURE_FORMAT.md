# Capture format

For gateways without a plugin, cachehop reads both sides of each call from a JSON Lines file: one call per line, in any
order (calls are sorted by time).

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
| `session` | no | Groups calls into conversations. Otherwise the session comes from the client's headers and body. |
| `id` | no | A call id, shown in turn-by-turn reports. |
| `client.body`, `provider.body` | `client.body` | The request bodies, as JSON objects or strings. Without a provider side, a call gets client-side verdicts only. |
| `path` | no | The request path. It decides the wire format, and supplies the model for Gemini and Bedrock. |
| `fmt` | no | The wire format, when the path cannot say: `anthropic`, `chat`, `responses`, `gemini` or `converse`. |
| `usage` | no | The usage on that side, in that side's wire format. |
| `response` | no | Instead of `usage`: the response body, or its server-sent events as text. |
| `model` | no | The model that served the request, when the body and path name another (a router rewrote it). |
| `status`, `error` | no | The provider's HTTP status, and an error type. A failed call caches nothing. |
| `simulated_usage` | no | `true` when the provider's usage is a test double's: it is then used for integrity checks only. |

Headers are read for the session id only. Reports are computed from the file; nothing from it is stored.

## Two logs instead of one

If each side is logged separately, `cachehop report --pair client.jsonl provider.jsonl` pairs line *n* of one with line
*n* of the other. Each line is `{"t", "path", "body", "response", "headers"}`.
