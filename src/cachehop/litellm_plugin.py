"""cachehop as a LiteLLM callback: both sides of every call, recorded with no extra network hop.

    # LiteLLM proxy config.yaml
    litellm_settings:
      callbacks: cachehop.litellm_plugin.handler      # ledger: $CACHEHOP_DB, default ./cachehop.db

What one LiteLLM call gives the callback (LiteLLM 1.109.1):

- the client's request: litellm_params.proxy_server_request (body, url, headers); in SDK use, the messages and tools
  LiteLLM was called with;
- what LiteLLM sends the provider: additional_args.complete_input_dict in the pre-call hook. At success time it is
  empty for non-streamed /v1/messages calls to Anthropic and OpenAI, so it is snapshotted before the request goes out;
- the provider's usage: original_response (the raw response) when not streamed, else LiteLLM's own usage;
- the usage the client is sent: the post-call hooks. Streamed chunks pass through untouched, as they arrive.

Recording never changes, delays or breaks a response: every hook is wrapped, and a failure is logged once and skipped.
When the body sent to the provider is unknown, a successful call is not recorded (a failed one is, as a failure).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from cachehop.attribute import Side, Turn
from cachehop.formats import detect, parse
from cachehop.ledger import Ledger
from cachehop.pricing import Price
from cachehop.tracker import session_of
from cachehop.usage import Usage, parse_usage, sse_usage, usage_from_response

__all__ = ["CALL_FORMAT", "ENGINES", "CachehopCallback", "provider_format", "provider_kind"]

log = logging.getLogger("cachehop")

try:  # LiteLLM is optional: the module imports without it (tests, offline use)
    from litellm.integrations.custom_logger import CustomLogger as _Base  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - depends on the environment
    _Base = object

CALL_FORMAT = {
    "anthropic_messages": "anthropic",
    "aanthropic_messages": "anthropic",
    "responses": "responses",
    "aresponses": "responses",
    "completion": "chat",
    "acompletion": "chat",
}
ENGINES = frozenset({"hosted_vllm", "vllm", "ollama", "ollama_chat", "lm_studio", "llamafile", "openai_like", "sglang"})
_OPENAI_COMPATIBLE = frozenset({"openai", "azure", "azure_ai", "openrouter", "deepseek", "groq"})
_GEMINI = frozenset({"gemini", "vertex_ai", "vertex_ai_beta"})
_STREAM_HEAD, _STREAM_TAIL = 16_000, 32_000


def provider_format(provider: str, body: dict[str, Any], api_base: str = "") -> str:
    """The wire format LiteLLM sent the provider: from the provider name first, the body's shape second."""
    if "contents" in body:
        return "gemini"
    if "anthropic_version" in body or provider == "anthropic":
        return "anthropic"
    if provider == "bedrock":
        return "converse" if ("inferenceConfig" in body or "toolConfig" in body or "messages" in body) else "anthropic"
    if provider in _GEMINI:
        return detect(body, api_base)
    if "input" in body and "messages" not in body:
        return "responses"  # LiteLLM sends Claude-format requests for OpenAI models to the Responses API
    if provider in ENGINES or provider in _OPENAI_COMPATIBLE:
        return "chat"
    return detect(body, api_base)


def provider_kind(provider: str, fmt: str) -> str:
    if provider in ENGINES:
        return "engine"
    if provider == "bedrock":  # Anthropic bodies through InvokeModel are still Bedrock: its prices and rules
        return "bedrock"
    return {"anthropic": "anthropic", "converse": "bedrock", "gemini": "gemini"}.get(fmt, "openai")


@dataclass(slots=True)
class _Pending:
    """The provider body of a call in flight, as LiteLLM was about to send it."""

    since: float
    provider: str
    api_base: str
    model: str
    body: str
    attempts: int


class CachehopCallback(_Base):  # type: ignore[misc]
    def __init__(
        self,
        db_path: str | None = None,
        *,
        gateway: str | None = None,
        store_bodies: bool | None = None,
        pending_ttl: float = 600.0,
        max_pending: int = 10_000,
    ) -> None:
        if _Base is not object:
            super().__init__()
        if store_bodies is None:
            store_bodies = os.environ.get("CACHEHOP_STORE_BODIES", "") == "1"
        self.db_path = db_path or os.environ.get("CACHEHOP_DB", "cachehop.db")
        self.store_bodies = store_bodies
        self._ledger: Ledger | None = None
        self.gateway = gateway or _gateway_name()
        self.pending_ttl = pending_ttl
        self.max_pending = max_pending
        self._pending: OrderedDict[str, _Pending] = OrderedDict()
        self._lock = threading.Lock()
        self._warned = False
        # Every ledger write happens on this one thread, never on LiteLLM's event loop, so a slow or locked ledger
        # file cannot hold up a response.
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cachehop")

    @property
    def ledger(self) -> Ledger:
        """The ledger, opened on first use by the writer thread, never while LiteLLM starts: a ledger that cannot be
        opened (another worker is creating it, or the path is not writable) must not stop LiteLLM from starting."""
        if self._ledger is None:
            self._ledger = Ledger(self.db_path, store_bodies=self.store_bodies)
        return self._ledger

    def flush(self) -> None:
        """Wait until every recording handed to the writer thread so far is in the ledger."""
        self._writer.submit(lambda: None).result()

    def close(self) -> None:
        """Finish pending writes and close the ledger. LiteLLM keeps the handler for the life of the process, so this
        is for tests and tools."""
        self._writer.shutdown(wait=True)
        if self._ledger is not None:
            self._ledger.close()

    # ------------------------------------------------------------------------------ before the request
    def log_pre_api_call(self, model: Any, messages: Any, kwargs: dict[str, Any]) -> None:
        """Called right before the provider request, with the body about to be sent. Kept cheap: one snapshot."""
        try:
            call_id = _call_id(kwargs)
            additional = kwargs.get("additional_args") or {}
            body = additional.get("complete_input_dict")
            if not call_id or not body or not _generation_call(kwargs.get("call_type")):
                return
            snapshot = body if isinstance(body, str) else json.dumps(body, default=str)
            entry = _Pending(
                since=time.monotonic(),
                provider=str(kwargs.get("custom_llm_provider") or ""),
                api_base=str(additional.get("api_base") or ""),
                model=str(kwargs.get("model") or model or ""),
                body=snapshot,
                attempts=1,
            )
            with self._lock:
                previous = self._pending.pop(call_id, None)
                if previous is not None:  # a retry of the same call
                    entry.attempts = previous.attempts + 1
                self._evict()
                self._pending[call_id] = entry
        except Exception as e:  # recording must never break the gateway
            self._warn(e)

    # ------------------------------------------------------------------------------ provider side
    # The async callbacks parse and record on the writer thread: on a long prompt that is tens of milliseconds of
    # work, which would otherwise hold LiteLLM's event loop while other requests wait.
    async def async_log_success_event(
        self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        await self._on_writer(self._record, kwargs, response_obj, start_time, None)

    def log_success_event(self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any) -> None:
        self._safely(self._record, kwargs, response_obj, start_time, None)

    async def async_log_failure_event(
        self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        await self._on_writer(self._record, kwargs, None, start_time, kwargs.get("exception"))

    def log_failure_event(self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, end_time: Any) -> None:
        self._safely(self._record, kwargs, None, start_time, kwargs.get("exception"))

    def _record(self, kwargs: dict[str, Any], response_obj: Any, start_time: Any, exception: Any) -> None:
        call_id = _call_id(kwargs) or str(id(kwargs))
        with self._lock:
            pending = self._pending.pop(call_id, None)
        client_fmt = CALL_FORMAT.get(str(kwargs.get("call_type")))
        if client_fmt is None:
            return  # embeddings, images, ...: not a prompt-cache call
        litellm_params = kwargs.get("litellm_params") or {}
        request = litellm_params.get("proxy_server_request") or {}
        client_body = request.get("body") if isinstance(request.get("body"), dict) else None
        if client_body is None:  # SDK use, without the proxy
            client_body = {"model": kwargs.get("model"), "messages": kwargs.get("messages") or []}
            if kwargs.get("tools"):
                client_body["tools"] = kwargs["tools"]

        provider = str(kwargs.get("custom_llm_provider") or litellm_params.get("custom_llm_provider") or "")
        provider_body: dict[str, Any] | None = None
        api_base = ""
        if pending is not None and pending.body:
            provider_body = _loads(pending.body)
            provider, api_base = pending.provider or provider, pending.api_base
            if isinstance(provider_body, dict) and "model" not in provider_body:
                provider_body["model"] = pending.model
        else:
            additional = kwargs.get("additional_args") or {}
            provider_body = _loads(additional.get("complete_input_dict"))
            api_base = str(additional.get("api_base") or "")
            if isinstance(provider_body, dict) and provider_body and "model" not in provider_body:
                provider_body["model"] = str(kwargs.get("model") or "")
        if not isinstance(provider_body, dict) or not provider_body:
            if exception is None:
                return  # no view of what the provider received: say nothing rather than guess
            provider_body = None

        side: Side | None = None
        kind = ""
        if provider_body is not None:
            fmt = provider_format(provider, provider_body, api_base)
            kind = provider_kind(provider, fmt)
            usage = None if exception is not None else _provider_usage(kwargs, response_obj, fmt)
            side = Side(parse(provider_body, fmt, path=api_base, engine=kind == "engine"), usage)

        status: int | None = 200
        error = ""
        if exception is not None:
            raw_status = getattr(exception, "status_code", None)
            status = raw_status if isinstance(raw_status, int) else None  # None: no HTTP answer (timeout, refused)
            error = type(exception).__name__  # the type only: error messages can echo request content
        turn = Turn(
            id=call_id,
            t=start_time.timestamp() if hasattr(start_time, "timestamp") else time.time(),
            client=Side(parse(client_body, client_fmt, path=request.get("url"))),
            provider=side,
            provider_kind=kind,
            gateway=self.gateway,
            session=session_of(client_body, request.get("headers") or {}),
            status=status,
            error=error,
            price=_gateway_price(kwargs, side.usage.total if side and side.usage else None),
        )
        attempts = pending.attempts if pending else 1
        self.ledger.record(turn, attempts=attempts)
        self.ledger.record_bodies(call_id, {"client": client_body, "provider": provider_body})
        if exception is not None and pending is not None:
            # LiteLLM may retry a failed call under the same id: keep its attempt count (without the body) so the
            # retry's pre-call hook counts on from it
            with self._lock:
                self._pending[call_id] = _Pending(
                    time.monotonic(), pending.provider, pending.api_base, pending.model, "", attempts
                )

    # ------------------------------------------------------------------------------ what the client is sent
    async def async_post_call_success_hook(self, data: Any, user_api_key_dict: Any, response: Any) -> Any:
        """Runs before LiteLLM returns the response, so it only reads the usage and hands the write to the writer."""
        try:
            call_id = str((data or {}).get("litellm_call_id") or "")
            call_type = (data or {}).get("call_type")
            fmt = CALL_FORMAT.get(str(call_type or "")) or _request_format(data)
            body = _as_dict(response)
            if call_id and _generation_call(call_type) and isinstance(body, dict):
                usage = usage_from_response(fmt, body)
                self._writer.submit(self._safely, self._record_client_usage, call_id, usage)
        except Exception as e:
            self._warn(e)
        return response

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: Any, response: AsyncIterator[Any], request_data: Any
    ) -> AsyncIterator[Any]:
        """Passes every chunk through unchanged and immediately; reads usage from the stream's head and tail."""
        call_id = str((request_data or {}).get("litellm_call_id") or "")
        fmt = _request_format(request_data)
        collector = _StreamUsage(fmt)
        async for chunk in response:
            yield chunk
            try:
                collector.add(chunk)
            except Exception as e:  # a chunk we cannot read is skipped, never the stream
                self._warn(e)
        try:
            usage = collector.usage()
            if call_id and usage is not None:
                self._writer.submit(self._safely, self._record_client_usage, call_id, usage)
        except Exception as e:
            self._warn(e)

    def _record_client_usage(self, call_id: str, usage: Usage | None) -> None:
        self.ledger.record_client_usage(call_id, usage)  # on the writer thread, which opens the ledger if need be

    # ------------------------------------------------------------------------------ housekeeping
    def _evict(self) -> None:
        """Drop bodies whose call never completed, oldest first, and make room for one more."""
        horizon = time.monotonic() - self.pending_ttl
        while self._pending:
            oldest = next(iter(self._pending.values()))
            if oldest.since >= horizon and len(self._pending) < self.max_pending:
                break
            self._pending.popitem(last=False)

    def _safely(self, fn: Callable[..., None], *args: Any) -> None:
        try:
            fn(*args)
        except Exception as e:  # recording must never break the gateway
            self._warn(e)

    async def _on_writer(self, fn: Callable[..., None], *args: Any) -> None:
        await asyncio.wrap_future(self._writer.submit(self._safely, fn, *args))

    def _warn(self, e: Exception) -> None:
        """Log the first failure as a warning and later ones at debug level; the call is skipped, recording goes on."""
        if not self._warned:
            self._warned = True
            log.warning("cachehop: could not record a call; it is skipped (further failures log at debug level): %r", e)
        else:
            log.debug("cachehop: could not record a call: %r", e)


class _StreamUsage:
    """Usage from a stream: chunk objects carry it on their last chunk; byte streams carry it in server-sent events,
    at the start (Anthropic message_start) and at the end, so the head and the tail are kept."""

    def __init__(self, fmt: str) -> None:
        self.fmt = fmt
        self.head = ""
        self.tail = ""
        self.last: dict[str, Any] | None = None

    def add(self, chunk: Any) -> None:
        if isinstance(chunk, (bytes, bytearray)):
            chunk = chunk.decode("utf-8", "ignore")
        if isinstance(chunk, str):
            if len(self.head) < _STREAM_HEAD:
                self.head += chunk[: _STREAM_HEAD - len(self.head)]
            self.tail = (self.tail + chunk)[-_STREAM_TAIL:]
            return
        if _field(chunk, "usage") is None and _field(_field(chunk, "response"), "usage") is None:
            return  # most chunks carry no usage; only those that do are converted
        data = _as_dict(chunk)
        if isinstance(data, dict):
            self.last = data

    def usage(self) -> Usage | None:
        if self.last is not None:
            return usage_from_response(self.fmt, self.last) or parse_usage("chat", _as_dict(self.last.get("usage")))
        if self.tail:
            text = self.tail if self.head in self.tail else self.head + "\n" + self.tail
            return sse_usage(self.fmt, text)
        return None


# ---------------------------------------------------------------------------------------------- helpers
def _generation_call(call_type: Any) -> bool:
    """False for calls that are not prompt-cache traffic (embeddings, images, ...). An unknown call type is kept."""
    return not call_type or str(call_type) in CALL_FORMAT


def _call_id(kwargs: dict[str, Any]) -> str:
    return str(kwargs.get("litellm_call_id") or (kwargs.get("litellm_params") or {}).get("litellm_call_id") or "")


def _provider_usage(kwargs: dict[str, Any], response_obj: Any, fmt: str) -> Usage | None:
    raw = _loads(kwargs.get("original_response"))
    if isinstance(raw, dict):
        usage = usage_from_response(fmt, raw)
        if usage is not None:
            return usage
    # streamed: LiteLLM's own usage for the call, OpenAI-shaped with cache fields
    reported = response_obj.get("usage") if isinstance(response_obj, dict) else getattr(response_obj, "usage", None)
    data = _as_dict(reported)
    if not isinstance(data, dict):
        return None
    if "prompt_tokens" in data:
        shape = "chat"
    elif "cache_read_input_tokens" in data or fmt == "anthropic":
        shape = "anthropic"
    elif "input_tokens_details" in data:
        shape = "responses"
    else:
        shape = fmt
    return parse_usage(shape, data)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _request_format(data: Any) -> str:
    d = data or {}
    url = str((d.get("proxy_server_request") or {}).get("url") or "")
    if "/messages" in url or "anthropic_version" in d:
        return "anthropic"
    if "/responses" in url or ("input" in d and "messages" not in d):
        return "responses"
    return "chat"


def _loads(value: Any) -> Any:
    if isinstance(value, (dict, list)) or value is None:
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _as_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return obj
    for method in ("model_dump", "dict", "json"):
        fn = getattr(obj, method, None)
        if not callable(fn):
            continue
        try:
            data = fn()
        except Exception:  # foreign objects: never let recording break a call
            data = None
        if data is not None:
            return data if isinstance(data, dict) else _loads(data)
    return None


_PER_MILLION = 1_000_000
_WRITE_PRICES = (("5m", "cache_creation_input_token_cost"), ("1h", "cache_creation_input_token_cost_above_1hr"))


def _gateway_price(kwargs: dict[str, Any], prompt_tokens: int | None) -> Price | None:
    """The price LiteLLM bills this call at: its model map entry for the deployment, custom pricing from the proxy
    config included, at the tier this prompt's size falls in. None when LiteLLM has no price for the model, or no
    cache-read price to compare with."""
    logged = kwargs.get("standard_logging_object")
    if not isinstance(logged, dict):
        return None
    info = (logged.get("model_map_information") or {}).get("model_map_value")
    if not isinstance(info, dict):
        return None
    input_cost = _tiered(info, "input_cost_per_token", prompt_tokens)
    read_cost = _tiered(info, "cache_read_input_token_cost", prompt_tokens)
    if input_cost is None or read_cost is None:
        return None
    writes = {ttl: _per_million(cost) for ttl, key in _WRITE_PRICES if (cost := _tiered(info, key, prompt_tokens))}
    model = str(logged.get("model") or info.get("key") or "")  # the map key is a hash for custom-priced deployments
    return Price(model, "gateway", _per_million(input_cost), _per_million(read_cost), writes)


def _per_million(per_token: float) -> float:
    return round(per_token * _PER_MILLION, 9)  # 1e-7 per token is 0.1, not 0.09999999999999999


def _tiered(info: dict[str, Any], key: str, prompt_tokens: int | None) -> float | None:
    """`key`'s price, or its `<key>_above_<N>k_tokens` tier for the largest N this prompt exceeds."""
    price = _number(info.get(key))
    if prompt_tokens is None:
        return price
    tiers = [(int(m.group(1)), k) for k in info if (m := re.fullmatch(re.escape(key) + r"_above_(\d+)k_tokens", k))]
    for threshold, tier_key in sorted(tiers, reverse=True):
        tier_price = _number(info.get(tier_key))
        if prompt_tokens > threshold * 1000 and tier_price is not None:
            return tier_price
    return price


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _gateway_name() -> str:
    try:
        from importlib.metadata import version

        return f"litellm-{version('litellm')}"
    except Exception:
        return "litellm"


_handler: CachehopCallback | None = None


def __getattr__(name: str) -> Any:
    """`cachehop.litellm_plugin.handler`: one shared instance, created on first use (LiteLLM config.yaml)."""
    global _handler
    if name == "handler":
        if _handler is None:
            _handler = CachehopCallback()
            ledger = os.path.abspath(_handler.db_path)
            print(
                f"cachehop: recording to {ledger}; see what broke the cache with: cachehop report --db {ledger}",
                file=sys.stderr,
            )
        return _handler
    raise AttributeError(name)
