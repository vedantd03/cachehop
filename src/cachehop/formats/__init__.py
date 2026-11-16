"""Parse a request body, in any of five wire formats, into the prefix a provider caches.

anthropic  tools, system, messages
chat       tools, opening system/developer messages, messages
responses  tools, instructions, input items
gemini     systemInstruction, function declarations, contents
converse   toolConfig.tools, system, messages
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cachehop.formats import anthropic, chat, converse, gemini, responses
from cachehop.formats.detect import FORMATS, detect, model_from_path
from cachehop.prompt import Prompt

__all__ = ["FORMATS", "detect", "model_from_path", "parse"]

_PARSERS: dict[str, Callable[..., Prompt]] = {
    "anthropic": anthropic.parse,
    "chat": chat.parse,
    "responses": responses.parse,
    "gemini": gemini.parse,
    "converse": converse.parse,
}


def parse(body: dict[str, Any], fmt: str | None = None, *, path: str | None = None, engine: bool = False) -> Prompt:
    """Parse `body` into a Prompt in provider prefix order.

    `fmt` overrides detection. `engine` marks a self-hosted engine (vLLM, SGLang, Ollama) behind an OpenAI Chat API,
    whose chat template renders the system prompt before the tools."""
    fmt = fmt or detect(body, path)
    if fmt not in _PARSERS:
        raise ValueError(f"unknown wire format {fmt!r}; expected one of {', '.join(FORMATS)}")
    prompt = _PARSERS[fmt](body, engine=engine)
    if not prompt.model:
        prompt.model = model_from_path(path)
    return prompt
