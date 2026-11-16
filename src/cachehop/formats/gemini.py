"""Gemini generateContent: systemInstruction, then function declarations, then contents.

A request that names an explicit cache (`cachedContent`) keeps part of its prompt server-side.
"""

from __future__ import annotations

from typing import Any

from cachehop.formats._common import as_dict, as_list, hashed, message_blocks, params_of
from cachehop.prompt import Block, Prompt, make_block

__all__ = ["parse"]


def parse(body: dict[str, Any], *, engine: bool = False) -> Prompt:
    blocks: list[Block] = []
    instruction = body.get("systemInstruction") or body.get("system_instruction")
    if instruction:
        blocks.append(make_block("system", "system", instruction, src=0))
    for i, tool in enumerate(as_list(body.get("tools"))):
        if not isinstance(tool, dict):
            continue
        declarations = tool.get("functionDeclarations") or tool.get("function_declarations") or [tool]
        for j, declaration in enumerate(as_list(declarations)):
            name = as_dict(declaration).get("name") or "tool"
            blocks.append(make_block("tools", str(name), declaration, src=i * 1000 + j))
    for i, content in enumerate(as_list(body.get("contents"))):
        if isinstance(content, dict):
            blocks.extend(message_blocks(str(content.get("role") or "user"), as_list(content.get("parts")), i))
    return Prompt(
        fmt="gemini",
        model=str(body.get("model") or ""),
        blocks=blocks,
        cached_content=hashed(body.get("cachedContent") or body.get("cached_content")),
        params=params_of(body),
    )
