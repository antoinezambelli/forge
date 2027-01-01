"""Semantic reply parsers, shared by buffered and streamed backend replies."""

import json

from forge.clients.base import ChunkType, StreamChunk
from forge.core.codecs import openai_message, anthropic_message
from forge.core.messages import RichMessage, TextPart, ReasoningPart, MessageRole
from forge.core.reasoning import REASONING_MESSAGE_FIELDS
from forge.errors import BackendError
from forge.prompts.think_tags import extract_think_tags


def openai_reply(
    message: dict, *, capture_reasoning: bool = True, ollama: bool = False,
    finish_reason: str | None = None,
) -> RichMessage:
    value = dict(message)
    value["role"] = "assistant"
    if ollama and "thinking" in value:
        value["reasoning_content"] = value.pop("thinking")
    for key in REASONING_MESSAGE_FIELDS:
        if value.get(key) is not None and not isinstance(value[key], str):
            raise BackendError(500, f"reasoning field {key!r} is not a string")
    value = {
        k: v
        for k, v in value.items()
        if k not in REASONING_MESSAGE_FIELDS or v not in (None, "")
    }
    reply = openai_message(value, imported=False, native_arguments=ollama)
    for part in list(reply.parts):
        if isinstance(part, TextPart):
            thinking, text = extract_think_tags(part.text)
            part.text = text
            if (
                thinking
                and capture_reasoning
                and not any(
                    isinstance(p, ReasoningPart) and p.text for p in reply.parts
                )
            ):
                reply.parts.insert(
                    0, ReasoningPart(thinking, field_name="reasoning_content")
                )
    if not capture_reasoning:
        reply.parts = [p for p in reply.parts if not isinstance(p, ReasoningPart)]
    if finish_reason is not None:
        reply.finish_reason = finish_reason
    return reply


def anthropic_reply(message: dict) -> RichMessage:
    reply = anthropic_message(
        {"role": "assistant", "content": message["content"]}, imported=False
    )
    stop_reason = message.get("stop_reason")
    if isinstance(stop_reason, str):
        reply.finish_reason = stop_reason
    return reply


def text_reply(content: str) -> RichMessage:
    return RichMessage(MessageRole.ASSISTANT, [TextPart(content)])


async def openai_stream(
    response, record_usage, *, capture_reasoning=True, emit_tool_deltas=True
):
    """Accumulate supported deltas and parse FINAL with the buffered codec."""
    content = ""
    reasoning = {}
    calls = {}
    finish_reason = None
    async for line in response.aiter_lines():
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        record_usage(chunk)
        choices = chunk.get("choices") or []
        if not choices:
            continue
        reason = choices[0].get("finish_reason")
        if isinstance(reason, str) and reason:
            finish_reason = reason
        delta = choices[0].get("delta", {})
        if delta.get("content"):
            content += delta["content"]
            yield StreamChunk(ChunkType.TEXT_DELTA, content=delta["content"])
        for key in REASONING_MESSAGE_FIELDS:
            if delta.get(key) is not None:
                if not isinstance(delta[key], str):
                    raise BackendError(
                        500, f"streamed reasoning field {key!r} is not a string"
                    )
                reasoning[key] = reasoning.get(key, "") + delta[key]
        for call in delta.get("tool_calls") or []:
            slot = calls.setdefault(
                call.get("index", 0), {"function": {"name": "", "arguments": ""}}
            )
            fn = call.get("function", {})
            slot["function"]["name"] += fn.get("name") or ""
            if fn.get("arguments") is not None:
                argument_delta = (
                    fn["arguments"]
                    if isinstance(fn["arguments"], str)
                    else json.dumps(fn["arguments"])
                )
                slot["function"]["arguments"] += argument_delta
                if emit_tool_deltas:
                    yield StreamChunk(
                        ChunkType.TOOL_CALL_DELTA,
                        content=argument_delta,
                    )
    message = {"content": content, **reasoning}
    if calls:
        message["tool_calls"] = [calls[k] for k in sorted(calls)]
    reply = openai_reply(
        message, capture_reasoning=capture_reasoning, finish_reason=finish_reason
    )
    yield StreamChunk(ChunkType.FINAL, response=reply)
