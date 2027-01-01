"""Proxy should preserve a backend length stop for text answers."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from forge._backend_profiles import ClientAdapter
from forge.clients.anthropic import AnthropicClient
from forge.clients.llamafile import LlamafileClient
from forge.context.manager import ContextManager
from forge.context.strategies import NoCompact
from tests.canonical import handle_chat_completions

pytestmark = pytest.mark.usefixtures("mock_httpx_client_constructor")


def _context_manager():
    return ContextManager(strategy=NoCompact(), budget_tokens=8192)


def _llama_client(finish_reason="length", content="Step 1: open the file. Step 2: ch"):
    client = LlamafileClient(
        gguf_path="configured.gguf", base_url="http://test:8080/v1", mode="native"
    )
    client._http = AsyncMock()
    client._http.headers = {}
    response = MagicMock()
    response.status_code = 200
    response.text = ""
    response.json.return_value = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ]
    }
    client._http.post.return_value = response
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_length_finish_reason_is_preserved_for_openai_clients(stream):
    body = {"messages": [{"role": "user", "content": "How?"}], "max_tokens": 9}
    if stream:
        body["stream"] = True
    result = await handle_chat_completions(
        body,
        _llama_client("length"),
        _context_manager(),
        client_adapter=ClientAdapter.LLAMAFILE,
    )
    if stream:
        assert result[-1]["choices"][0]["finish_reason"] == "length"
    else:
        assert result["choices"][0]["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_normal_stop_stays_stop():
    result = await handle_chat_completions(
        {"messages": [{"role": "user", "content": "How?"}]},
        _llama_client("stop"),
        _context_manager(),
        client_adapter=ClientAdapter.LLAMAFILE,
    )
    assert result["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_length_stop_is_preserved_for_anthropic_clients(stream):
    client = AnthropicClient(model="claude", api_key="test")
    payload = {
        "content": [{"type": "text", "text": "Step 1: open the file. Step 2: ch"}],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 3, "output_tokens": 9},
    }
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = payload
    client._request = MagicMock()
    client._request.return_value.__aenter__ = AsyncMock(return_value=response)
    client._request.return_value.__aexit__ = AsyncMock(return_value=False)

    body = {
        "messages": [{"role": "user", "content": "How?"}],
        "max_tokens": 9,
    }
    if stream:
        body["stream"] = True
    result = await handle_chat_completions(
        body,
        client,
        _context_manager(),
        client_adapter=ClientAdapter.ANTHROPIC,
        protocol="anthropic",
    )
    if stream:
        delta = next(event for event in result if event["type"] == "message_delta")
        assert delta["delta"]["stop_reason"] == "max_tokens"
    else:
        assert result["stop_reason"] == "max_tokens"


@pytest.mark.asyncio
async def test_truncated_text_with_tools_keeps_length_after_retries():
    body = {
        "messages": [{"role": "user", "content": "How?"}],
        "max_tokens": 9,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    }
    result = await handle_chat_completions(
        body,
        _llama_client("length"),
        _context_manager(),
        client_adapter=ClientAdapter.LLAMAFILE,
    )
    assert result["choices"][0]["finish_reason"] == "length"
