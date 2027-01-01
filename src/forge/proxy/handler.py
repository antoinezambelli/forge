"""Request handler — the bridge between HTTP and run_inference."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from forge._backend_profiles import ClientAdapter, ModelCatalog
from forge.clients.base import (
    LLMClient,
    RequestMetadata,
    TokenUsage,
    _capture_usage,
    redact_auth_headers,
)
from forge.context.manager import ContextManager
from forge.context.observations import ContextSession
from forge.core.inference import (
    _sync_token_count,
    run_inference,
)
from forge.core.reasoning import (
    DEFAULT_REASONING_REPLAY,
    ReasoningReplay,
    validate_reasoning_replay,
)
from forge.core.workflow import ToolDefinition
from forge.core.messages import ConversationState, ReasoningPart, RichMessage, ToolCallPart, TextPart
from forge.errors import (
    BackendDiscoveryError,
    BackendError,
    MissingModelError,
    ToolCallError,
)
from forge.guardrails import ErrorTracker, ResponseValidator
from forge.proxy.auth import resolve_inbound_credential
from forge.proxy.convert import (
    openai_to_messages,
    reply_to_openai,
    reply_to_sse_events,
    text_response_to_openai,
    text_to_sse_events,
)
from forge.proxy.convert_anthropic import (
    anthropic_to_messages,
    anthropic_tools_to_definitions,
    reply_to_anthropic,
    reply_to_anthropic_sse,
    text_response_to_anthropic,
    text_to_anthropic_sse,
)
from forge.tools.respond import RESPOND_TOOL_NAME, respond_definition

logger = logging.getLogger("forge.proxy")


# OpenAI-compatible sampling fields plumbed from inbound to the client.
# llama-server / Ollama accept these as top-level body / options fields.
# Anthropic ignores them. ``chat_template_kwargs`` is a nested dict of
# Jinja template variables (e.g. {"reasoning_effort": "high"}) — passed
# through as part of ``sampling``; clients that don't understand it drop it.
# Everything else in the inbound body rides through via ``passthrough`` —
# the client merges it into its outbound body verbatim.
_SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
    "seed",
    "chat_template_kwargs",
)

# Body fields forge owns and reasons about — never go into passthrough.
_FORGE_OWNED = frozenset({"messages", "tools", "stream", "stream_options", "system"})


@dataclass
class RequestFacts:
    """Facts owned by one HTTP request and discarded when that call completes."""

    model_catalog: ModelCatalog | None = None
    effective_model: Any | None = None
    session: ContextSession | None = None
    reporting_eligible: bool = True
    completed: bool = False
    usage: TokenUsage | None = None


def observe_request_context(
    body: dict[str, Any],
    headers: dict[str, str],
    facts: RequestFacts,
) -> None:
    """Extract neutral session and caller classification without consuming wire data."""

    claude_session = headers.get("x-claude-code-session-id")
    litellm_session = body.get("litellm_session_id")
    if isinstance(claude_session, str) and claude_session.strip():
        facts.session = ContextSession(claude_session, "claude_code")
    elif isinstance(litellm_session, str) and litellm_session.strip():
        facts.session = ContextSession(litellm_session, "litellm")
    else:
        facts.session = None

    facts.reporting_eligible = not any(
        isinstance(headers.get(name), str) and bool(headers[name].strip())
        for name in (
            "x-claude-code-agent-id",
            "x-claude-code-parent-agent-id",
        )
    )


@dataclass
class LazyDiscovery:
    """Process-lifetime success latch for unmanaged unpinned vLLM identity."""

    done: bool = False


CatalogFetcher = Callable[[dict[str, str]], Awaitable[ModelCatalog]]


async def run_lazy_discovery(
    client: LLMClient,
    lazy_discovery: LazyDiscovery | None,
    inbound_headers: dict[str, str],
    fetch_catalog: CatalogFetcher | None,
    request_facts: RequestFacts,
) -> None:
    """Adopt an unmanaged served identity once, leaving context policy untouched."""
    if lazy_discovery is None or lazy_discovery.done:
        return
    if fetch_catalog is None:
        raise BackendDiscoveryError(status_code=None)
    try:
        catalog = await fetch_catalog(inbound_headers)
    except BackendError as exc:
        raise BackendDiscoveryError(status_code=exc.status_code) from exc

    # Identity selection has its own failure policy: an unusable first row is
    # fatal here even though later entries remain valid context facts. The
    # await-free mutation/latch block keeps model and sampling key atomic while
    # retaining lock-free, duplicate-safe concurrent first discovery.
    served_id = catalog.first_served_id
    if served_id is None:
        raise BackendDiscoveryError(status_code=None)
    client._set_model_identity(served_id)  # type: ignore[attr-defined]
    request_facts.model_catalog = catalog
    lazy_discovery.done = True


def _extract_sampling(body: dict[str, Any]) -> dict[str, Any] | None:
    """Pull recognized sampling fields out of the inbound request body.

    Returns None if the body carries no sampling fields, matching the
    "no overrides; use client instance state" path in the clients.
    """
    extracted = {f: body[f] for f in _SAMPLING_FIELDS if f in body}
    return extracted or None


def _extract_passthrough(body: dict[str, Any]) -> dict[str, Any] | None:
    """Pull non-forge-owned, non-sampling fields for the passthrough channel.

    Everything that isn't ``messages``/``tools``/``stream``/``system`` and
    isn't already in the sampling extraction flows to the outbound body
    unchanged. Lets the proxy honor user-set ``max_tokens``, ``stop``,
    ``tool_choice``, ``model``, etc. without forge needing to enumerate
    every supported field.
    """
    extras = {
        k: v
        for k, v in body.items()
        if k not in _FORGE_OWNED and k not in _SAMPLING_FIELDS
    }
    return extras or None


def validate_request_model(
    body: dict[str, Any],
    client: LLMClient,
    client_adapter: ClientAdapter,
) -> None:
    """Validate request-local model requirements before response headers."""
    if client_adapter != ClientAdapter.ANTHROPIC:
        return
    model = client.model if client.model not in (None, "") else body.get("model")
    if model in (None, ""):
        raise MissingModelError()


def resolve_effective_model(
    body: dict[str, Any],
    client: LLMClient,
    client_adapter: ClientAdapter,
) -> Any:
    """Resolve the exact adapter-selected model sent downstream.

    Anthropic-shaped downstreams may be request-routed: a configured client
    model is a pin, otherwise the inbound model remains request-local. vLLM
    and Ollama always use their configured/discovered client identity. Generic
    llama-shaped requests retain an inbound identity and otherwise fall back
    to the configured client identity.
    """
    if client_adapter in (ClientAdapter.VLLM, ClientAdapter.OLLAMA):
        return client.model
    if client_adapter != ClientAdapter.ANTHROPIC:
        return body["model"] if "model" in body else client.model

    model = client.model if client.model not in (None, "") else body.get("model")
    if model in (None, ""):
        raise MissingModelError()
    return model


def _extract_tool_definitions(
    request_tools: list[dict[str, Any]] | None,
) -> list[ToolDefinition]:
    """Parse OpenAI function envelopes into ordered canonical definitions."""
    if request_tools is None:
        return []
    if not isinstance(request_tools, list):
        raise ValueError("OpenAI tools must be a list")
    definitions = []
    names = set()
    for tool in request_tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Expected an OpenAI function tool")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise ValueError("OpenAI function must be a dictionary")
        definition = ToolDefinition(
            name=function.get("name"),
            description=function.get("description", ""),
            input_schema=function.get("parameters", {}),
            extra_fields={
                key: value
                for key, value in function.items()
                if key not in {"name", "description", "parameters", "input_schema"}
            },
        )
        if definition.name in names:
            raise ValueError(f"Duplicate tool name '{definition.name}'")
        names.add(definition.name)
        definitions.append(definition)
    return definitions


def _extract_tool_names(tool_definitions: list[ToolDefinition]) -> list[str]:
    """Get tool names from specs."""
    return [s.name for s in tool_definitions]


class _RequestInputError(ValueError):
    """Invalid caller messages or tool definitions, before backend dispatch."""


@dataclass
class _PreparedRequest:
    state: ConversationState
    tools: list[ToolDefinition]
    extra_headers: dict[str, str] | None


def _prepare_request(
    body: dict[str, Any],
    client: LLMClient,
    client_adapter: ClientAdapter,
    *,
    protocol: str = "openai",
    headers: dict[str, str] | None = None,
    backend_protocol: str = "openai",
    backend_api_key_present: bool = False,
) -> _PreparedRequest:
    """Apply pure model/auth checks, then decode one request's model input."""
    validate_request_model(body, client, client_adapter)
    extra_headers = resolve_inbound_credential(
        headers,
        source_protocol=protocol,
        target_protocol=backend_protocol,
        backend_api_key_present=backend_api_key_present,
    )
    messages = body.get("messages", [])
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise _RequestInputError("messages must be a list of objects")
    try:
        if protocol == "anthropic":
            state = anthropic_to_messages(messages, body.get("system"))
            tools = anthropic_tools_to_definitions(body.get("tools"))
        else:
            state = openai_to_messages(messages)
            tools = _extract_tool_definitions(body.get("tools"))
    except (ValueError, TypeError, AttributeError) as exc:
        raise _RequestInputError(str(exc)) from exc
    return _PreparedRequest(state, tools, extra_headers)


async def handle_chat_completions(
    body: dict[str, Any],
    client: LLMClient,
    context_manager: ContextManager,
    client_adapter: ClientAdapter,
    prepared: _PreparedRequest,
    max_retries: int = 3,
    max_tool_errors: int = 2,
    rescue_enabled: bool = True,
    inject_respond_tool: bool = False,
    protocol: Literal["openai", "anthropic"] = "openai",
    reasoning_replay: ReasoningReplay = DEFAULT_REASONING_REPLAY,
    headers: dict[str, str] | None = None,
    backend_protocol: str = "openai",
    lazy_discovery: LazyDiscovery | None = None,
    request_facts: RequestFacts | None = None,
    catalog_fetcher: CatalogFetcher | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Handle an inbound completions request.

    Consumes prepared canonical model input, runs inference with
    guardrails, and converts the result back to the inbound protocol's
    shape.

    Args:
        body: Parsed JSON request body.
        client: The forge LLM client for the backend.
        context_manager: Shared usage observation/policy primitive. Proxy
            supplies ``NoCompact`` and never mutates caller history by budget.
        max_retries: Max consecutive retries for bad responses.
        max_tool_errors: Max consecutive tool-call errors (malformed args).
        rescue_enabled: Whether to attempt rescue parsing.
        inject_respond_tool: When True and the client request supplies tools,
            inject forge's synthetic respond() tool so the model stays in
            tool-calling mode (the call is stripped from the outbound
            response). Default False; without injection, tool handling remains
            the selected adapter's ordinary clean-path preservation or
            conversion behavior.
        protocol: Inbound wire format. ``openai`` for
            ``/v1/chat/completions``; ``anthropic`` for ``/v1/messages``.
        reasoning_replay: How much captured reasoning to replay to the
            backend and expose to clients.
        headers: Inbound request headers (lowercased keys). The one credential
            identity among them is forwarded; an equivalent two-slot auth pair
            is preserved for same-protocol traffic and rendered once in the
            backend's canonical slot across protocols. Native Anthropic traffic
            also retains its API version; other inbound headers are not forwarded.
        backend_protocol: Wire protocol of the backend (relocation target):
            ``openai`` or ``anthropic``.
        client_adapter: Normalized private adapter policy supplied by the
            selected backend profile.
        prepared: Request-local model input and credentials from _prepare_request.

    Returns:
        If stream=false: a single response dict (protocol-shaped).
        If stream=true: a list of SSE event dicts (protocol-shaped).
    """
    reasoning_replay = validate_reasoning_replay(reasoning_replay)
    request_facts = request_facts or RequestFacts()
    observe_request_context(body, headers or {}, request_facts)
    is_stream = body.get("stream", False)
    extra_headers = prepared.extra_headers
    if extra_headers:
        # Redacted: the header NAME (which slot carried the credential) with the
        # value masked wholesale. Never log a raw secret, not even a prefix.
        logger.debug(
            "forwarding inbound credential to backend: %s",
            redact_auth_headers(extra_headers),
        )
    if protocol == "anthropic" and backend_protocol == "anthropic":
        # Keep the native API contract request-local, including guardrail
        # retries. Missing versions use the Anthropic client's old default.
        for name, value in (headers or {}).items():
            if name.lower() == "anthropic-version":
                extra_headers = {**(extra_headers or {}), "anthropic-version": value}
                break

    # Deferred external-mode backend discovery runs once on the
    # first request, before BOTH dispatch paths. The proxy may also run this
    # earlier (before flushing a streaming response's headers) so a discovery
    # failure surfaces as a real HTTP status; in that case this is a no-op
    # (already latched).
    await run_lazy_discovery(
        client,
        lazy_discovery,
        headers or {},
        catalog_fetcher,
        request_facts,
    )
    if request_facts.effective_model is None:
        request_facts.effective_model = resolve_effective_model(
            body,
            client,
            client_adapter,
        )
    model_name = request_facts.effective_model

    # Each HTTP call supplies a standalone transcript. Exact usage left by the
    # preceding request is not an observation of this request; request-scoped
    # Proxy publication is handled separately.
    context_manager.invalidate_usage()

    state, tool_definitions = prepared.state, prepared.tools
    if protocol == "anthropic":
        # Native extras enter metadata directly, before backend selection.
        sampling = None
        extras = {
            k: v for k, v in body.items() if k not in _FORGE_OWNED and k != "model"
        }
    else:
        sampling = _extract_sampling(body)
        extras = _extract_passthrough(body) or {}
        extras.pop("model", None)
    metadata = RequestMetadata(
        model_name, sampling, extras, extra_headers, protocol, reasoning_replay
    )

    # Optionally inject the respond tool (default off). When on, the model
    # calls respond(message="...") instead of producing bare text, keeping it
    # in tool-calling mode where guardrails apply. The respond call is
    # stripped from the outbound response — the client never sees it.
    if (
        inject_respond_tool
        and tool_definitions
        and not any(s.name == RESPOND_TOOL_NAME for s in tool_definitions)
    ):
        respond = respond_definition()
        tool_definitions.append(respond)

    tool_names = _extract_tool_names(tool_definitions)

    # No tools → plain chat completion, no guardrails needed.
    # Forward to backend and return the response directly.
    if not tool_definitions:
        logger.info("No tools in request, passing through to backend")
        request = client.render_request(
            state, tool_definitions if body.get("tools") is not None else None, metadata
        )
        with _capture_usage() as usage_capture:
            response = await client.send(request)
        state.messages.append(response)
        usage = usage_capture.usage
        _sync_token_count(usage, context_manager)
        request_facts.usage = usage
        request_facts.completed = True
        # A plain chat may include reasoning, but never expose unsolicited calls.
        parts = [p for p in response.parts if isinstance(p, (TextPart, ReasoningPart))]
        visible = RichMessage(response.role, parts)
        visible.finish_reason = response.finish_reason
        return _emit_reply(
            visible, model_name, protocol, is_stream, usage, reasoning_replay
        )

    # Set up guardrails
    validator = ResponseValidator(tool_names, rescue_enabled=rescue_enabled)
    error_tracker = ErrorTracker(
        max_retries=max_retries, max_tool_errors=max_tool_errors
    )

    # Run the shared guardrail inference path; Proxy supplies NoCompact.
    try:
        result = await run_inference(
            state=state,
            client=client,
            context_manager=context_manager,
            validator=validator,
            error_tracker=error_tracker,
            tool_definitions=tool_definitions,
            metadata=metadata,
        )
    except ToolCallError as exc:
        # Retries exhausted — the model kept returning text instead of tool
        # calls. Return the last text response to the client rather than an
        # error. The client's own agentic loop can decide what to do.
        raw = exc.raw_response or ""
        logger.warning("Retries exhausted, passing through text: %.120s", raw)
        usage = getattr(exc, "usage", None)
        request_facts.usage = usage
        request_facts.completed = True
        return _emit_text(
            raw,
            model_name,
            protocol,
            is_stream,
            usage=usage,
            finish_reason=getattr(exc, "finish_reason", None),
        )

    # run_inference returns None when max_attempts exhausted
    if result is None:
        return _emit_text("", model_name, protocol, is_stream)

    reply = result.response
    tool_calls = reply.tool_calls
    usage = result.usage
    request_facts.usage = usage
    request_facts.completed = True

    if any(tc.name != RESPOND_TOOL_NAME for tc in tool_calls):
        parts = [
            p for p in reply.parts
            if not isinstance(p, ToolCallPart) or p.name != RESPOND_TOOL_NAME
        ]
    elif tool_calls:
        # Replace the first respond() in place; only its message is visible text.
        logger.info("Stripping respond() call, returning as text")
        first = tool_calls[0]
        answer = TextPart(first.arguments.value.get("message", ""))
        parts = [
            answer if p is first else p for p in reply.parts
            if p is first or isinstance(p, ReasoningPart)
        ]
    else:
        return _emit_text("", model_name, protocol, is_stream, usage=usage)

    visible = RichMessage(reply.role, parts)
    visible.finish_reason = reply.finish_reason
    return _emit_reply(
        visible, model_name, protocol, is_stream, usage, reasoning_replay
    )


def _emit_text(
    text: str,
    model: str,
    protocol: str,
    is_stream: bool,
    usage: Any | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Protocol-aware text response emitter."""
    if protocol == "anthropic":
        if is_stream:
            return text_to_anthropic_sse(
                text, model=model, usage=usage, finish_reason=finish_reason
            )
        return text_response_to_anthropic(
            text, model=model, usage=usage, finish_reason=finish_reason
        )
    if is_stream:
        return text_to_sse_events(
            text, model=model, usage=usage, finish_reason=finish_reason
        )
    return text_response_to_openai(
        text, model=model, usage=usage, finish_reason=finish_reason
    )


def _emit_reply(
    reply: RichMessage,
    model: str,
    protocol: str,
    is_stream: bool,
    usage: Any | None = None,
    reasoning_replay: ReasoningReplay = DEFAULT_REASONING_REPLAY,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Render a successful reply without flattening its reasoning into text."""
    if protocol == "anthropic":
        if is_stream:
            return reply_to_anthropic_sse(
                reply,
                model=model,
                usage=usage,
                reasoning_replay=reasoning_replay,
            )
        return reply_to_anthropic(
            reply,
            model=model,
            usage=usage,
            reasoning_replay=reasoning_replay,
        )
    if is_stream:
        return reply_to_sse_events(
            reply,
            model=model,
            usage=usage,
            reasoning_replay=reasoning_replay,
        )
    return reply_to_openai(
        reply,
        model=model,
        usage=usage,
        reasoning_replay=reasoning_replay,
    )
