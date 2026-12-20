"""Using forge's Guardrails to gate a remote Streamable HTTP MCP server.

Demonstrates how to wrap an external keyless Streamable HTTP MCP server
(https://api.battle.training/mcp) behind ``forge.guardrails.Guardrails``:

1. Restricts the model to a read-only allowlist of MCP tools plus a local
   terminal tool (``report_summary``).
2. Enforces required steps (``get_rules`` and ``get_ladder``) before the
   model is allowed to call ``report_summary``.
3. Rejects unauthorized write tools (e.g. ``create_bot``) as ``tool_error``
   before any network call is made.

No extra dependencies required -- uses only Python's standard library
(``urllib.request``) for JSON-RPC 2.0 Streamable HTTP.

Usage:
    # Offline demo of all guardrail states (no network):
    PYTHONPATH=src python3 examples/battle_training_mcp.py --mock

    # Live keyless run against https://api.battle.training/mcp:
    PYTHONPATH=src python3 examples/battle_training_mcp.py --live
"""

from __future__ import annotations

import argparse
import json
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from forge.core.messages import MessageRole, RichMessage, ToolCallPart, ValidArguments
from forge.guardrails import CheckResult, Guardrails

DEFAULT_MCP_URL = "https://api.battle.training/mcp"

READ_ONLY_MCP_TOOLS: tuple[str, ...] = (
    "get_rules",
    "get_ladder",
    "list_matches",
    "get_match",
    "get_bot",
    "list_bots",
    "list_ladders",
)

TERMINAL_TOOL = "report_summary"
REQUIRED_STEPS: tuple[str, ...] = ("get_rules", "get_ladder")


def validate_https_url(url: str) -> str:
    """Ensure the MCP endpoint uses HTTPS with a non-empty host."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"MCP endpoint must be a valid https:// URL, got: {url!r}")
    return url


def _parse_mcp_response(raw_body: str, content_type: str) -> dict[str, Any]:
    """Parse either a plain JSON or text/event-stream MCP JSON-RPC response."""
    if "text/event-stream" in content_type.lower():
        for line in raw_body.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                payload = line[len("data:") :].strip()
                if payload:
                    return json.loads(payload)
        raise ValueError("No JSON-RPC data frame found in SSE response")
    return json.loads(raw_body)


class StreamableHttpMcpClient:
    """Minimal stdlib JSON-RPC 2.0 client for Streamable HTTP MCP servers."""

    def __init__(self, endpoint: str = DEFAULT_MCP_URL, timeout: float = 20.0) -> None:
        self.endpoint = validate_https_url(endpoint)
        self.timeout = timeout
        self.session_id: str | None = None
        self._next_id = 1

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "forge-guardrails-battle-training-example/1.0",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        request = Request(self.endpoint, data=body, headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            session_header = response.headers.get("Mcp-Session-Id")
            if session_header:
                self.session_id = session_header
            content_type = response.headers.get("Content-Type", "application/json")
            raw_body = response.read().decode("utf-8")

        data = _parse_mcp_response(raw_body, content_type)
        if "error" in data:
            raise RuntimeError(f"MCP error for {method}: {data['error']}")
        return data.get("result", {})

    def initialize(self) -> dict[str, Any]:
        return self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "forge-guardrails-example", "version": "0.1.0"},
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._rpc("tools/list")
        return list(result.get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})


def build_guardrails() -> Guardrails:
    """Build Guardrails with the read-only MCP allowlist and step enforcement."""
    return Guardrails(
        tool_names=[*READ_ONLY_MCP_TOOLS, TERMINAL_TOOL],
        required_steps=list(REQUIRED_STEPS),
        terminal_tool=TERMINAL_TOOL,
    )


def process_turn(
    guardrails: Guardrails,
    response: RichMessage,
    executor: Any,
) -> tuple[CheckResult, bool, list[str]]:
    """Run one assistant turn through Guardrails before calling MCP tools."""
    result = guardrails.check(response)
    if result.action != "execute":
        return result, False, []

    executed: list[str] = []
    outputs: list[str] = []
    for tc in result.tool_calls or []:
        args = tc.arguments.value if isinstance(tc.arguments, ValidArguments) else {}
        output = executor(tc.name, args)
        executed.append(tc.name)
        outputs.append(output)

    done = guardrails.record(executed)
    return result, done, outputs


def _mock_executor(name: str, args: dict[str, Any]) -> str:
    if name == "get_rules":
        return "Rules: 1v1 deterministic arena, 200-tick match limit."
    if name == "get_ladder":
        return "Ladder: #1 alpha-bot (1620), #2 beta-bot (1585)."
    if name == TERMINAL_TOOL:
        return f"Summary recorded: {args.get('summary', '')}"
    return f"Mock result for {name}({args})"


def run_mock() -> list[tuple[str, str, bool]]:
    """Offline demo showing step_blocked, tool_error, and valid execution."""
    guardrails = build_guardrails()
    scripted_turns = [
        (
            "Premature terminal call (skips get_rules and get_ladder)",
            RichMessage(
                MessageRole.ASSISTANT,
                [ToolCallPart(TERMINAL_TOOL, ValidArguments({"summary": "guessing"}))],
            ),
        ),
        (
            "Unauthorized write tool (not in read-only allowlist)",
            RichMessage(
                MessageRole.ASSISTANT,
                [ToolCallPart("create_bot", ValidArguments({"name": "rogue-bot"}))],
            ),
        ),
        (
            "Required step 1: get_rules",
            RichMessage(
                MessageRole.ASSISTANT,
                [ToolCallPart("get_rules", ValidArguments({}))],
            ),
        ),
        (
            "Required step 2: get_ladder",
            RichMessage(
                MessageRole.ASSISTANT,
                [ToolCallPart("get_ladder", ValidArguments({}))],
            ),
        ),
        (
            "Terminal tool: report_summary (all required steps satisfied)",
            RichMessage(
                MessageRole.ASSISTANT,
                [
                    ToolCallPart(
                        TERMINAL_TOOL,
                        ValidArguments({"summary": "Checked rules and top ladder bots."}),
                    )
                ],
            ),
        ),
    ]

    trace: list[tuple[str, str, bool]] = []
    print("=== Mock Mode: forge Guardrails + battle.training MCP ===")
    for idx, (label, msg) in enumerate(scripted_turns, 1):
        result, done, outputs = process_turn(guardrails, msg, _mock_executor)
        trace.append((label, result.action, done))
        print(f"\n{idx}. {label}")
        if result.action == "execute":
            print(f"   action=execute done={done} output={outputs[0]}")
        elif result.nudge is not None:
            print(f"   action={result.action} nudge={result.nudge.content[:90]}...")
        else:
            print(f"   action={result.action} reason={result.reason}")
    return trace


def run_live(endpoint: str = DEFAULT_MCP_URL) -> dict[str, Any]:
    """Live keyless run against the battle.training Streamable HTTP MCP server."""
    client = StreamableHttpMcpClient(endpoint=endpoint)
    client.initialize()
    tools = client.list_tools()
    tool_names = [t.get("name", "") for t in tools]
    print(f"=== Live Mode: {client.endpoint} ===")
    print(f"Discovered {len(tool_names)} MCP tools (allowlisted: {len(READ_ONLY_MCP_TOOLS)})")

    guardrails = build_guardrails()
    captured: dict[str, str] = {}

    def live_executor(name: str, args: dict[str, Any]) -> str:
        if name == TERMINAL_TOOL:
            return f"Summary: {args.get('summary', '')}"
        res = client.call_tool(name, args)
        content = res.get("content", [])
        text = content[0].get("text", "") if content and isinstance(content[0], dict) else str(res)
        captured[name] = text
        return text[:160].replace("\n", " ")

    turns = [
        RichMessage(MessageRole.ASSISTANT, [ToolCallPart("get_rules", ValidArguments({}))]),
        RichMessage(MessageRole.ASSISTANT, [ToolCallPart("get_ladder", ValidArguments({}))]),
        RichMessage(
            MessageRole.ASSISTANT,
            [
                ToolCallPart(
                    TERMINAL_TOOL,
                    ValidArguments(
                        {
                            "summary": (
                                f"Verified {len(tool_names)} live MCP tools, "
                                "fetched rules and ladder."
                            )
                        }
                    ),
                )
            ],
        ),
    ]

    done = False
    for idx, msg in enumerate(turns, 1):
        result, done, outputs = process_turn(guardrails, msg, live_executor)
        print(f"{idx}. action={result.action} done={done} -> {outputs[0] if outputs else ''}")

    return {
        "endpoint": client.endpoint,
        "tool_count": len(tool_names),
        "done": done,
        "captured_keys": sorted(captured.keys()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate the battle.training Streamable HTTP MCP server with forge Guardrails."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mock",
        action="store_true",
        help="Run offline demo covering step_blocked, tool_error, and valid execution.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run live keyless calls against https://api.battle.training/mcp.",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_MCP_URL,
        help=f"HTTPS MCP endpoint (default: {DEFAULT_MCP_URL}).",
    )
    args = parser.parse_args(argv)

    if args.live:
        run_live(endpoint=args.endpoint)
    else:
        run_mock()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
