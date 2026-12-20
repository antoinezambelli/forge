"""Offline unit tests for examples/battle_training_mcp.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "battle_training_mcp.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("battle_training_mcp", _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_https_url():
    mod = _load_example()
    assert mod.validate_https_url("https://api.battle.training/mcp") == (
        "https://api.battle.training/mcp"
    )
    with pytest.raises(ValueError):
        mod.validate_https_url("http://api.battle.training/mcp")
    with pytest.raises(ValueError):
        mod.validate_https_url("https://")


def test_parse_mcp_response_json_and_sse():
    mod = _load_example()
    assert mod._parse_mcp_response('{"jsonrpc":"2.0","result":{"ok":true}}', "application/json") == {
        "jsonrpc": "2.0",
        "result": {"ok": True},
    }
    sse = 'event: message\ndata: {"jsonrpc":"2.0","result":{"tools":[]}}\n\n'
    assert mod._parse_mcp_response(sse, "text/event-stream") == {
        "jsonrpc": "2.0",
        "result": {"tools": []},
    }


def test_run_mock_enforces_steps_and_allowlist():
    mod = _load_example()
    trace = mod.run_mock()
    actions = [action for _, action, _ in trace]
    dones = [done for _, _, done in trace]
    assert actions == ["step_blocked", "tool_error", "execute", "execute", "execute"]
    assert dones == [False, False, False, False, True]
