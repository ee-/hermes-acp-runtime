"""End-to-end tests for hermes-acp-runtime using a fake stdio ACP server."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("hermes_acp_runtime", _ROOT / "__init__.py")
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["hermes_acp_runtime"] = mod
_SPEC.loader.exec_module(mod)


FAKE_ACP_SERVER = """
import json, os, sys, time

mode = sys.argv[1]
for raw in sys.stdin:
    msg = json.loads(raw)
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-1"}}), flush=True)
    elif method == "session/prompt":
        if mode == "hang":
            time.sleep(30)
        text = msg["params"]["prompt"][0]["text"]
        # Emit a permission prompt and verify the runtime cancels it.
        print(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "session/request_permission", "params": {}}), flush=True)
        perm = json.loads(sys.stdin.readline())
        assert perm["result"]["outcome"]["outcome"] == "cancelled"
        # Emit a non-JSON diagnostic line and a notification with null params to verify resilience.
        print("diagnostic line on stdout", flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": None}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "other/event", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "IGNORED"}}}}), flush=True)
        # Emit thought chunk, tool call with locations/toolCallId, and completion.
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking..."}}
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "kind": "search", "title": "tool", "locations": [{"path": "a.py"}, {"path": "b.py"}]}
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-1", "kind": "search", "status": "completed"}
        }}), flush=True)
        leaked = os.environ.get("HERMES_SECRET_SHOULD_NOT_LEAK", "clean")
        chunk = f"[{os.getcwd()}|{leaked}] {text}\\n"
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": chunk}}
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
"""


def _write_fake_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_acp.py"
    script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
    return script


def _make_ctx(
    *,
    user_message="inspect auth.py",
    cwd="",
    is_subagent=True,
    config=None,
    steers=None,
    interrupted_fn=None,
):
    deltas: list[str] = []
    progress: list[tuple] = []
    queue = list(steers or [])
    ctx = mod.TurnRuntimeContext(
        user_message=user_message,
        cwd=cwd,
        session_id="sess-1",
        task_id="task-1",
        profile_name="expert",
        is_subagent=is_subagent,
        config=config or {},
        emit_delta=deltas.append,
        emit_tool_progress=lambda *a, **kw: progress.append((a, kw)),
        drain_steer=lambda: queue.pop(0) if queue else None,
        is_interrupted=interrupted_fn or (lambda: False),
    )
    return ctx, deltas, progress


def test_happy_path_streams_steers_and_isolates_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_SECRET_SHOULD_NOT_LEAK", "top-secret")
    server = _write_fake_server(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()

    ctx, deltas, progress = _make_ctx(
        user_message="first",
        cwd=str(repo),
        steers=["second"],
        config={
            "command": [sys.executable, str(server), "ok"],
            "permissions": "deny",
            "prompt_prefix": "PREFIX: ",
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)

    assert res.failed is False
    assert res.interrupted is False
    assert res.exit_reason == "text_response(acp_session)"
    assert "PREFIX: first" in res.response
    assert "second" in res.response
    assert "top-secret" not in res.response
    assert "|clean]" in res.response
    assert str(repo.resolve()) in res.response
    assert len(deltas) == 2
    assert [p[0][0] for p in progress] == ["_thinking", "tool.started", "tool.completed"] * 2
    started = [p for p in progress if p[0][0] == "tool.started"][0]
    assert started[0][1] == "search"
    assert started[0][2] == "a.py, b.py"
    assert started[1].get("call_id") == "tc-1"


def test_home_or_root_cwd_uses_tempdir(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        cwd=str(Path.home()),
        config={"command": [sys.executable, str(server), "ok"]},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is False
    assert f"[{Path.home().resolve()}|" not in res.response


def test_delegation_only_blocks_direct_chat():
    ctx, _, _ = _make_ctx(
        is_subagent=False,
        config={"delegation_only": True, "delegation_only_message": "use delegate_task"},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is False
    assert res.exit_reason == "worker_only_profile"
    assert res.response == "use delegate_task"


def test_timeout_kills_hung_subprocess(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "hang"], "timeout_seconds": 0.4},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_task_failed"
    assert "TimeoutError" in res.response


def test_interrupt_stops_subprocess(tmp_path):
    server = _write_fake_server(tmp_path)
    checks = 0

    def _interrupted():
        nonlocal checks
        checks += 1
        return checks >= 2

    ctx, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "hang"], "timeout_seconds": 10},
        interrupted_fn=_interrupted,
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.interrupted is True
    assert res.exit_reason == "interrupted"


def test_config_validation_rejects_bad_settings():
    rt = mod.AcpSessionRuntime()
    ctx_no_cmd, _, _ = _make_ctx(config={})
    assert rt.run_turn(ctx_no_cmd).exit_reason == "acp_config_error"

    ctx_bad_perm, _, _ = _make_ctx(config={"command": ["echo"], "permissions": "allow"})
    assert rt.run_turn(ctx_bad_perm).exit_reason == "acp_config_error"

    ctx_bad_msg, _, _ = _make_ctx(user_message="", config={"command": ["echo"]})
    assert rt.run_turn(ctx_bad_msg).exit_reason == "acp_invalid_input"


def test_register_calls_plugin_context():
    seen = []

    class _Ctx:
        def register_turn_runtime_provider(self, provider):
            seen.append(provider)

    mod.register(_Ctx())
    assert len(seen) == 1
    assert seen[0].name == "acp_session"
