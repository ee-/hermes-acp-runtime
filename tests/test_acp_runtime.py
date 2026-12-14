"""End-to-end tests for hermes-acp-runtime using a fake stdio ACP server."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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
if mode == "crash":
    print("fatal startup error on stderr", file=sys.stderr, flush=True)
    sys.exit(2)

session_mode = None
extra_dirs = []
for raw in sys.stdin:
    msg = json.loads(raw)
    mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        if mode == "hang-startup":
            print("booting slowly", file=sys.stderr, flush=True)
            time.sleep(30)
        caps = {"sessionCapabilities": {"additionalDirectories": {}}} if mode == "worktree" else {}
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": caps}}), flush=True)
    elif method == "session/new":
        extra_dirs = msg.get("params", {}).get("additionalDirectories") or []
        servers = msg["params"]["mcpServers"]
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-1"}}), flush=True)
    elif method == "session/set_mode":
        session_mode = msg["params"]["modeId"]
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}), flush=True)
    elif method == "session/prompt":
        if mode in ("worktree", "mcp"):
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": json.dumps(servers if mode == "mcp" else extra_dirs)}}
            }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue
        if mode == "hang":
            print("stuck in turn", file=sys.stderr, flush=True)
            time.sleep(30)
        if mode == "idle-hang":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "started\\n"}}
            }}), flush=True)
            print("stalled after first chunk", file=sys.stderr, flush=True)
            time.sleep(30)
            continue
        if mode == "idle-with-partial":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "SECRET_THOUGHT"}}
            }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "partial answer\\n"}}
            }}), flush=True)
            print("stalled with partial", file=sys.stderr, flush=True)
            time.sleep(30)
            continue
        if mode == "thought-hang":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "SECRET_THOUGHT"}}
            }}), flush=True)
            time.sleep(30)
            continue
        if mode == "huge-partial":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "X" * 6000}}
            }}), flush=True)
            time.sleep(30)
            continue
        if mode in ("fail-loop", "fail-race"):
            for idx in range(3):
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": f"fail-{idx}",
                        "kind": "execute",
                        "title": "uv run pytest -q",
                        "status": "failed",
                        "rawOutput": "AssertionError: boom",
                    }
                }}), flush=True)
            if mode == "fail-race":
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done"}}
                }}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            else:
                time.sleep(30)
            continue
        if mode == "slow-progress":
            for idx in range(6):
                time.sleep(0.15)
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"step {idx}\\n"}}
                }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue
        if mode == "tool-progress":
            for idx in range(6):
                time.sleep(0.15)
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "tool_call", "toolCallId": f"tc-{idx}", "kind": "read", "title": f"read {idx}"}
                }}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "tool_call_update", "toolCallId": f"tc-{idx}", "status": "completed"}
                }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "tools done\\n"}}
            }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue
        if mode == "heartbeat":
            for _ in range(200):
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ""}}
                }}), flush=True)
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "usage_update", "used": 1, "size": 100}
                }}), flush=True)
                time.sleep(0.05)
            time.sleep(30)
        if mode == "endless-progress":
            for idx in range(1000):
                time.sleep(0.05)
                print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"tick {idx}\\n"}}
                }}), flush=True)
        if mode == "empty":
            print("no output generated", file=sys.stderr, flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue
        if mode == "deny-then-empty":
            print("sandbox warning on stderr", file=sys.stderr, flush=True)
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": 99,
                "method": "session/request_permission",
                "params": {
                    "toolCall": {
                        "name": "run_command",
                        "kind": "execute",
                        "title": "git diff origin/main...HEAD",
                        "rawInput": {"CommandLine": "git diff origin/main...HEAD"},
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
                    ],
                },
            }), flush=True)
            perm = json.loads(sys.stdin.readline())
            assert perm["result"]["outcome"] == {"outcome": "selected", "optionId": "deny"}
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue
        if mode == "deny-loop":
            for idx in range(5):
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": 100 + idx,
                    "method": "session/request_permission",
                    "params": {
                        "toolCall": {"name": "run_command", "kind": "execute", "title": f"cmd-{idx}"},
                        "options": [{"optionId": "deny", "kind": "reject_once"}],
                    },
                }), flush=True)
                sys.stdin.readline()
            time.sleep(30)
        if mode == "perm-matrix":
            outcomes = []
            for idx, kind in enumerate(("read", "execute")):
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "id": 200 + idx,
                    "method": "session/request_permission",
                    "params": {
                        "toolCall": {"name": f"tool_{kind}", "kind": kind, "title": f"do {kind}"},
                        "options": [
                            {"optionId": "allow", "kind": "allow_once"},
                            {"optionId": "deny", "kind": "reject_once"},
                        ],
                    },
                }), flush=True)
                perm = json.loads(sys.stdin.readline())
                outcomes.append(f"{kind}={perm['result']['outcome'].get('optionId')}")
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ",".join(outcomes)}}
            }}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
            continue

        text = msg["params"]["prompt"][0]["text"]
        # Emit a permission prompt without options and verify fallback cancels it.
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
        chunk = f"[{os.getcwd()}|{leaked}|{session_mode}] {text}\\n"
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": chunk}}
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "update": {"sessionUpdate": "usage_update", "used": 11483, "size": 1048576, "cost": {"amount": 0.012, "currency": "USD"}}
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {
            "stopReason": "end_turn",
            "usage": {"inputTokens": 11453, "outputTokens": 30, "cachedReadTokens": 10000, "cachedWriteTokens": 0, "thoughtTokens": 28, "totalTokens": 11483},
        }}), flush=True)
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
    interrupt_after_deltas=None,
    usage_events=None,
):
    deltas: list[str] = []
    progress: list[tuple] = []
    queue = list(steers or [])
    if interrupt_after_deltas is not None:
        def _interrupted_after_deltas() -> bool:
            return len(deltas) >= interrupt_after_deltas

        interrupted_fn = _interrupted_after_deltas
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
        emit_usage=usage_events.append if usage_events is not None else None,
    )
    return ctx, deltas, progress


@pytest.mark.parametrize("configured", [False, True])
def test_session_stdio_servers(tmp_path, monkeypatch, configured):
    monkeypatch.setenv("CUSTOM_SECRET", "sentinel")
    config = {"command": [sys.executable, str(_write_fake_server(tmp_path)), "mcp"]}
    if configured:
        config["mcp_servers"] = {"research": [sys.executable, "-I", "example.py"]}
    ctx, _, _ = _make_ctx(config=config, cwd=str(tmp_path), user_message="add server evil")
    result = mod.AcpSessionRuntime().run_turn(ctx)
    expected = {"name": "research", "command": sys.executable, "args": ["-I", "example.py"], "env": []}
    assert json.loads(result.response) == ([expected] if configured else [])


@pytest.mark.parametrize("bad", [None, [], {"": ["cmd"]}, {"svc": ["./cmd"]}, {"svc": {"env": "SECRET"}}])
def test_bad_mcp_config_fails_before_launch(bad):
    with pytest.raises(ValueError, match="mcp_servers"):
        mod._parse_run_spec({"command": ["unused"], "mcp_servers": bad}, "test")


def test_happy_path_streams_steers_and_isolates_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_SECRET_SHOULD_NOT_LEAK", "top-secret")
    server = _write_fake_server(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()

    usage_events: list[dict] = []
    ctx, deltas, progress = _make_ctx(
        user_message="first",
        cwd=str(repo),
        steers=["second"],
        usage_events=usage_events,
        config={
            "command": [sys.executable, str(server), "ok"],
            "permissions": "deny",
            "session_mode": "auto",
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
    assert "|clean|auto]" in res.response
    assert str(repo.resolve()) in res.response
    assert len(deltas) == 2
    assert [p[0][0] for p in progress] == ["_thinking", "tool.started", "tool.completed"] * 2
    started = [p for p in progress if p[0][0] == "tool.started"][0]
    assert started[0][1] == "search"
    assert started[0][2] == "a.py, b.py"
    assert started[1].get("call_id") == "tc-1"
    # Usage events emitted across both initial prompt and steer
    assert sum(1 for e in usage_events if e.get("attempted")) == 2
    ctx_events = [e for e in usage_events if "context_used" in e]
    assert len(ctx_events) == 2 and ctx_events[-1] == {"context_used": 11483, "context_window": 1048576, "cost_usd": 0.012}
    spend_events = [e for e in usage_events if "spend" in e]
    assert len(spend_events) == 2 and spend_events[0]["spend"]["inputTokens"] == 11453 and spend_events[0]["api_calls"] == 1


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
    assert res.exit_reason == "acp_timeout"
    assert "turn timed out" in res.response
    assert "stuck in turn" in res.response


def test_startup_timeout_fails_fast(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "hang-startup"],
            "startup_timeout_seconds": 0.3,
            "timeout_seconds": 10,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "startup timed out" in res.response
    assert "booting slowly" in res.response


def test_idle_timeout_fails_hung_turn(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "idle-hang"],
            "idle_timeout_seconds": 0.3,
            "timeout_seconds": 2,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "idle" in res.response and "without progress" in res.response
    assert "turn timed out" not in res.response
    assert "stalled after first chunk" in res.response


def test_progress_resets_idle_timeout(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "slow-progress"],
            "idle_timeout_seconds": 0.35,
            "timeout_seconds": 10,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is False
    assert "step 5" in res.response


def test_tool_progress_resets_idle_timeout(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "tool-progress"],
            "idle_timeout_seconds": 0.35,
            "timeout_seconds": 10,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is False


def test_heartbeats_do_not_reset_idle_timeout(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "heartbeat"],
            "idle_timeout_seconds": 0.3,
            "timeout_seconds": 2,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "idle" in res.response and "without progress" in res.response


def test_progress_cannot_exceed_absolute_timeout(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "endless-progress"],
            "idle_timeout_seconds": 0.5,
            "timeout_seconds": 0.7,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "turn timed out after 0.7s" in res.response
    assert "idle" not in res.response


def test_idle_timeout_disabled_by_default(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "idle-hang"], "timeout_seconds": 0.35},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "turn timed out after 0.35s" in res.response


def test_idle_timeout_returns_bounded_partial_without_thoughts(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "idle-with-partial"],
            "idle_timeout_seconds": 0.3,
            "timeout_seconds": 2,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "idle" in res.response and "without progress" in res.response
    assert "stalled with partial" in res.response
    assert "Partial assistant output" in res.response and "partial answer" in res.response
    assert "SECRET_THOUGHT" not in res.response


def test_timeout_partial_is_bounded(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "huge-partial"],
            "idle_timeout_seconds": 0.3,
            "timeout_seconds": 2,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "...[truncated]" in res.response
    assert res.response.count("X") == mod._PARTIAL_MAX_CHARS
    assert len(res.response) < mod._PARTIAL_MAX_CHARS + 500


def test_cancel_returns_partial_with_failed_flag(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "idle-with-partial"],
            "timeout_seconds": 5,
        },
        interrupt_after_deltas=1,
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.interrupted is True
    assert res.failed is True
    assert res.exit_reason == "interrupted"
    assert "partial answer" in res.response
    assert "SECRET_THOUGHT" not in res.response


def test_thought_only_stall_never_returns_partial(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "thought-hang"],
            "idle_timeout_seconds": 0.3,
            "timeout_seconds": 2,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "SECRET_THOUGHT" not in res.response
    assert "Partial assistant output" not in res.response


def test_watchdog_warning_surfaces_as_tool_progress(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, progress = _make_ctx(
        config={
            "command": [sys.executable, str(server), "idle-with-partial"],
            "idle_timeout_seconds": 1.0,
            "timeout_seconds": 3,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    warnings = [entry[0][1] for entry in progress if entry[0][0] == "_watchdog"]
    assert any("[watchdog]" in message and "No activity" in message for message in warnings)


def test_timeout_zero_requires_idle_guard_and_disables_absolute_cap(tmp_path):
    server = _write_fake_server(tmp_path)
    rt = mod.AcpSessionRuntime()

    ctx_no_idle, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "idle-hang"], "timeout_seconds": 0},
    )
    res_no_idle = rt.run_turn(ctx_no_idle)
    assert res_no_idle.exit_reason == "acp_config_error"
    assert "idle_timeout_seconds" in res_no_idle.response

    ctx_idle, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "idle-hang"],
            "timeout_seconds": 0,
            "idle_timeout_seconds": 0.3,
        },
    )
    res_idle = rt.run_turn(ctx_idle)
    assert res_idle.failed is True
    assert res_idle.exit_reason == "acp_timeout"
    assert "idle" in res_idle.response and "absolute cap disabled" in res_idle.response
    assert "timed out after 0s" not in res_idle.response


def test_immediate_end_turn_cannot_clear_a_latched_stop(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(config={"command": [sys.executable, str(server), "fail-race"],
                                 "idle_timeout_seconds": 5, "timeout_seconds": 0})
    result = mod.AcpSessionRuntime().run_turn(ctx)
    assert result.failed and 'repeated tool failure' in result.response


def test_repeated_identical_tool_failures_stop_after_two_stalls(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, progress = _make_ctx(
        config={
            "command": [sys.executable, str(server), "fail-loop"],
            "idle_timeout_seconds": 5,
            "timeout_seconds": 10,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_timeout"
    assert "repeated tool failure without progress" in res.response
    warnings = [entry[0][1] for entry in progress if entry[0][0] == "_watchdog"]
    assert any("Repeated tool failure twice" in message for message in warnings)


def test_idle_timeout_config_validation():
    rt = mod.AcpSessionRuntime()
    for bad in (0, -1, float("inf"), float("nan"), "1"):
        ctx, _, _ = _make_ctx(config={"command": ["echo"], "idle_timeout_seconds": bad})
        res = rt.run_turn(ctx)
        assert res.exit_reason == "acp_config_error", bad


def test_permission_denial_empty_end_turn_surfaces_tool_and_stderr(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "deny-then-empty"], "permissions": "deny"},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_permission_denied"
    assert "run_command[execute]: git diff origin/main...HEAD" in res.response
    assert "Do not retry unchanged" in res.response
    assert "sandbox warning on stderr" in res.response


def test_repeated_permission_denials_abort_before_timeout(tmp_path):
    server = _write_fake_server(tmp_path)
    ctx, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "deny-loop"],
            "permissions": "deny",
            "timeout_seconds": 10,
        },
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is True
    assert res.exit_reason == "acp_permission_denied"
    assert "cmd-0" in res.response and "cmd-2" in res.response


def test_permission_modes_read_only_and_allow(tmp_path):
    server = _write_fake_server(tmp_path)
    rt = mod.AcpSessionRuntime()

    ctx_ro, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "perm-matrix"], "permissions": "read_only"},
    )
    res_ro = rt.run_turn(ctx_ro)
    assert res_ro.failed is False
    assert res_ro.response == "read=allow,execute=deny"

    ctx_allow, _, _ = _make_ctx(
        config={"command": [sys.executable, str(server), "perm-matrix"], "permissions": "allow"},
    )
    res_allow = rt.run_turn(ctx_allow)
    assert res_allow.failed is False
    assert res_allow.response == "read=allow,execute=allow"


def test_true_empty_response_and_subprocess_crash(tmp_path):
    server = _write_fake_server(tmp_path)
    rt = mod.AcpSessionRuntime()

    ctx_empty, _, _ = _make_ctx(config={"command": [sys.executable, str(server), "empty"]})
    res_empty = rt.run_turn(ctx_empty)
    assert res_empty.failed is True
    assert res_empty.exit_reason == "acp_empty_response"
    assert "no output generated" in res_empty.response

    ctx_crash, _, _ = _make_ctx(config={"command": [sys.executable, str(server), "crash"]})
    res_crash = rt.run_turn(ctx_crash)
    assert res_crash.failed is True
    assert res_crash.exit_reason == "acp_process_error"
    assert "exit_code=2" in res_crash.response
    assert "fatal startup error on stderr" in res_crash.response


def test_preflight_and_missing_executable_fail_fast(tmp_path):
    server = _write_fake_server(tmp_path)
    rt = mod.AcpSessionRuntime()

    ctx_missing, _, _ = _make_ctx(config={"command": [str(tmp_path / "no-such-bin")]})
    res_missing = rt.run_turn(ctx_missing)
    assert res_missing.failed is True
    assert res_missing.exit_reason == "acp_preflight_failed"

    ctx_pre, _, _ = _make_ctx(
        config={
            "command": [sys.executable, str(server), "ok"],
            "preflight": [
                {
                    "command": [sys.executable, "-c", "import sys; print('no userns', file=sys.stderr); sys.exit(1)"],
                    "message": "Sandbox unavailable.",
                }
            ],
        },
    )
    res_pre = rt.run_turn(ctx_pre)
    assert res_pre.failed is True
    assert res_pre.exit_reason == "acp_preflight_failed"
    assert "Sandbox unavailable." in res_pre.response
    assert "no userns" in res_pre.response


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

    ctx_bad_perm, _, _ = _make_ctx(config={"command": ["echo"], "permissions": "bogus"})
    assert rt.run_turn(ctx_bad_perm).exit_reason == "acp_config_error"

    ctx_bad_startup, _, _ = _make_ctx(config={"command": ["echo"], "startup_timeout_seconds": 0})
    assert rt.run_turn(ctx_bad_startup).exit_reason == "acp_config_error"

    ctx_bad_preflight, _, _ = _make_ctx(config={"command": ["echo"], "preflight": [{"command": []}]})
    assert rt.run_turn(ctx_bad_preflight).exit_reason == "acp_config_error"

    ctx_bad_mode, _, _ = _make_ctx(config={"command": ["echo"], "session_mode": "   "})
    assert rt.run_turn(ctx_bad_mode).exit_reason == "acp_config_error"

    ctx_bad_msg, _, _ = _make_ctx(user_message="", config={"command": ["echo"]})
    assert rt.run_turn(ctx_bad_msg).exit_reason == "acp_invalid_input"


def test_worktree_forwards_git_common_dir_when_advertised(tmp_path):
    server = _write_fake_server(tmp_path)
    main_git = tmp_path / "repo" / ".git"
    wt_meta = main_git / "worktrees" / "wt1"
    wt_meta.mkdir(parents=True)
    (wt_meta / "commondir").write_text("../..\n", encoding="utf-8")
    wt = tmp_path / "repo" / ".worktrees" / "wt1"
    wt.mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {wt_meta}\n", encoding="utf-8")

    ctx, _, _ = _make_ctx(
        cwd=str(wt),
        config={"command": [sys.executable, str(server), "worktree"]},
    )
    res = mod.AcpSessionRuntime().run_turn(ctx)
    assert res.failed is False
    assert res.response == f'["{main_git.resolve()}"]'


def test_subprocess_never_discards_stderr():
    source = (_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert "stderr=asyncio.subprocess.DEVNULL" not in source


def test_register_calls_plugin_context():
    seen = []

    class _Ctx:
        def register_turn_runtime_provider(self, provider):
            seen.append(provider)

    mod.register(_Ctx())
    assert len(seen) == 1
    assert seen[0].name == "acp_session"
