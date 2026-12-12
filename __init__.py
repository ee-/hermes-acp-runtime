"""Declarative whole-turn ACP (Agent Client Protocol) runtime for Hermes Agent.

Registers a ``TurnRuntimeProvider`` named ``acp_session``. When a profile sets
``model.turn_runtime: acp_session`` and configures ``model.turn_runtimes.acp_session``,
each turn runs natively inside the configured ACP stdio subprocess (streaming deltas,
tool progress, mid-turn steers, and interrupts) without wrapping the CLI as an OpenAI
completion proxy.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import tempfile
from typing import Any, Mapping

try:
    from agent.turn_runtime import TurnRuntimeContext, TurnRuntimeProvider, TurnRuntimeResult
except ImportError:  # Allows importing and unit-testing outside a Hermes checkout.
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class TurnRuntimeContext:  # type: ignore[no-redef]
        user_message: Any
        cwd: str
        session_id: str
        task_id: str
        profile_name: str
        is_subagent: bool
        config: Mapping[str, Any]
        emit_delta: Any
        emit_tool_progress: Any
        drain_steer: Any
        is_interrupted: Any

    @dataclass(frozen=True)
    class TurnRuntimeResult:  # type: ignore[no-redef]
        response: str
        exit_reason: str = ""
        failed: bool = False
        interrupted: bool = False

    class TurnRuntimeProvider:  # type: ignore[no-redef]
        pass


logger = logging.getLogger(__name__)

RUNTIME_NAME = "acp_session"
_DEFAULT_ENV_PASSTHROUGH = ("HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR")
_DEFAULT_TIMEOUT_SECONDS = 300.0
_STDOUT_LINE_LIMIT = 4 * 1024 * 1024


def _resolve_command(cfg: Mapping[str, Any]) -> list[str]:
    raw = cfg.get("command")
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError("`model.turn_runtimes.acp_session.command` must be a non-empty list of strings")
    cmd = [part.strip() for part in raw]
    cmd[0] = str(Path(cmd[0]).expanduser())
    return cmd


def _resolve_env(cfg: Mapping[str, Any]) -> dict[str, str]:
    raw = cfg.get("env_passthrough")
    if raw is None:
        names = _DEFAULT_ENV_PASSTHROUGH
    elif isinstance(raw, list) and all(isinstance(x, str) and x.strip() for x in raw):
        names = tuple(x.strip() for x in raw)
    else:
        raise ValueError("`env_passthrough` must be a list of environment variable names")
    return {k: os.environ[k] for k in names if k in os.environ}


def _resolve_timeout(cfg: Mapping[str, Any]) -> float:
    raw = cfg.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        raise ValueError("`timeout_seconds` must be a positive number")
    return float(raw)


def _resolve_permissions(cfg: Mapping[str, Any]) -> str:
    # shortcut: only "deny" is implemented; add interactive approval bridge if a writable ACP worker is needed
    mode = str(cfg.get("permissions", "deny")).strip().lower()
    if mode != "deny":
        raise ValueError(f"Unsupported `permissions` mode {mode!r}; only 'deny' is supported")
    return mode


def _safe_repo_cwd(raw_cwd: str) -> str | None:
    if not raw_cwd:
        return None
    cwd_path = Path(raw_cwd).expanduser().resolve()
    home = Path.home().resolve()
    root = Path(cwd_path.anchor or "/").resolve()
    if cwd_path.is_dir() and cwd_path not in (home, root):
        return str(cwd_path)
    return None


async def _run_acp_session(
    ctx: TurnRuntimeContext,
    *,
    cmd: list[str],
    env: dict[str, str],
    cwd: str,
    prompt: str,
    timeout_seconds: float,
) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=(os.name != "nt"),
        limit=_STDOUT_LINE_LIMIT,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("ACP stdio pipes unavailable")
    stdin, stdout = proc.stdin, proc.stdout
    chunks: list[str] = []

    def send(**msg: Any) -> None:
        stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode("utf-8"))

    async def call(req_id: int, method: str, **params: Any) -> dict[str, Any]:
        send(id=req_id, method=method, params=params)
        await stdin.drain()
        while True:
            line = await stdout.readline()
            if not line:
                raise RuntimeError("ACP subprocess disconnected")
            msg = json.loads(line)
            if "method" not in msg:
                if msg.get("id") != req_id:
                    continue
                if "error" in msg:
                    err = msg["error"]
                    detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise RuntimeError(str(detail)[:300])
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            if "id" in msg:
                if msg["method"] == "session/request_permission":
                    send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                else:
                    send(id=msg["id"], error={"code": -32601, "message": "Unsupported"})
                await stdin.drain()
            update = msg.get("params", {}).get("update", {})
            if not isinstance(update, dict):
                continue
            kind = update.get("sessionUpdate")
            if kind == "agent_message_chunk":
                content = update.get("content")
                text = content.get("text", "") if isinstance(content, dict) else ""
                if text:
                    chunks.append(text)
                    ctx.emit_delta(text)
            elif kind == "tool_call":
                ctx.emit_tool_progress(
                    "tool.started",
                    "acp_" + str(update.get("kind", "tool")),
                    str(update.get("title", ""))[:160],
                    {},
                )
            elif kind == "tool_call_update" and update.get("status") in ("completed", "failed"):
                ctx.emit_tool_progress(
                    "tool.completed",
                    "acp_" + str(update.get("kind", "tool")),
                    "",
                    {},
                    is_error=(update["status"] == "failed"),
                )

    async def drive() -> str:
        await call(1, "initialize", protocolVersion=1, clientCapabilities={})
        session = await call(2, "session/new", cwd=cwd, mcpServers=[])
        session_id = session.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise RuntimeError("ACP session/new returned no sessionId")
        next_prompt: str | None = prompt
        req_id = 3
        while next_prompt:
            result = await call(
                req_id,
                "session/prompt",
                sessionId=session_id,
                prompt=[{"type": "text", "text": next_prompt}],
            )
            if result.get("stopReason") != "end_turn":
                raise RuntimeError(f"ACP stopped with reason: {result.get('stopReason')}")
            next_prompt = ctx.drain_steer()
            req_id += 1
        text = "".join(chunks)
        if not text.strip():
            raise RuntimeError("ACP session returned an empty response")
        return text

    future = asyncio.create_task(drive())
    try:
        async with asyncio.timeout(timeout_seconds):
            while not future.done():
                if ctx.is_interrupted():
                    raise InterruptedError("ACP task interrupted")
                await asyncio.wait([future], timeout=0.25)
            return future.result()
    finally:
        future.cancel()
        await asyncio.gather(future, return_exceptions=True)
        if proc.returncode is None:
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            try:
                if killpg is not None and os.name != "nt":
                    killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                await asyncio.wait_for(proc.wait(), 4)
            except TimeoutError:
                if killpg is not None and os.name != "nt":
                    killpg(proc.pid, sigkill)
                else:
                    proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), 4)
                except TimeoutError:
                    pass
            except ProcessLookupError:
                pass


class AcpSessionRuntime(TurnRuntimeProvider):
    """Whole-turn runtime backed by a declarative ACP stdio subprocess."""

    @property
    def name(self) -> str:
        return RUNTIME_NAME

    @property
    def display_name(self) -> str:
        return "ACP Session Runtime"

    def run_turn(self, ctx: TurnRuntimeContext) -> TurnRuntimeResult:
        cfg = ctx.config if isinstance(ctx.config, Mapping) else {}
        if bool(cfg.get("delegation_only", False)) and not ctx.is_subagent:
            msg = str(
                cfg.get("delegation_only_message")
                or f"The '{ctx.profile_name}' profile is delegation-only. Invoke it via `delegate_task`."
            )
            return TurnRuntimeResult(response=msg, exit_reason="worker_only_profile")

        if not isinstance(ctx.user_message, str) or not ctx.user_message.strip():
            return TurnRuntimeResult(
                response="ACP runtime requires a non-empty text prompt.",
                exit_reason="acp_invalid_input",
                failed=True,
            )

        try:
            cmd = _resolve_command(cfg)
            env = _resolve_env(cfg)
            timeout_seconds = _resolve_timeout(cfg)
            _resolve_permissions(cfg)
        except ValueError as exc:
            return TurnRuntimeResult(response=str(exc), exit_reason="acp_config_error", failed=True)

        prefix = str(cfg.get("prompt_prefix") or "")
        prompt = f"{prefix}{ctx.user_message}" if prefix else ctx.user_message
        repo_cwd = _safe_repo_cwd(ctx.cwd)

        try:
            if repo_cwd is not None:
                text = asyncio.run(
                    _run_acp_session(
                        ctx,
                        cmd=cmd,
                        env=env,
                        cwd=repo_cwd,
                        prompt=prompt,
                        timeout_seconds=timeout_seconds,
                    )
                )
            else:
                with tempfile.TemporaryDirectory(prefix="hermes-acp-") as tmp_cwd:
                    text = asyncio.run(
                        _run_acp_session(
                            ctx,
                            cmd=cmd,
                            env=env,
                            cwd=tmp_cwd,
                            prompt=prompt,
                            timeout_seconds=timeout_seconds,
                        )
                    )
            return TurnRuntimeResult(response=text, exit_reason=f"text_response({RUNTIME_NAME})")
        except InterruptedError:
            return TurnRuntimeResult(response="", exit_reason="interrupted", interrupted=True)
        except Exception as exc:
            logger.exception("ACP turn runtime failed")
            return TurnRuntimeResult(
                response=f"ACP task failed: {type(exc).__name__}: {exc}",
                exit_reason="acp_task_failed",
                failed=True,
            )


def register(ctx: Any) -> None:
    registrar = getattr(ctx, "register_turn_runtime_provider", None)
    if not callable(registrar):
        logger.warning(
            "hermes-acp-runtime requires a Hermes build with PluginContext.register_turn_runtime_provider."
        )
        return
    registrar(AcpSessionRuntime())
