"""Declarative whole-turn ACP (Agent Client Protocol) runtime for Hermes Agent.

Registers a ``TurnRuntimeProvider`` named ``acp_session``. When a profile sets
``model.turn_runtime: acp_session`` and configures ``model.turn_runtimes.acp_session``,
each turn runs natively inside the configured ACP stdio subprocess (streaming deltas,
tool progress, mid-turn steers, and interrupts) without wrapping the CLI as an OpenAI
completion proxy.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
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
_POSIX_ENV_PASSTHROUGH = ("HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR")
_WINDOWS_ENV_PASSTHROUGH = ("PATH", "USERPROFILE", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP")
_DEFAULT_TIMEOUT_SECONDS = 300.0
_STDOUT_LINE_LIMIT = 4 * 1024 * 1024


@dataclass(frozen=True)
class _AcpRunSpec:
    cmd: list[str]
    env: dict[str, str]
    prompt: str
    timeout_seconds: float


def _parse_run_spec(cfg: Mapping[str, Any], user_message: str) -> _AcpRunSpec:
    raw_cmd = cfg.get("command")
    if not isinstance(raw_cmd, list) or not raw_cmd or not all(isinstance(x, str) and x.strip() for x in raw_cmd):
        raise ValueError("`model.turn_runtimes.acp_session.command` must be a non-empty list of strings")
    cmd = [part.strip() for part in raw_cmd]
    cmd[0] = str(Path(cmd[0]).expanduser())

    raw_env = cfg.get("env_passthrough")
    if raw_env is None:
        names = _WINDOWS_ENV_PASSTHROUGH if os.name == "nt" else _POSIX_ENV_PASSTHROUGH
    elif isinstance(raw_env, list) and all(isinstance(x, str) and x.strip() for x in raw_env):
        names = tuple(x.strip() for x in raw_env)
    else:
        raise ValueError("`env_passthrough` must be a list of environment variable names")
    env = {k: os.environ[k] for k in names if k in os.environ}

    raw_timeout = cfg.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or raw_timeout <= 0:
        raise ValueError("`timeout_seconds` must be a positive number")

    # shortcut: only "deny" is implemented; add interactive approval bridge if a writable ACP worker is needed
    mode = str(cfg.get("permissions", "deny")).strip().lower()
    if mode != "deny":
        raise ValueError(f"Unsupported `permissions` mode {mode!r}; only 'deny' is supported")

    prefix = str(cfg.get("prompt_prefix") or "")
    prompt = f"{prefix}{user_message}" if prefix else user_message
    return _AcpRunSpec(cmd=cmd, env=env, prompt=prompt, timeout_seconds=float(raw_timeout))


def _safe_repo_cwd(raw_cwd: str) -> str | None:
    if not raw_cwd:
        return None
    cwd_path = Path(raw_cwd).expanduser().resolve()
    home = Path.home().resolve()
    root = Path(cwd_path.anchor or "/").resolve()
    if cwd_path.is_dir() and cwd_path not in (home, root):
        return str(cwd_path)
    return None


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return ""


def _extract_preview(update: Mapping[str, Any]) -> str:
    title = str(update.get("title") or "").strip()
    if title and title.lower() not in ("tool", "unknown", "other"):
        return title[:160]
    locs = update.get("locations")
    if isinstance(locs, list):
        paths = [str(x.get("path") or "").strip() for x in locs if isinstance(x, dict) and x.get("path")]
        if paths:
            head = ", ".join(paths[:3])
            return f"{head}, +{len(paths) - 3} more" if len(paths) > 3 else head
    raw = update.get("rawInput")
    if isinstance(raw, dict):
        for key in ("query", "path", "file", "command", "url", "pattern"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:160]
    return ""


def _signal_process(proc: asyncio.subprocess.Process, *, force: bool) -> None:
    killpg = getattr(os, "killpg", None)
    if killpg is not None and os.name != "nt":
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        killpg(proc.pid, sig)
    elif force:
        proc.kill()
    else:
        proc.terminate()


async def _run_acp_session(ctx: TurnRuntimeContext, spec: _AcpRunSpec, cwd: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        *spec.cmd,
        cwd=cwd,
        env=spec.env,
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
    active_session_id: str | None = None

    def send(**msg: Any) -> None:
        stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode("utf-8"))

    def emit_progress(
        event: str,
        tool_kind: str,
        preview: str = "",
        raw_in: Any = None,
        *,
        is_error: bool = False,
        call_id: str = "",
    ) -> None:
        args_dict = raw_in if isinstance(raw_in, dict) else {}
        try:
            ctx.emit_tool_progress(event, tool_kind, preview, args_dict, is_error=is_error, call_id=call_id)
        except TypeError:
            ctx.emit_tool_progress(event, tool_kind, preview, args_dict, is_error=is_error)

    async def call(req_id: int, method: str, **params: Any) -> dict[str, Any]:
        send(id=req_id, method=method, params=params)
        await stdin.drain()
        while True:
            line = await stdout.readline()
            if not line:
                raise RuntimeError("ACP subprocess disconnected")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                logger.debug("Skipping non-JSON line on ACP stdout: %r", line[:120])
                continue
            if not isinstance(msg, dict):
                continue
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
                continue
            if msg.get("method") != "session/update":
                continue
            params_obj = msg.get("params")
            update = params_obj.get("update") if isinstance(params_obj, dict) else None
            if not isinstance(update, dict):
                continue
            kind = update.get("sessionUpdate")
            if kind == "agent_thought_chunk":
                thought = _extract_text(update.get("content"))
                if thought:
                    ctx.emit_tool_progress("_thinking", thought)
            elif kind == "agent_message_chunk":
                text = _extract_text(update.get("content"))
                if text:
                    chunks.append(text)
                    ctx.emit_delta(text)
            elif kind == "tool_call":
                tool_kind = str(update.get("kind") or "tool").strip().lower()
                emit_progress(
                    "tool.started",
                    tool_kind,
                    _extract_preview(update),
                    update.get("rawInput"),
                    call_id=str(update.get("toolCallId") or ""),
                )
            elif kind == "tool_call_update":
                tool_kind = str(update.get("kind") or "").strip().lower()
                cid = str(update.get("toolCallId") or "")
                status = str(update.get("status") or "")
                if status in ("completed", "failed"):
                    emit_progress(
                        "tool.completed",
                        tool_kind,
                        _extract_preview(update),
                        update.get("rawInput"),
                        is_error=(status == "failed"),
                        call_id=cid,
                    )
                else:
                    emit_progress(
                        "tool.started",
                        tool_kind,
                        _extract_preview(update),
                        update.get("rawInput"),
                        call_id=cid,
                    )

    async def drive() -> str:
        nonlocal active_session_id
        await call(1, "initialize", protocolVersion=1, clientCapabilities={})
        session = await call(2, "session/new", cwd=cwd, mcpServers=[])
        session_id = session.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise RuntimeError("ACP session/new returned no sessionId")
        active_session_id = session_id
        next_prompt: str | None = spec.prompt
        req_id = 3
        while next_prompt:
            if chunks and not chunks[-1].endswith("\n"):
                chunks.append("\n")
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
        async with asyncio.timeout(spec.timeout_seconds):
            while not future.done():
                if ctx.is_interrupted():
                    if active_session_id and proc.returncode is None:
                        with contextlib.suppress(OSError):
                            send(method="session/cancel", params={"sessionId": active_session_id})
                            await asyncio.wait_for(stdin.drain(), 0.5)
                    raise InterruptedError("ACP task interrupted")
                await asyncio.wait([future], timeout=0.25)
            return future.result()
    finally:
        future.cancel()
        await asyncio.gather(future, return_exceptions=True)
        if proc.returncode is None:
            try:
                _signal_process(proc, force=False)
                await asyncio.wait_for(proc.wait(), 4)
            except TimeoutError:
                _signal_process(proc, force=True)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), 4)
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
            spec = _parse_run_spec(cfg, ctx.user_message)
        except ValueError as exc:
            return TurnRuntimeResult(response=str(exc), exit_reason="acp_config_error", failed=True)

        repo_cwd = _safe_repo_cwd(ctx.cwd)
        cwd_cm = (
            contextlib.nullcontext(repo_cwd)
            if repo_cwd is not None
            else tempfile.TemporaryDirectory(prefix="hermes-acp-")
        )
        try:
            with cwd_cm as run_cwd:
                text = asyncio.run(_run_acp_session(ctx, spec, run_cwd))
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
