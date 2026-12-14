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
import json
import logging
import math
import os
import shutil
import signal
import tempfile
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        emit_usage: Any = None

    @dataclass(frozen=True)
    class TurnRuntimeResult:  # type: ignore[no-redef]
        response: str
        exit_reason: str = ""
        failed: bool = False
        interrupted: bool = False

    class TurnRuntimeProvider:  # type: ignore[no-redef]
        pass


try:
    from agent.turn_watchdog import TurnWatchdog
except ImportError:  # Allows importing outside a Hermes checkout without idle guard support.
    TurnWatchdog = None  # type: ignore[assignment,misc]


logger = logging.getLogger(__name__)

RUNTIME_NAME = "acp_session"
_POSIX_ENV_PASSTHROUGH = ("HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR")
_WINDOWS_ENV_PASSTHROUGH = ("PATH", "USERPROFILE", "SYSTEMROOT", "COMSPEC", "TEMP", "TMP")
_DEFAULT_TIMEOUT_SECONDS = 300.0
_DEFAULT_STARTUP_TIMEOUT_SECONDS = 15.0
_DEFAULT_SOFT_TIMEOUT_SECONDS = 1800.0
_DEFAULT_PREFLIGHT_TIMEOUT_SECONDS = 5.0
_STDOUT_LINE_LIMIT = 4 * 1024 * 1024
_PARTIAL_MAX_CHARS = 4000
_PERMISSIONS_MODES = frozenset({"deny", "read_only", "allow"})
_READ_ONLY_TOOL_KINDS = frozenset({"read", "search", "fetch", "think"})
_MAX_DENIALS_WITHOUT_TEXT = 3
_STDERR_TAIL_LINES = 32
_STDERR_LINE_MAX_CHARS = 300


@dataclass(frozen=True)
class _PreflightSpec:
    cmd: list[str]
    message: str
    timeout_seconds: float


@dataclass(frozen=True)
class _AcpRunSpec:
    cmd: list[str]
    env: dict[str, str]
    prompt: str
    permissions: str
    session_mode: str | None
    timeout_seconds: float
    startup_timeout_seconds: float
    idle_timeout_seconds: float | None
    soft_timeout_seconds: float
    preflight: tuple[_PreflightSpec, ...]
    mcp_servers: list[dict[str, Any]]


class _AcpTurnError(RuntimeError):
    def __init__(self, exit_reason: str, detail: str, *, partial: str = "") -> None:
        super().__init__(detail)
        self.exit_reason = exit_reason
        self.partial = partial


class _AcpInterrupted(InterruptedError):
    def __init__(self, partial: str) -> None:
        super().__init__("ACP task interrupted")
        self.partial = partial


def _parse_positive_number(raw: Any, field: str) -> float:
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or raw <= 0
        or not math.isfinite(raw)
    ):
        raise ValueError(f"`{field}` must be a positive number")
    return float(raw)


def _parse_nonnegative_number(raw: Any, field: str) -> float:
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or raw < 0
        or not math.isfinite(raw)
    ):
        raise ValueError(f"`{field}` must be a non-negative number")
    return float(raw)


def _parse_optional_positive_number(raw: Any, field: str) -> float | None:
    if raw is None:
        return None
    return _parse_positive_number(raw, field)


def _parse_argv(raw: Any, field: str) -> list[str]:
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"`{field}` must be a non-empty list of strings")
    cmd = [part.strip() for part in raw]
    cmd[0] = str(Path(cmd[0]).expanduser())
    return cmd


def _parse_preflight(raw: Any) -> tuple[_PreflightSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("`preflight` must be a list of check objects")
    specs: list[_PreflightSpec] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(f"`preflight[{idx}]` must be a mapping")
        cmd = _parse_argv(entry.get("command"), f"preflight[{idx}].command")
        msg = str(entry.get("message") or "").strip()
        timeout = _parse_positive_number(
            entry.get("timeout_seconds", _DEFAULT_PREFLIGHT_TIMEOUT_SECONDS),
            f"preflight[{idx}].timeout_seconds",
        )
        specs.append(_PreflightSpec(cmd=cmd, message=msg, timeout_seconds=timeout))
    return tuple(specs)


def _stdio_servers(raw: Any) -> list[dict[str, Any]]:
    """ACP v1 stdio servers from trusted profile config only. Never serialize host env."""
    if not isinstance(raw, Mapping):
        raise ValueError("mcp_servers must map server names to commands")
    servers = []
    for name, command in raw.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("mcp_servers requires non-empty server names without surrounding whitespace")
        argv = _parse_argv(command, "mcp_servers command")
        if not Path(argv[0]).is_absolute():
            raise ValueError("mcp_servers requires an absolute executable path")
        servers.append({"name": name, "command": argv[0], "args": argv[1:], "env": []})
    return servers


def _parse_run_spec(cfg: Mapping[str, Any], user_message: str) -> _AcpRunSpec:
    cmd = _parse_argv(cfg.get("command"), "model.turn_runtimes.acp_session.command")

    raw_env = cfg.get("env_passthrough")
    if raw_env is None:
        names = _WINDOWS_ENV_PASSTHROUGH if os.name == "nt" else _POSIX_ENV_PASSTHROUGH
    elif isinstance(raw_env, list) and all(isinstance(x, str) and x.strip() for x in raw_env):
        names = tuple(x.strip() for x in raw_env)
    else:
        raise ValueError("`env_passthrough` must be a list of environment variable names")
    env = {k: os.environ[k] for k in names if k in os.environ}

    timeout_seconds = _parse_nonnegative_number(
        cfg.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS), "timeout_seconds"
    )
    startup_timeout_seconds = _parse_positive_number(
        cfg.get("startup_timeout_seconds", _DEFAULT_STARTUP_TIMEOUT_SECONDS),
        "startup_timeout_seconds",
    )
    idle_timeout_seconds = _parse_optional_positive_number(
        cfg.get("idle_timeout_seconds"), "idle_timeout_seconds"
    )
    if timeout_seconds == 0 and idle_timeout_seconds is None:
        raise ValueError("`timeout_seconds` may be 0 only when `idle_timeout_seconds` is set")
    if idle_timeout_seconds is not None and TurnWatchdog is None:
        raise ValueError(
            "`idle_timeout_seconds` requires Hermes Agent's `agent.turn_watchdog` module"
        )
    soft_timeout_seconds = _DEFAULT_SOFT_TIMEOUT_SECONDS

    mode = str(cfg.get("permissions", "deny")).strip().lower()
    if mode not in _PERMISSIONS_MODES:
        supported = ", ".join(sorted(_PERMISSIONS_MODES))
        raise ValueError(f"Unsupported `permissions` mode {mode!r}; expected one of: {supported}")

    raw_session_mode = cfg.get("session_mode")
    if raw_session_mode is None:
        session_mode = None
    elif isinstance(raw_session_mode, str) and raw_session_mode.strip():
        session_mode = raw_session_mode.strip()
    else:
        raise ValueError("`session_mode` must be a non-empty string")

    preflight = _parse_preflight(cfg.get("preflight"))

    prefix = str(cfg.get("prompt_prefix") or "")
    prompt = f"{prefix}{user_message}" if prefix else user_message
    return _AcpRunSpec(
        cmd=cmd,
        env=env,
        prompt=prompt,
        permissions=mode,
        session_mode=session_mode,
        timeout_seconds=timeout_seconds,
        startup_timeout_seconds=startup_timeout_seconds,
        idle_timeout_seconds=idle_timeout_seconds,
        soft_timeout_seconds=soft_timeout_seconds,
        preflight=preflight,
        mcp_servers=_stdio_servers(cfg.get("mcp_servers", {})),
    )


def _safe_repo_cwd(raw_cwd: str) -> str | None:
    if not raw_cwd:
        return None
    cwd_path = Path(raw_cwd).expanduser().resolve()
    home = Path.home().resolve()
    root = Path(cwd_path.anchor or "/").resolve()
    if cwd_path.is_dir() and cwd_path not in (home, root):
        return str(cwd_path)
    return None


def _worktree_git_dirs(cwd: str) -> list[str]:
    """Return external git metadata dir(s) needed when cwd is a git worktree."""
    cwd_path = Path(cwd).resolve()
    dot_git = cwd_path / ".git"
    if not dot_git.is_file():
        return []
    try:
        first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
    except (OSError, IndexError):
        return []
    if not first_line.lower().startswith("gitdir:"):
        return []
    raw_gitdir = first_line.split(":", 1)[1].strip()
    if not raw_gitdir:
        return []
    gitdir = Path(raw_gitdir)
    if not gitdir.is_absolute():
        gitdir = cwd_path / gitdir
    gitdir = gitdir.resolve()

    candidates = [gitdir]
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        try:
            raw_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            raw_common = ""
        if raw_common:
            common = Path(raw_common)
            if not common.is_absolute():
                common = gitdir / common
            common = common.resolve()
            # Common .git already contains worktrees/<name>, so prefer it over gitdir when it covers gitdir.
            if gitdir.is_relative_to(common):
                candidates = [common]
            else:
                candidates.append(common)

    extra: list[str] = []
    for path in candidates:
        if path.is_dir() and not path.is_relative_to(cwd_path):
            s = str(path)
            if s not in extra:
                extra.append(s)
    return extra


def _supports_additional_dirs(init_result: Mapping[str, Any]) -> bool:
    caps = init_result.get("agentCapabilities")
    if not isinstance(caps, Mapping):
        return False
    for key in ("sessionCapabilities", "session_capabilities"):
        sc = caps.get(key)
        if isinstance(sc, Mapping) and "additionalDirectories" in sc:
            return True
    return False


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
        for key in ("query", "path", "file", "command", "CommandLine", "url", "pattern"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:160]
    return ""


def _failure_evidence(update: Mapping[str, Any], preview: str) -> str:
    bits = [preview]
    for key in ("error", "rawOutput", "content"):
        raw = update.get(key)
        if raw is None:
            continue
        text = _extract_text(raw) if key == "content" else str(raw)
        if text.strip():
            bits.append(text.strip()[:200])
    return " | ".join(bit for bit in bits if bit)[:400]


def _bounded_partial(text: str) -> str:
    text = text.strip()
    if len(text) <= _PARTIAL_MAX_CHARS:
        return text
    return text[:_PARTIAL_MAX_CHARS] + "\n...[truncated]"


def _signal_process(proc: asyncio.subprocess.Process, *, force: bool) -> None:
    killpg = getattr(os, "killpg", None)
    if killpg is not None and os.name != "nt":
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        killpg(proc.pid, sig)
    elif force:
        proc.kill()
    else:
        proc.terminate()


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        _signal_process(proc, force=False)
        await asyncio.wait_for(proc.wait(), 4)
    except TimeoutError:
        _signal_process(proc, force=True)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), 4)
    except ProcessLookupError:
        pass


def _pick_option_id(options: Any, preferred_kinds: tuple[str, ...]) -> str | None:
    if not isinstance(options, list):
        return None
    for wanted in preferred_kinds:
        for opt in options:
            if not isinstance(opt, dict):
                continue
            if str(opt.get("kind") or "").strip().lower() == wanted:
                opt_id = opt.get("optionId")
                if isinstance(opt_id, str) and opt_id.strip():
                    return opt_id
    return None


def _decide_permission(mode: str, params: Any) -> tuple[bool, dict[str, Any], str]:
    params_dict = params if isinstance(params, dict) else {}
    tool_call = params_dict.get("toolCall") if isinstance(params_dict.get("toolCall"), dict) else {}
    kind = str(tool_call.get("kind") or "").strip().lower()
    name = str(tool_call.get("name") or "").strip()
    preview = _extract_preview(tool_call)
    head = f"{name}[{kind}]" if name and kind and name.lower() != kind else (name or kind or "tool")
    label = f"{head}: {preview}" if preview and preview != head else head

    options = params_dict.get("options")
    want_allow = mode == "allow" or (mode == "read_only" and kind in _READ_ONLY_TOOL_KINDS)
    if want_allow:
        opt_id = _pick_option_id(options, ("allow_once", "allow_always"))
        if opt_id is not None:
            return True, {"outcome": "selected", "optionId": opt_id}, label

    reject_id = _pick_option_id(options, ("reject_once", "reject_always"))
    if reject_id is not None:
        return False, {"outcome": "selected", "optionId": reject_id}, label
    return False, {"outcome": "cancelled"}, label


async def _drain_stderr(stream: asyncio.StreamReader | None, buf: deque[str]) -> None:
    if stream is None:
        return
    while True:
        line = await stream.readline()
        if not line:
            return
        text = line.decode("utf-8", errors="replace").strip()
        if text:
            buf.append(text[:_STDERR_LINE_MAX_CHARS])


def _format_stderr(lines: deque[str]) -> str:
    if not lines:
        return ""
    return "\nSubprocess stderr (tail):\n" + "\n".join(lines)


def _format_denial_error(
    mode: str,
    denied: list[str],
    stderr_lines: deque[str],
    *,
    aborted: bool = False,
) -> _AcpTurnError:
    unique = list(dict.fromkeys(denied))
    shown = ", ".join(unique[:5])
    if len(unique) > 5:
        shown = f"{shown}, +{len(unique) - 5} more"
    lead = (
        "ACP session aborted after repeated denied tool permissions"
        if aborted
        else "ACP session ended without output after tool permission denial"
    )
    return _AcpTurnError(
        "acp_permission_denied",
        f"{lead} (permissions={mode!r}): {shown}. Do not retry unchanged.{_format_stderr(stderr_lines)}",
    )


async def _run_preflight(checks: tuple[_PreflightSpec, ...], env: dict[str, str], cwd: str) -> None:
    for check in checks:
        if shutil.which(check.cmd[0], path=env.get("PATH")) is None:
            hint = f"{check.message} " if check.message else ""
            raise _AcpTurnError(
                "acp_preflight_failed",
                f"{hint}Preflight executable not found: {check.cmd[0]!r}. Do not retry unchanged.",
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                *check.cmd,
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=(os.name != "nt"),
            )
        except OSError as exc:
            hint = f"{check.message} " if check.message else ""
            raise _AcpTurnError(
                "acp_preflight_failed",
                f"{hint}Failed to run preflight {check.cmd[0]!r}: {exc}. Do not retry unchanged.",
            ) from exc
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), check.timeout_seconds)
        except TimeoutError as exc:
            await _terminate_process(proc)
            hint = f"{check.message} " if check.message else ""
            raise _AcpTurnError(
                "acp_preflight_failed",
                f"{hint}Preflight {check.cmd!r} timed out after {check.timeout_seconds:g}s. Do not retry unchanged.",
            ) from exc
        if proc.returncode != 0:
            raw = (err_b or out_b).decode("utf-8", errors="replace").strip()
            tail = f" Output: {raw[:400]}" if raw else ""
            hint = f"{check.message} " if check.message else ""
            raise _AcpTurnError(
                "acp_preflight_failed",
                f"{hint}Preflight {check.cmd!r} failed (exit_code={proc.returncode}).{tail} Do not retry unchanged.",
            )


async def _run_acp_session(ctx: TurnRuntimeContext, spec: _AcpRunSpec, cwd: str) -> str:
    if shutil.which(spec.cmd[0], path=spec.env.get("PATH")) is None:
        raise _AcpTurnError(
            "acp_preflight_failed",
            f"ACP executable not found or not executable: {spec.cmd[0]!r}. Do not retry unchanged.",
        )
    await _run_preflight(spec.preflight, spec.env, cwd)

    try:
        proc = await asyncio.create_subprocess_exec(
            *spec.cmd,
            cwd=cwd,
            env=spec.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name != "nt"),
            limit=_STDOUT_LINE_LIMIT,
        )
    except OSError as exc:
        raise _AcpTurnError(
            "acp_preflight_failed",
            f"Failed to start ACP command {spec.cmd[0]!r}: {exc}. Do not retry unchanged.",
        ) from exc
    if proc.stdin is None or proc.stdout is None:
        await _terminate_process(proc)
        raise _AcpTurnError("acp_process_error", "ACP stdio pipes unavailable")

    stdin, stdout = proc.stdin, proc.stdout
    stderr_lines: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
    stderr_task = asyncio.create_task(_drain_stderr(proc.stderr, stderr_lines))
    chunks: list[str] = []
    denied: list[str] = []
    denials_since_text = 0
    active_session_id: str | None = None
    phase = "startup"
    watchdog: TurnWatchdog | None = None

    def send(**msg: Any) -> None:
        stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode("utf-8"))

    async def flush_stderr() -> None:
        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(stderr_task), 0.2)

    emit_usage_cb = getattr(ctx, "emit_usage", None)

    def emit_usage(payload: Mapping[str, Any]) -> None:
        if callable(emit_usage_cb):
            emit_usage_cb(payload)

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

    def watchdog_warn(message: str) -> None:
        ctx.emit_tool_progress("_watchdog", message)

    def observe_tool(update: Mapping[str, Any], default_status: str) -> None:
        if watchdog is None:
            return
        cid = str(update.get("toolCallId") or "").strip()
        if not cid:
            return
        status = str(update.get("status") or default_status).strip().lower()
        preview = _extract_preview(update)
        if status == "completed":
            watchdog.observe("success", cid, "completed", preview)
        elif status == "failed":
            watchdog.observe("failure", cid, "failed", _failure_evidence(update, preview))
        else:
            watchdog.observe("tool", cid, status, preview)

    async def request_cancel() -> None:
        if active_session_id and proc.returncode is None:
            with contextlib.suppress(OSError, TimeoutError):
                send(method="session/cancel", params={"sessionId": active_session_id})
                await asyncio.wait_for(stdin.drain(), 0.5)

    async def call(req_id: int, method: str, **params: Any) -> dict[str, Any]:
        nonlocal denials_since_text
        send(id=req_id, method=method, params=params)
        await stdin.drain()
        while True:
            line = await stdout.readline()
            if not line:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), 0.2)
                await flush_stderr()
                if denied and not "".join(chunks).strip():
                    raise _format_denial_error(spec.permissions, denied, stderr_lines)
                raise _AcpTurnError(
                    "acp_process_error",
                    f"ACP subprocess disconnected during {phase} (exit_code={proc.returncode}){_format_stderr(stderr_lines)}",
                )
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
                    raise _AcpTurnError(
                        "acp_process_error",
                        f"ACP {method} error: {str(detail)[:300]}{_format_stderr(stderr_lines)}",
                    )
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            if "id" in msg:
                if msg["method"] == "session/request_permission":
                    allowed, outcome, label = _decide_permission(spec.permissions, msg.get("params"))
                    send(id=msg["id"], result={"outcome": outcome})
                    await stdin.drain()
                    if not allowed:
                        denied.append(label)
                        denials_since_text += 1
                        if denials_since_text >= _MAX_DENIALS_WITHOUT_TEXT:
                            await request_cancel()
                            raise _format_denial_error(spec.permissions, denied, stderr_lines, aborted=True)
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
                if thought.strip():
                    if watchdog is not None:
                        watchdog.observe("text")
                    ctx.emit_tool_progress("_thinking", thought)
            elif kind == "agent_message_chunk":
                text = _extract_text(update.get("content"))
                if text:
                    if watchdog is not None and text.strip():
                        watchdog.observe("text")
                    denials_since_text = 0
                    chunks.append(text)
                    ctx.emit_delta(text)
            elif kind == "tool_call":
                tool_kind = str(update.get("kind") or "tool").strip().lower()
                observe_tool(update, "pending")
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
                observe_tool(update, "in_progress")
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
            elif kind == "usage_update":
                cost = update.get("cost")
                cost_usd = (
                    cost.get("amount")
                    if isinstance(cost, Mapping) and str(cost.get("currency") or "USD").upper() == "USD"
                    else None
                )
                emit_usage(
                    {
                        "context_used": update.get("used"),
                        "context_window": update.get("size"),
                        "cost_usd": cost_usd,
                    }
                )

    async def drive() -> str:
        nonlocal active_session_id, phase, watchdog
        startup_limit = (
            spec.startup_timeout_seconds
            if spec.timeout_seconds == 0
            else min(spec.startup_timeout_seconds, spec.timeout_seconds)
        )
        req_id = 3
        try:
            async with asyncio.timeout(startup_limit):
                init_res = await call(1, "initialize", protocolVersion=1, clientCapabilities={})
                new_params: dict[str, Any] = {"cwd": cwd, "mcpServers": spec.mcp_servers}
                if _supports_additional_dirs(init_res):
                    extra_dirs = _worktree_git_dirs(cwd)
                    if extra_dirs:
                        new_params["additionalDirectories"] = extra_dirs
                session = await call(2, "session/new", **new_params)
                session_id = session.get("sessionId")
                if not isinstance(session_id, str) or not session_id:
                    raise _AcpTurnError(
                        "acp_process_error",
                        f"ACP session/new returned no sessionId{_format_stderr(stderr_lines)}",
                    )
                active_session_id = session_id
                if spec.session_mode:
                    await call(req_id, "session/set_mode", sessionId=session_id, modeId=spec.session_mode)
                    req_id += 1
        except TimeoutError as exc:
            raise _AcpTurnError(
                "acp_timeout",
                f"ACP startup timed out after {startup_limit:g}s{_format_stderr(stderr_lines)}",
            ) from exc
        if spec.idle_timeout_seconds is not None:
            watchdog = TurnWatchdog(
                warn=watchdog_warn,
                idle=spec.idle_timeout_seconds,
                soft=spec.soft_timeout_seconds,
            )
        phase = "turn"
        next_prompt: str | None = spec.prompt
        while next_prompt:
            if chunks and not chunks[-1].endswith("\n"):
                chunks.append("\n")
            emit_usage({"attempted": True})
            result = await call(
                req_id,
                "session/prompt",
                sessionId=session_id,
                prompt=[{"type": "text", "text": next_prompt}],
            )
            # The reader may process all failures and end_turn in one poll.
            # Never drain another steer or accept a reply after a latched stop.
            if watchdog is not None and (stop := watchdog.check()):
                raise _AcpTurnError("acp_timeout", f"ACP watchdog stopped turn: {stop}",
                                    partial="".join(chunks))
            raw_usage = result.get("usage")
            if isinstance(raw_usage, Mapping) and raw_usage:
                emit_usage({"spend": raw_usage, "api_calls": 1})
            if result.get("stopReason") != "end_turn":
                if denied and not "".join(chunks).strip():
                    raise _format_denial_error(spec.permissions, denied, stderr_lines)
                raise _AcpTurnError(
                    "acp_process_error",
                    f"ACP stopped with reason: {result.get('stopReason')}{_format_stderr(stderr_lines)}",
                )
            next_prompt = ctx.drain_steer()
            req_id += 1
        text = "".join(chunks)
        if not text.strip():
            if denied:
                raise _format_denial_error(spec.permissions, denied, stderr_lines)
            raise _AcpTurnError(
                "acp_empty_response",
                f"ACP session returned an empty response{_format_stderr(stderr_lines)}",
            )
        return text

    future = asyncio.create_task(drive())
    try:
        async with asyncio.timeout(spec.timeout_seconds or None):
            while not future.done():
                if ctx.is_interrupted():
                    await request_cancel()
                    raise _AcpInterrupted("".join(chunks))
                if watchdog is not None and phase == "turn":
                    stop = watchdog.check()
                    if stop:
                        await request_cancel()
                        cap = (
                            f"absolute cap {spec.timeout_seconds:g}s"
                            if spec.timeout_seconds > 0
                            else "absolute cap disabled"
                        )
                        raise _AcpTurnError(
                            "acp_timeout",
                            f"ACP watchdog stopped turn: {stop} "
                            f"(without progress; {cap}){_format_stderr(stderr_lines)}",
                            partial="".join(chunks),
                        )
                await asyncio.wait([future], timeout=0.25)
            return future.result()
    except TimeoutError as exc:
        await request_cancel()
        raise _AcpTurnError(
            "acp_timeout",
            f"ACP {phase} timed out after {spec.timeout_seconds:g}s{_format_stderr(stderr_lines)}",
            partial="".join(chunks),
        ) from exc
    finally:
        future.cancel()
        await asyncio.gather(future, return_exceptions=True)
        await _terminate_process(proc)
        stderr_task.cancel()
        await asyncio.gather(stderr_task, return_exceptions=True)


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
        except _AcpInterrupted as exc:
            partial = _bounded_partial(exc.partial)
            response = (
                f"ACP task interrupted before completion.\n\nPartial assistant output:\n{partial}"
                if partial
                else ""
            )
            return TurnRuntimeResult(
                response=response,
                exit_reason="interrupted",
                failed=True,
                interrupted=True,
            )
        except InterruptedError:
            return TurnRuntimeResult(
                response="", exit_reason="interrupted", failed=True, interrupted=True
            )
        except _AcpTurnError as exc:
            logger.warning("ACP turn runtime failed (%s): %s", exc.exit_reason, exc)
            response = f"ACP task failed: {exc}"
            partial = _bounded_partial(exc.partial)
            if partial:
                response += f"\n\nPartial assistant output before stop:\n{partial}"
            return TurnRuntimeResult(
                response=response,
                exit_reason=exc.exit_reason,
                failed=True,
            )
        except Exception as exc:
            logger.exception("ACP turn runtime failed")
            return TurnRuntimeResult(
                response=f"ACP task failed: {type(exc).__name__}: {exc}",
                exit_reason="acp_process_error",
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
