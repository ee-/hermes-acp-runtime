# hermes-acp-runtime

Declarative whole-turn ACP (Agent Client Protocol) runtime plugin for Hermes Agent.
Runs a profile's entire turn natively inside any ACP-speaking CLI subprocess with streaming deltas, tool progress, mid-turn steers, and interrupt handling — without wrapping the CLI as an OpenAI completion proxy.

Requires a Hermes Agent build with `PluginContext.register_turn_runtime_provider` (`model.turn_runtime`). No third-party runtime dependencies.

## Install

Install and enable the plugin in the profile that will use `acp_session`:

```sh
hermes -p <profile> plugins install https://github.com/ee-/hermes-acp-runtime --enable
```

## Configure

In that profile's `config.yaml`:

```yaml
model:
  turn_runtime: acp_session
  turn_runtimes:
    acp_session:
      command: ["~/.local/bin/my-acp-cli", "acp", "--sandbox"]
      permissions: deny
      session_mode: auto
      delegation_only: true
      timeout_seconds: 1800
      startup_timeout_seconds: 15
      idle_timeout_seconds: 300
      env_passthrough: ["HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR"]
      prompt_prefix: ""
      # Optional host precondition checks run before spawning the ACP CLI:
      # preflight:
      #   - command: ["unshare", "-Ur", "true"]
      #     message: "Host sandbox requires unprivileged user namespaces."
```

- `command` (required): argv list passed directly to `create_subprocess_exec` (no shell). `~` is expanded on `command[0]`.
- `permissions`: `"deny"` (default, denies all `session/request_permission` requests), `"read_only"` (allows ACP read-only tool kinds `read`/`search`/`fetch`/`think`, denies everything else), or `"allow"`.
- `session_mode`: optional ACP mode ID passed to `session/set_mode` after `session/new` (for example `"auto"` when running inside `--sandbox` so sandboxed commands run without interactive prompts while unsandboxed requests still follow `permissions`).
- `delegation_only`: when `true`, refuses direct interactive turns and only runs when spawned as a subagent. Optional `delegation_only_message` customizes the refusal text.
- `env_passthrough`: allowlist for the ACP process environment. Keep it minimal. This does not control filesystem access, CLI startup files or credentials loaded by a server.
- `mcp_servers`: optional mapping of trusted names to stdio argv lists. The executable must be absolute (`~` is expanded). ACP receives each entry in `session/new.mcpServers` with an empty `env` list. Use absolute paths for scripts too. Never put credentials in argv. The ACP agent starts the server and controls its inherited environment. These services can run outside the terminal sandbox, so enable only narrowly scoped tools from a trusted installation. The default is no servers.

Example for an operator-installed research server under `model.turn_runtimes.acp_session`:

```yaml
mcp_servers:
  research: ["/opt/agent/bin/python", "-I", "-B", "/opt/tools/hermes_web.py", "/opt/agent", "parallel"]
```

Use the Hermes Agent interpreter and source tree with the optional `hermes-cli-coder/scripts/hermes_web.py` adapter. It uses external public search and extraction services. Only submit public queries and URLs. Keep sandbox flags and permission handling unchanged.
- `timeout_seconds`: per-turn absolute wall-clock timeout (default `300`). Set to `0` to disable the absolute cap; this is accepted only when `idle_timeout_seconds` is also set. Startup keeps its own `startup_timeout_seconds` bound either way.
- `startup_timeout_seconds`: wall-clock timeout for `initialize` + `session/new` (default `15`).
- `idle_timeout_seconds`: optional no-progress guard (disabled by default) backed by Hermes Agent's `agent.turn_watchdog`. It starts after startup and counts only non-empty agent messages/thoughts and meaningful tool activity, not heartbeats, empty updates or usage reports. In-flight tools get a bounded grace window; repeated identical tool failures warn and then stop the turn. Warnings are forwarded through `emit_tool_progress` as `_watchdog` events. `timeout_seconds`, when non-zero, remains the absolute cap including startup. Both stops fail with `acp_timeout`; the message says whether the turn was idle, repeated a failure, or hit the absolute cap.
- `preflight`: optional list of `{command, message?, timeout_seconds?}` checks run before spawning the ACP server; non-zero exit fails fast with `acp_preflight_failed`.
- `prompt_prefix`: optional text prepended to each user prompt.

On timeout, idle/repeated-failure stops, and interruption, the plugin cancels the session, terminates the subprocess, and returns bounded partial assistant text (never thoughts) with `failed=True`. It does not retry the turn.

Failure exit reasons: `acp_config_error`, `acp_invalid_input`, `acp_preflight_failed`, `acp_permission_denied`, `acp_timeout`, `acp_process_error`, and `acp_empty_response`. Denied tool calls and subprocess `stderr` tails are surfaced in failure responses so callers do not blindly retry broken setups.

When the active working directory is empty, `$HOME`, or `/`, the subprocess runs in a disposable temporary directory.

See [examples/agy-readonly.yaml](examples/agy-readonly.yaml) for a read-only worker profile example.

## Test

```sh
PYTHONPATH=/path/to/hermes pytest
```

The idle/watchdog tests import the host's `agent.turn_watchdog`, so its parent directory must be on `PYTHONPATH`.

## License

[MIT](LICENSE)
