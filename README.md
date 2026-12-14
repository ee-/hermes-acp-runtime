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
- `env_passthrough`: explicit allowlist of environment variables forwarded to the subprocess so Hermes model credentials never leak.
- `timeout_seconds`: per-turn wall-clock timeout (default `300`).
- `startup_timeout_seconds`: wall-clock timeout for `initialize` + `session/new` (default `15`).
- `idle_timeout_seconds`: optional no-progress timeout (disabled by default). The clock starts after startup and resets only on non-empty agent messages/thoughts and meaningful tool calls/results, not heartbeats or empty updates. `timeout_seconds` remains the absolute cap including startup: `startup_timeout_seconds: 15`, `idle_timeout_seconds: 300`, and `timeout_seconds: 1800` allow a long turn that keeps progressing while stopping a stalled one after five minutes. Both limits fail with `acp_timeout`; the message says whether the turn was idle or hit the absolute cap.
- `preflight`: optional list of `{command, message?, timeout_seconds?}` checks run before spawning the ACP server; non-zero exit fails fast with `acp_preflight_failed`.
- `prompt_prefix`: optional text prepended to each user prompt.

Failure exit reasons: `acp_config_error`, `acp_invalid_input`, `acp_preflight_failed`, `acp_permission_denied`, `acp_timeout`, `acp_process_error`, and `acp_empty_response`. Denied tool calls and subprocess `stderr` tails are surfaced in failure responses so callers do not blindly retry broken setups.

When the active working directory is empty, `$HOME`, or `/`, the subprocess runs in a disposable temporary directory.

See [examples/agy-readonly.yaml](examples/agy-readonly.yaml) for a read-only worker profile example.

## Test

```sh
pytest
```

## License

[MIT](LICENSE)
