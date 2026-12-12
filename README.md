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
      delegation_only: true
      timeout_seconds: 300
      env_passthrough: ["HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR"]
      prompt_prefix: ""
```

- `command` (required): argv list passed directly to `create_subprocess_exec` (no shell). `~` is expanded on `command[0]`.
- `permissions`: currently only `deny` (cancels every `session/request_permission` request).
- `delegation_only`: when `true`, refuses direct interactive turns and only runs when spawned as a subagent. Optional `delegation_only_message` customizes the refusal text.
- `env_passthrough`: explicit allowlist of environment variables forwarded to the subprocess so Hermes model credentials never leak.
- `timeout_seconds`: per-turn wall-clock timeout (default `300`).
- `prompt_prefix`: optional text prepended to each user prompt.

When the active working directory is empty, `$HOME`, or `/`, the subprocess runs in a disposable temporary directory.

See [examples/agy-readonly.yaml](examples/agy-readonly.yaml) for a read-only worker profile example.

## Test

```sh
pytest
```

## License

[MIT](LICENSE)
