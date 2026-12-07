# Security Policy

## Trust Boundaries & Non-Goals

`agentkit-runtime-core` is an **orchestration state machine**, not a security sandbox, a daemon, or a durable store:

- **Approval is NOT containment**: `WaitingApproval` and `RuntimeCommand::ResolveApproval` verify the frozen `call_id`, `args_hash`, and `policy_version` of a tool call (plus its `operation_id` and `runtime_incarnation`) before the loop hands it to `RunTool`; `target_scope` is opaque policy context carried from `AuthorizeTool` to `RequestApproval` and `RunTool`, not a resolution check. They do **not** isolate filesystem access, symlinks, shell commands, network calls, or OS processes. Always enforce OS/container sandboxing in the embedding `Host`'s authorization and tool execution handlers for `Operation::AuthorizeTool` and `Operation::RunTool`.
- **The loop executes nothing by itself**: every external effect is an `Operation` that the embedding `Host` chooses to dispatch. A `Host` that provides no tool runner or approval handler cannot execute or approve anything by accident.
- **`ToolAuthorizationMode::SkipInTests` is test-only**: it skips `Operation::AuthorizeTool`, so every tool call goes straight to `RunTool` with the arguments the model supplied — no policy check, no argument rewrite, no approval. The default is `Always`; never ship `SkipInTests` where untrusted prompts or models can reach it.
- **Nothing is durable until the `Host` commits it**: the core performs no I/O. A step that was not committed by the embedding `Host` is lost on crash, and `Runtime::recover` can only rebuild from what was committed. Commit a step's `StepOutput` before dispatching its `Operation`s.
- **Authentication & multi-tenancy belong in your service layer**: `SessionId`, `ThreadId`, `target_scope`, and `RuntimeIncarnation` are correlation/fencing primitives, not authentication tokens. Derive authorized scopes exclusively from authenticated principals in your daemon/API layer.
- **No secret redaction inside core**: redact credentials and sensitive secrets from tool outputs and logs inside your embedding `Host`'s tool runner, model provider, and exporter layers, before anything is persisted or broadcast.

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Instead, report vulnerabilities privately via the repository's GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) with:

- A clear description of the issue and affected crate/version;
- Minimal reproduction steps or failing test case;
- Potential impact and any suggested mitigation.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
