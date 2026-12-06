# Security Policy

## Trust Boundaries & Non-Goals

`agentkit-runtime` is an **orchestration state machine and host driver**, not a security sandbox:

- **Approval is NOT containment**: `WaitingApproval` and `RuntimeCommand::ResolveApproval` verify that a frozen `(call_id, args_hash, policy_version, target_scope)` tool call was explicitly approved before execution. They do **not** isolate filesystem access, symlinks, shell commands, network calls, or OS processes. Always enforce OS/container sandboxing inside your `ToolRunner` and `ToolAuthorizer` implementations.
- **`AllowAllAuthorizer` is dev/demo only**: `agentkit_runtime_host::AllowAllAuthorizer` approves every tool call unconditionally. Never ship it in production deployments where untrusted prompts or models can invoke side-effecting tools.
- **Fail-closed defaults**: When `tool_authorizer`, `tool_runner`, `approval_handler`, or `compactor` are omitted (`None`) on `HostConfig`, `Host` fails closed and never silently auto-executes or auto-approves tools.
- **Authentication & multi-tenancy belong in your service layer**: `SessionId`, `ThreadId`, `target_scope`, and `OwnerEpoch` are correlation/fencing primitives, not authentication tokens. Derive authorized scopes exclusively from authenticated principals in your daemon/API layer.
- **No secret redaction inside core**: Redact credentials and sensitive secrets from tool outputs and logs inside your `ToolRunner` / `ModelProvider` / exporter layers before persistence or broadcast.

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Instead, report vulnerabilities privately via the repository's GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) with:

- A clear description of the issue and affected crate/version;
- Minimal reproduction steps or failing test case;
- Potential impact and any suggested mitigation.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
