---
status: accepted
---

# Callback-Free Pure-Data Core with Explicit `Operation::AuthorizeTool`

Some Sans-I/O agent runtimes inject synchronous pure-memory callback hooks (tool resolvers, prompt resolvers, context transforms, tool gates, before/after lifecycle hooks) directly into the kernel. In `agentkit-runtime-core`, we eliminate all synchronous user callbacks and hook traits: configuration and system prompts flow in as pure data, provider-specific context transforms live in the `Host` provider adapter, and pre-execution tool policy, `before_tool` hooks, and argument rewriting converge on an explicit `Operation::AuthorizeTool` seam.

## Considered Options

- **Synchronous pure-memory trait callbacks in `agentkit-runtime-core` (rejected)**: Introduces panic-isolation boilerplate inside the core state machine, risks interior-mutability determinism leaks across replay, and blurs ownership of workspace/sandbox policy that belongs outside the core.
- **Static approval tiers on `ToolSpec` only (rejected)**: Cannot express path-based workspace rules, cached grants, or pre-approval hooks and argument rewrites without leaking policy logic into `RunTool` after approval is already frozen.
- **Callback-free core + `Operation::AuthorizeTool` (chosen)**: Keeps `agentkit-runtime-core` strictly deterministic and panic-free while giving hooks, policy evaluation, and argument rewriting a single explicit seam before approval or execution.

## Consequences

- `agentkit-runtime-core` invokes zero user closures or callback traits during `step()`.
- Argument rewriting is permitted only inside `AuthorizeTool` before approval freezes `(canonical_args, args_hash, target_scope, policy_version)`; post-approval rewrites are structurally impossible, closing guard-bypass paths.
- Minimal unit tests that do not exercise authorization can configure `ToolAuthorizationMode::SkipInTests` (production default is `Always`).
- `SystemPrompt` is versioned pure data updated via `RuntimeCommand::SetSystemPrompt` and pinned in the thread log across `Compaction`.
