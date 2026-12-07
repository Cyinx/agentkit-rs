---
status: accepted
---

# First-Class `WaitingApproval` State and `RuntimeCommand::ResolveApproval` Seam

Human tool approval in a remote or background agent can span minutes or hours while starting zero external side effects, and approval decisions are authenticated user mutations rather than worker callbacks. We therefore model `WaitingApproval` as a first-class `ThreadStatus` in `agentkit-runtime-core` (distinct from `Running` and `WaitingInput`) and deliberately break `Operation`/`OperationResult` symmetry for approvals: `Runtime` emits `Operation::RequestApproval` to present the prompt, while the human decision enters exclusively via `RuntimeCommand::ResolveApproval`.

## Considered Options

- **Transparent approval blocking inside `Host` tool workers (rejected)**: Prevents the core from distinguishing zero-side-effect approval waits from in-doubt running tools on crash recovery, causes run wall-clock timeouts to kill pending approvals, and lets human wait time starve bounded run concurrency pools.
- **Symmetrical `OperationResult::Approval` from `Host` (rejected)**: Human approval decisions come from external clients and require service-layer authentication, idempotency keys, and `OwnerEpoch` validation; accepting them as worker completions (or via both command and result paths) risks dual-entry guard bypasses.
- **First-class `WaitingApproval` + `RuntimeCommand::ResolveApproval` (chosen)**: Aligns approval resolution with the external mutation boundary while giving the core explicit control over timeouts, concurrency slots, and side-effect-free recovery.

## Consequences

- Entering `WaitingApproval` suspends `run_timeout` (only `approval_deadline` advances) and releases active run concurrency slots; resuming into a full pool waits cleanly in internal `RunPhase::AwaitingSlot`.
- On restart/recovery, a purely quiescent `WaitingApproval` with `now < approval_deadline` is preserved seamlessly for UI continuity (unless overridden by `RecoveryPolicy::ExpireApprovals`), while half-crashed mixed batches settle cleanly as `interrupted` with `side_effect_status = None`.
- `RequestApproval` has no corresponding `OperationResult`; `RuntimeCommand::ResolveApproval` is the sole state-transition entry for approving or denying a frozen `(call_id, args_hash, policy_version)` request.
