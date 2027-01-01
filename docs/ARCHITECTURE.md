# Architecture Guide

This repository contains one library crate, **`agentkit-runtime-core`**: a pure Sans-I/O, callback-free, single-writer agent loop (`#![forbid(unsafe_code)]`). It depends only on `serde`, `serde_json`, and `thiserror`.

Everything that touches the outside world belongs to the embedding `Host`: dispatching `Operation`s to model providers, authorizers, tools, and compactors; making each step durable; and serving transcripts to UIs. The `Store` trait, the SQLite adapter, and the Tokio `Host` that shipped inside `agentkit-runtime` `0.1` were removed in `0.2` ([ADR-0004](adr/0004-pure-loop-core-persistence-belongs-to-the-host.md)).

All domain terms follow [GLOSSARY.md](../GLOSSARY.md).

---

## 1. Four-Way Data Flow & Single-Stepper `Runtime`

Every interaction with `Runtime` uses four directional pure-data concepts:

- **`RuntimeCommand`** (caller → `Runtime`): external intent (`Prompt`, `ContinueRun`, `Steer`, `FollowUp`, `Abort`, `ResolveApproval`, `SetSystemPrompt`, `UpdateSessionSurface`, `Compact`, `Wait`, `CloseThread`).
- **`Operation`** (`Runtime` → caller): pure-data request for external work, in exactly six variants: `RunModel`, `AuthorizeTool`, `RequestApproval`, `RunTool`, `CompactContext`, `Cancel`.
- **`OperationResult`** (caller → `Runtime`): authoritative completion receipt for the operations that have one — `RunModel`, `AuthorizeTool`, `RunTool`, and `CompactContext`. `RequestApproval` resolves exclusively via `RuntimeCommand::ResolveApproval` (see [ADR-0003](adr/0003-first-class-approval-and-command-seam.md)), and `Cancel` is fire-and-forget with no result variant.
- **`RuntimeEvent`** (`Runtime` → observers): authoritative state fact tagged with `DurabilityClass`.

### `StepOutput`: one step, one delta

`ingest_command` and `ingest_result` validate synchronously and buffer inputs without advancing state. `Runtime::step(logical_time)` is the only per-tick state-advancing entry point; it returns everything the step changed. (`attach_thread` also mutates durable state — it registers the thread and may advance `next_entry_id` — so a caller persists the checkpoint after it.)

| Field | Meaning |
| --- | --- |
| `state_changed` | `true` whenever any durable `Runtime` field moved: an admitted command, a new thread, a new entry, any `Operation`, any non-`Diagnostic` event, or a phase/deadline/counter/queue change. The logical clock alone does not count, so a pure no-op tick (for example only an ignored stale receipt) reports `false`. |
| `command_outcomes` | Exactly one `CommandOutcome` (`Admitted` / `Rejected`) per command buffered by `ingest_command` and evaluated in this step, in processing order. |
| `new_threads` | `ThreadHeader` of every child created by `spawn_agent` in this step. Threads attached by the caller are not listed here. |
| `new_entries` | Every transcript entry appended in this step, keyed by owning thread, in append order. |
| `operations` | Outbound `Operation` requests. A durable caller dispatches them only after the step is committed. |
| `events` | `RuntimeEvent` facts of the step. |
| `next_wakeup` | Earliest deadline the caller must arm a timer for, if any. |

### Canonical 5-phase `step(logical_time)`

1. **Monotonic time guard**: `now < last_logical_time` returns `CoreError::NonMonotonicTime` with zero state mutation.
2. **Deadline expiration**: `now >= deadline` is due — run timeouts, approval deadlines, wait timeouts, compaction deadlines, and model retry backoff.
3. **Same-tick `ToolResult` settlement first**: a `ToolResult` arriving in the same tick as an `Abort` is recorded first, so confirmed side effects are never downgraded to `SideEffectStatus::Unknown`.
4. **Priority commands, then the rest**: `Abort` / `CloseThread` / `ResolveApproval` first, then the remaining buffered receipts and commands.
5. **Thread advancement & wakeup**: advances each `Thread` in deterministic order, emitting `Operation`s and `RuntimeEvent`s, then computes the earliest `next_wakeup`.

### Admission: eager rejection vs. step outcomes

`ingest_command` validates against the current state of the thread. An `Err` is an **eager rejection**: nothing was buffered, and the caller can report it immediately. An accepted command is buffered and **re-validated** when `step()` evaluates it, because something earlier in the same step — an `Abort`, a `CloseThread`, an expired deadline — may have invalidated it. Re-validation yields `CommandOutcome::Rejected { command_id, error }` in `command_outcomes`; a command is never dropped silently.

`SetSystemPrompt` and `UpdateSessionSurface` are admitted on every non-`Closed` thread status. `UpdateSessionSurface` replaces the in-memory `RuntimeConfig::tools` and `RuntimeConfig::default_system_prompt`, emits a durable `SessionSurfaceUpdated { signature, tool_count }` event, and leaves threads, transcripts, and checkpoint state untouched. The Host applies it at a safe boundary and persists the matching summary snapshot in the same commit frame.

Two commands decide their own fate inside their handlers instead of the generic re-validation:

- `Prompt`: a `Prompt` buffered while the thread is `Compacting` queues and reports `CommandOutcome::Admitted` in the step that evaluates it (it skips generic re-validation so it stays admitted if a same-step compaction result already resumed the thread into `Running`, and starts once compaction succeeds or settles with compaction's terminal outcome on failure/timeout/abort).
- `ResolveApproval`: a resolution whose approval no longer exists is `Rejected` by the handler, which also emits an `ApprovalResolutionRejected` diagnostic.

### Protocol Errors vs. Async Races

- **Protocol violations** (`wrong_kind`, unknown `OperationId`, mismatched `ThreadId`/`RunId`/`StepId`/`CallId`/`attempt`, future `RuntimeIncarnation`) fail loudly with `CoreError`.
- **Expected async races** (stale `RuntimeIncarnation`, late receipts after cancel/timeout, duplicate receipts) are accepted by `ingest_result`, idempotently ignored during `step()`, and reported as `Diagnostic` events with zero transcript writes.

---

## 2. Fencing & Canonical Hashing

`Runtime` carries two fencing primitives. The third, `OwnerEpoch`, is a service-layer lease on a storage session and lives in the embedding daemon:

1. **`(RuntimeIncarnation, OperationId)`**: every `Runtime::recover` increments `RuntimeIncarnation`, and `OperationId` (along with `RunId`, `StepId`, `EntryId`, and child `ThreadId`) is derived from the monotonic `IdCounters` carried in the checkpoint. A receipt from a previous process life can never complete new work.
2. **Non-reusable `ThreadId`**: once attached or spawned within a `Session`, a `ThreadId` can never be reused, preventing stale workers from updating recreated threads.

Canonical tool arguments (`args_hash`) and compaction inputs (`context_hash`) use an independent **RFC 8785 (JCS)** serializer and FIPS 180-4 SHA-256 implementation (UTF-16 code-unit key ordering, ECMAScript `Number::toString`, lowercase `\u00xx` escaping). The result stays byte-identical even if another crate in a downstream workspace enables `serde_json/preserve_order`; `tests/preserve-order-regression` pins that property.

---

## 3. Tool Authorization, Batch Ordering & First-Class Approvals

See [ADR-0002](adr/0002-callback-free-pure-data-core.md) and [ADR-0003](adr/0003-first-class-approval-and-command-seam.md).

- Every recognized, well-formed non-collab tool call first emits `Operation::AuthorizeTool` (configurable via `ToolAuthorizationMode::Always | SkipInTests`; the default is `Always`). Policy checks, pre-tool hooks, and argument rewriting happen exclusively here. Unknown tools, empty or duplicate `call_id`s, and malformed (non-object) arguments are settled in-core as errors without an authorization operation.
- If authorized with `RequireApproval`, `Runtime` freezes `(canonical_arguments, args_hash, schema_version, target_scope, policy_version, approval_deadline)` and emits `Operation::RequestApproval`. Once the batch is quiescent — no sibling call authorizing or executing — the thread enters `ThreadStatus::WaitingApproval`, pauses `run_timeout`, and releases its concurrency slot. In an all-`shared` batch an approval can be pending while the thread is still `Running` and keeps its slot.
- Human decisions arrive solely via `RuntimeCommand::ResolveApproval` (with `#[serde(deny_unknown_fields)]` preventing argument smuggling). If the concurrency pool is full on approval, the thread enters `ThreadStatus::Running` with internal `RunPhase::AwaitingSlot` (FIFO resumption, `run_timeout` still paused).
- **Batch ordering**: any batch containing a `sequential` tool, a `RunInterruptingTool` (`interrupts_run = true`), an unknown tool, or a built-in collab tool runs strictly sequentially; all-`shared` batches authorize and execute concurrently (including parallel `WaitingApproval` requests). All `ToolResult` entries commit in strict assistant call order.
- **`RunInterruptingTool`**: clean completion settles the `Run` with `RunOutcome::InputRequired` and transitions to `ThreadStatus::WaitingInput`, unless a `Steer` is already pending on the same `Run`, in which case the `Run` continues with the steer. Errors return to the model normally.

The loop has no write-ahead barrier. An approval exists durably only once the `Host` commits the step that requested it; that commit is what makes a `WaitingApproval` pause survive a crash (Section 6).

---

## 4. Mid-Run Control (`Prompt` / `Steer` / `FollowUp`)

`Abort`, `Steer` and `FollowUp` require the `ControlTarget` originally observed in `inspect_graph().threads`. Never fill in a missing target from current state. `RuntimeCommand::control_target()` returns that submitted identity; the Host can compare it to `Runtime::control_target(thread_id)` without reading the graph before guarding cancellation. The Runtime checks the same identity at ingestion and again immediately before application. A lost or replaced target yields `ControlTargetChanged` (`control_target_changed`).

Each target names its Session, Thread and RuntimeIncarnation. Runs use their RunId, including during a tool-call wait or when suspended by overflow Compaction. A standalone Compaction uses its OperationId, while a standalone wait preserves its original Wait CommandId together with a monotonic runtime OperationId allocated for that active wait. Reusing the same Wait command identity in one incarnation therefore cannot make an old target match a later Wait. Only `Abort` accepts standalone targets. Target numeric IDs are canonical decimal strings; legacy checkpoints without a standalone wait OperationId remain readable and settle on recovery. `CloseThread` and `ResolveApproval` retain their independent scopes.

| `ThreadStatus` | `Prompt` (new `RunId`) | `Steer` (same `RunId`) | `FollowUp` (same `RunId`) |
| --- | --- | --- | --- |
| `Idle` / `WaitingInput` / `Errored` | Admitted (starts `Run`) | Rejected | Rejected |
| `Running(AwaitModel)` | Rejected (`ThreadBusy`) | Admitted (waits for `ModelResult`, skips any returned tool calls with `skipped_by_steer`) | Admitted (FIFO) |
| `Running(AwaitAuthorize / AwaitTools / AwaitingSlot)` | Rejected (`ThreadBusy`) | Admitted (cancels pending authorization, skips unstarted tools, waits for in-flight `RunTool`) | Admitted (FIFO) |
| `WaitingApproval` | Rejected (`ThreadBusy`) | Admitted (exits approval, skips pending/unstarted tools with `SideEffectStatus::None`) | Admitted (FIFO) |
| `WaitingAgents` | Rejected (`ThreadBusy`) | Admitted for a `wait_agents` tool-call wait (settles the `Wait` with `interrupted_by_steer`, keeps the children running); a standalone `Wait` command waiter has no active run and rejects Steer/FollowUp with `InvalidStateForCommand` | Admitted for a `wait_agents` tool-call wait; rejected for a standalone `Wait` command waiter |
| `Compacting` | Queued; `Admitted` is reported in the step that evaluates it, and it starts when the compaction succeeds (or settles with the compaction's terminal outcome on failure/timeout/abort) | Rejected | Rejected |
| `Closed` | Rejected | Rejected | Rejected |

Only one of `Prompt` / `ContinueRun` / `Wait` / `Compact` may be buffered per thread per step (except multiple `Prompt`s may queue in FIFO order while the thread is `Compacting`); a conflicting command is rejected with `ThreadBusy` (`WaitingAgents` for `Wait`, `Compacting` for `Compact` or when a `Compact` is already buffered, otherwise `Running`). All threads share this one lifecycle; there is no per-thread persistence mode.

`ContinueRun` starts a **new** Run on the same Thread, never a queued Prompt. It requires a startable status (`Idle`, `WaitingInput`, or `Errored`), no pending work, a `predecessor_run_id` matching `ThreadSummary::latest_run_id`, and nonblank text. The Runtime repeats these checks at application, so a same-step `CloseThread` preempts the request. The Host verifies interruption provenance, authority, and review versions: a standalone Compaction can overwrite `last_run_outcome` without starting a Run.

An admitted continuation appends the exact text as a User message in the normal context. Match its `CommandOutcome` and durable `RunStarted` by command and Thread to commit the predecessor, successor and `prompt_entry_id` together. Both `predecessor_run_id` and `RunStarted.continued_from` are canonical decimal strings. Ordinary Prompts omit `continued_from`. Run creation does not imply dispatch: a Run can wait for a concurrency slot, or finalization can abort it in the same step without issuing `RunModel`.

---

## 5. Multi-Agent `Thread` Graph, Teardown & `Compaction`

- Built-in sequential tools (`spawn_agent`, `wait_agents`, `close_agent`) are intercepted inside `Runtime` (never emitted as `RunTool`) and governed by `enable_collab_tools`, `max_depth`, `max_children_per_parent`, independent main/sub run slot pools, and optional `require_approval_for_spawn`.
- **Synchronous child creation**: `spawn_agent` (Fresh or Fork) creates the child `Thread` inside the same `step()`. The child's `ThreadHeader` is in `new_threads`, and the seed entries of a Fork are in `new_entries` under the child's id. The parent's step and the child's existence therefore commit atomically, and a half-created orphan is structurally impossible.
- **Fork** copies the safe prefix of the parent's active window — its in-memory transcript after the latest `Compaction` barrier — excluding the in-progress assistant message (the batch that issued the fork) and any incomplete assistant-tool group, so the child never starts with a dangling tool call. `forked_from = Some((parent_id, fork_leaf_id))` is recorded on the `ThreadHeader` and in the `ThreadCheckpoint`.
- `Wait` validates descendant-only targets, deduplicates while preserving caller order, wakes only on `Idle` / `WaitingInput` / `Errored` / `Closed` (never on `WaitingApproval` or `AwaitingSlot`), settles only the waiter on timeout, and delivers background `subagent_completed` notices according to `suppress_parent_notify`.
- `CloseThread` cancels in-flight operations and closes the target and every descendant strictly parent-before-child, all inside the same `step()`. What happens to their history is the `Host`'s decision.
- `Compaction` uses a single `Operation::CompactContext` path. On success the barrier entry carrying the `CompactionSummary` is appended and every entry before the kept tail is trimmed from memory, moving `active_from_entry_id` to the first surviving entry. The trimmed entries stay readable in the `Host`'s store. On failure, timeout, or `Abort`, queued child notices are retained while queued `Prompt`s settle immediately with `Failed(CompactionFailed)` or `Aborted`, preventing overflow loops.

---

## 6. Checkpoints & Crash Recovery

- **`Runtime::checkpoint() -> CoreCheckpoint`** is O(1) in transcript size. It holds `schema_version` (`SCHEMA_VERSION = 2`), `session_id`, `runtime_incarnation`, `last_logical_time`, `counters`, `known_thread_ids`, the two slot queues, and one `ThreadCheckpoint` per thread: window bounds (`active_from_entry_id`, `leaf_id`), `forked_from`, the pinned `SystemPrompt`, status, active run / wait / compaction, queues and notices, and the last run outcome. No `TranscriptEntry` body is inlined.
- **`Runtime::recover(config, checkpoint, active_entries, logical_time, policy)`** rebuilds a `Runtime` from a checkpoint plus the complete active window of every thread and returns `(Runtime, StepOutput)`:
  - Structural checkpoint and window violations return `CoreError::CorruptedCheckpoint`: entry ids must be strictly increasing and below `counters.next_entry_id`, and each window must start at its `active_from_entry_id` and end exactly at its `leaf_id`. A schema version other than `2` returns `UnsupportedSchemaVersion`, and malformed thread ids return `InvalidThreadId`.
  - `RuntimeIncarnation` is incremented and every monotonic counter is preserved. Slot queues start empty; the next `step()` re-grants slots.
  - **Zero external replay**: `RunModel`, `AuthorizeTool`, and `RunTool` are never re-emitted. An unfinished `RunTool` settles as `interrupted` with `SideEffectStatus::Unknown`; `RunModel` and `AuthorizeTool` settle with `SideEffectStatus::None`. Every synthesized entry is reported in `new_entries`.
  - A purely quiescent `WaitingApproval` whose deadline is still ahead is preserved under `RecoveryPolicy::PreserveValidApprovals` and re-issues `Operation::RequestApproval` under fresh `OperationId`s. Otherwise the approval expires: `RecoveryPolicy::ExpireApprovals` or `now >= approval_deadline` settles the run as `Interrupted` and the thread as `Errored`.
  - Any other thread with an in-flight run settles to `Errored`, as does a thread whose compaction was interrupted (`CompactionFailed`). A `WaitingAgents` waiter never resumes: it receives a `WaitCompleted` result marked `Recovered`.
  - Threads that were `Idle`, `WaitingInput`, `Errored`, or `Closed` keep their status.
  - The returned `state_changed` is always `true`. The caller commits the recovery `StepOutput` before dispatching its `Operation`s or releasing its `events`.

---

## 7. Service / Daemon Extension Seams

To build a durable daemon on top of `agentkit-runtime-core` without modifying it:

1. **`StepOutput` is the unit of work.** When `state_changed` is `true`, commit `new_threads`, `new_entries`, `events`, the admitted commands, and the `CoreCheckpoint` in one transaction of your own store.
2. **`DurabilityClass`** on every `RuntimeEvent` tells the caller which events are facts and which are diagnostics.
3. **`CommandId`** correlation on `RuntimeCommand` and `CommandOutcome` supports outer idempotency mapping.
4. **Opaque `target_scope`, `policy_version`, and `metadata`** are preserved end-to-end across `AuthorizeTool`, `RequestApproval`, and `RunTool`.

Authentication, multi-tenancy, `OwnerEpoch` fencing, and the storage schema belong to the daemon. See [SECURITY.md](../SECURITY.md).
