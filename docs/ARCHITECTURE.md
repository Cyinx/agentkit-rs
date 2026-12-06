# Architecture Guide

`agentkit-runtime` separates deterministic agent orchestration from asynchronous I/O and durable storage using a **three-layer architecture** wrapped by a thin umbrella crate:

1. **`agentkit-runtime-core`**: Pure Sans-I/O, callback-free, single-writer state machine (`#![forbid(unsafe_code)]`).
2. **`agentkit-runtime-store`**: Atomic `CommitBatch` persistence seam (`Store` trait, `MemoryStore`, and optional `SqliteStore` in WAL mode).
3. **`agentkit-runtime-host`**: Single-writer Tokio driver owning `Runtime`, executing off-loop workers, gating transient streams, and coordinating shutdown and recovery.
4. **`agentkit-runtime`**: Thin umbrella facade re-exporting all layers behind Cargo feature flags (`default = ["host", "sqlite"]`).

All domain terms follow [GLOSSARY.md](../GLOSSARY.md).

---

## 1. Four-Way Data Flow & Single-Stepper `Runtime`

Every interaction with `Runtime` uses four directional pure-data concepts:

- **`RuntimeCommand`** (caller → `Runtime`): external intent (`Prompt`, `Steer`, `FollowUp`, `Abort`, `ResolveApproval`, `SetSystemPrompt`, `Compact`, `Wait`, `CloseThread`, `ConvergeClosingThreads`).
- **`Operation`** (`Runtime` → `Host`): pure-data request for external work (`RunModel`, `AuthorizeTool`, `RequestApproval`, `RunTool`, `CompactContext`, `PersistCommitBatch`, `LoadThread`, `CreateThread`, `ForkThread`, `DeleteThread`, `Cancel`).
- **`OperationResult`** (`Host` → `Runtime`): authoritative completion receipt for an `Operation` (except `RequestApproval`, which resolves exclusively via `RuntimeCommand::ResolveApproval`; see [ADR-0003](adr/0003-first-class-approval-and-command-seam.md)).
- **`RuntimeEvent`** (`Runtime` → observers): authoritative state fact tagged with `DurabilityClass`.

### Canonical 6-Phase `step(logical_time)`

`ingest_command` and `ingest_result` perform synchronous validation and buffer inputs without advancing state. `Runtime::step(logical_time)` is the **sole** public state-advancing entry point and runs six deterministic phases:

1. **Monotonic time guard**: `now < last_logical_time` returns `CoreError::NonMonotonicTime` with zero state mutation.
2. **Deadline expiration**: `now == deadline` is treated as expired across run timeouts, approval deadlines, wait timeouts, compaction deadlines, model retry backoff, and persist retry backoff.
3. **Known `ToolResult` settlement first**: Any `ToolResult` arriving in the same logical tick as `Abort` is recorded first so confirmed side effects are never discarded as `SideEffectStatus::Unknown`.
4. **Control commands & remaining receipts**: Applies `CloseThread` / `ConvergeClosingThreads` / `Abort`, then `ResolveApproval`, then remaining buffered `OperationResult` receipts and admitted commands.
5. **Thread advancement**: Advances each `Thread` in deterministic order, emitting outbound `Operation` requests and `RuntimeEvent` records.
6. **Persistence assembly & wakeup**: Assembles atomic `PersistCommitBatch` operations (both for non-empty `DirtyCut`s and snapshot-only durable state changes such as clean close, abort, failure, or restore) and computes the earliest `next_wakeup`.

### Protocol Errors vs. Async Races

- **Host protocol violations** (`wrong_kind`, unknown `OperationId`, mismatched `ThreadId`/`RunId`/`StepId`/`CallId`/`attempt`, future `RuntimeIncarnation`) fail loudly with `CoreError`.
- **Expected async races** (stale `RuntimeIncarnation`, late receipts after cancel/timeout, duplicate receipts) are idempotently ignored with a diagnostic `RuntimeEvent` and zero transcript writes — except late `CreateThread` / `ForkThread` successes matching `OrphanCleanupPending`, which trigger `Operation::DeleteThread`.

---

## 2. Minimal Orthogonal Fencing & Canonical Hashing

Instead of proliferation of overlapping per-subsystem generation counters, `agentkit-runtime` uses **three core fencing primitives**:

1. **`OwnerEpoch`** *(strictly outside `agentkit-runtime-core`)*: Monotonic service-layer lease token attached by `Host` and verified atomically by `Store` on every write. A `StaleOwnerEpoch` failure immediately transitions `Runtime` into the halted `OwnerFenced` state without retry.
2. **`(RuntimeIncarnation, OperationId)`** *(inside `agentkit-runtime-core`)*: Every `Runtime::restore` increments `RuntimeIncarnation`, and `OperationId` (along with `RunId`, `StepId`, `EntryId`, `CheckpointId`, and child `ThreadId`) is derived from persisted monotonic `IdCounters`.
3. **Non-reusable `ThreadId`**: Once registered or spawned within a `Session`, a `ThreadId` can never be reused, preventing stale workers from updating recreated children.

Canonical tool arguments (`args_hash`) and compaction inputs (`context_hash`) use an independent **RFC 8785 (JCS)** serializer and FIPS 180-4 SHA-256 implementation (UTF-16 code-unit key ordering, ECMAScript `Number::toString`, lowercase `\u00xx` escaping). This remains byte-identical even if another crate in a downstream workspace enables `serde_json/preserve_order`.

---

## 3. Tool Authorization, Batch Ordering & First-Class Approvals

See [ADR-0002](adr/0002-callback-free-pure-data-core.md) and [ADR-0003](adr/0003-first-class-approval-and-command-seam.md).

- Every non-collab tool call first emits `Operation::AuthorizeTool` (configurable via `ToolAuthorizationMode::Always | SkipInTests`; default `Always`). Policy checks, pre-tool hooks, and argument rewriting happen exclusively here.
- If authorized with `RequireApproval`, `Runtime` freezes `(canonical_arguments, args_hash, schema_version, target_scope, policy_version, approval_deadline)`, commits the WAL barrier (for Durable threads), enters `ThreadStatus::WaitingApproval`, pauses `run_timeout`, releases the active run concurrency slot, and emits `Operation::RequestApproval`.
- Human decisions arrive solely via `RuntimeCommand::ResolveApproval` (with `#[serde(deny_unknown_fields)]` preventing argument smuggling). If the concurrency pool is full on approval, the thread enters `ThreadStatus::Running` with internal `RunPhase::AwaitingSlot` (FIFO resumption, `run_timeout` still paused).
- **Batch ordering**: Any batch containing a `sequential` tool, `RunInterruptingTool` (`interrupts_run = true`), unknown tool, or built-in collab tool runs strictly sequentially; all-`shared` batches authorize and execute concurrently (including parallel `WaitingApproval` requests). All `ToolResult` entries commit in strict assistant call order.
- **`RunInterruptingTool`**: Clean completion settles the `Run` with `RunOutcome::InputRequired` and transitions to `ThreadStatus::WaitingInput`. Errors return to the model normally.

---

## 4. Mid-Run Control (`Prompt` / `Steer` / `FollowUp`)

| `ThreadStatus` | `Prompt` (new `RunId`) | `Steer` (same `RunId`) | `FollowUp` (same `RunId`) |
| --- | --- | --- | --- |
| `Idle` / `WaitingInput` / `Errored` | Admitted (starts `Run`) | Rejected | Rejected |
| `PendingCreate` | Queues 1st prompt if no opening task | Rejected | Rejected |
| `Running(AwaitModel)` | Rejected (`busy`) | Admitted (waits for `ModelResult`, skips any tool calls with `skipped_by_steer`) | Admitted (FIFO) |
| `Running(AwaitAuthorize / AwaitTools)` | Rejected (`busy`) | Admitted (cancels pending auth, skips unstarted tools, waits for in-flight `RunTool`) | Admitted (FIFO) |
| `WaitingApproval` | Rejected (`busy`) | Admitted (exits approval, skips pending/unstarted tools with `SideEffectStatus::None`) | Admitted (FIFO) |
| `WaitingAgents` | Rejected (`busy`) | Admitted (settles `Wait` with `interrupted_by_steer`, keeps children running) | Admitted (FIFO) |
| `Compacting` | Queued | Rejected | Rejected |
| `Closing` / `OrphanCleanupPending` / `Closed` / `OwnerFenced` | Rejected | Rejected | Rejected |

---

## 5. Multi-Agent Collaboration, Teardown & `Compaction`

- Built-in sequential tools (`spawn_agent`, `wait_agents`, `close_agent`) are intercepted inside `Runtime` (never emitted as `RunTool`) and governed by `enable_collab_tools`, `max_depth`, `max_children_per_parent`, independent main/sub run pools, and optional `require_approval_for_spawn`.
- `Fork` seeds capture complete atomic assistant-tool groups without dangling tool calls.
- `Wait` validates descendant-only targets, deduplicates while preserving caller order, wakes only on `Idle` / `WaitingInput` / `Errored` / `Closed` (never on `WaitingApproval` or `AwaitingSlot`), settles only the waiter on timeout, and delivers background `subagent_completed` notices according to `suppress_parent_notify`.
- Parent-before-child `CloseThread` preserves Durable history (`DeleteThread` is used only for orphan scrubbing). In-flight `CreateThread` / `ForkThread` operations transition to `OrphanCleanupPending` and remain tracked across ticks so late creation successes always emit `DeleteThread`.
- `Compaction` uses a single `Operation::CompactContext` path (backed by either model summarization or a dedicated remote endpoint via `Compactor`). On failure, timeout, or `Abort`, queued child notices are retained while queued `Prompt`s settle immediately with `Failed(CompactionFailed)` or `Aborted` to prevent overflow loops.

---

## 6. Atomic Persistence, WAL Barriers & Crash Recovery

See [ADR-0001](adr/0001-sqlite-atomic-commit-batch.md).

- **`CommitBatch`**: Atomically commits multi-thread `DirtyCut`s, the matching `RuntimeSnapshot` (with updated `persisted_watermark`, `RuntimeIncarnation`, and `IdCounters`), and optional `CommitExtension` inside one SQLite `BEGIN IMMEDIATE` WAL transaction. Snapshot-only `CommitBatch`es persist transcript-clean transitions (clean close, abort, fatal error, restore).
- **Write-Ahead barrier**: For Durable threads, `Runtime` appends audit entries (`ToolStarted`, `ApprovalRequested`, `ApprovalResolved`) and waits in `RunPhase::AwaitingWal` for the `CommitBatch` ack before emitting any non-`read_only` `RunTool` or `RequestApproval`.
- **Bounded retries**: Transient persist failures pause affected Durable threads and retry with exponential backoff up to `max_persist_retries` (allowing `Abort` and `CloseThread` penetration). Exhaustion settles the active `Run` with `Failed(PersistenceFailed)` and transitions to `Errored` while preserving uncommitted `DirtyCut`s.
- **Restore policy (`Runtime::restore` / `Host::restore`)**:
  - Zero external replay (`RunModel`, `AuthorizeTool`, and `RunTool` are never auto-re-emitted).
  - Unclosed `RunModel` and `AuthorizeTool` settle with `SideEffectStatus::None`; unclosed `RunTool` and committed `ToolStarted` settle with `SideEffectStatus::Unknown`.
  - Purely quiescent `WaitingApproval` with `now < approval_deadline` is preserved seamlessly under `RestorePolicy::PreserveValidApprovals` (re-emitting `RequestApproval` under the new `RuntimeIncarnation`); half-crashed mixed `shared` batches settle cleanly as `interrupted` (`SideEffectStatus::None`).
  - `Store::scan_orphan_threads` scans only unattached Durable child threads (`parent_thread_id IS NOT NULL`), never deleting root threads.

---

## 7. Service / Daemon Extension Seams

To build a multi-client HTTP/WebSocket daemon on top of `agentkit-runtime` without modifying the core:

1. **`DurabilityClass`** on every `RuntimeEvent` for wrapping into cursor-indexed event journals.
2. **`CommandId`** correlation on `RuntimeCommand` for outer idempotency mapping.
3. **`OwnerEpoch` + `CommitExtension`** (`idempotency_key`, `outbox_payload`) committed atomically inside every `Store::commit_batch` transaction.
4. **Opaque `target_scope`, `policy_version`, and `metadata`** preserved end-to-end across `AuthorizeTool`, `RequestApproval`, and `RunTool`.
