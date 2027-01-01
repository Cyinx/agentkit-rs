# Changelog

All notable changes to `agentkit-runtime` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.0] - 2027-01-02

### Breaking changes

- `RuntimeCommand` adds `UpdateSessionSurface(UpdateSessionSurfaceCommand)` and `RuntimeEventPayload` adds `SessionSurfaceUpdated { signature, tool_count }`. Update exhaustive matches (both enums are `#[non_exhaustive]`).

### Added

- `UpdateSessionSurfaceCommand { command_id, thread_id, tools, default_system_prompt, signature }`: at a Host-chosen safe boundary it replaces the in-memory `RuntimeConfig::tools` and `RuntimeConfig::default_system_prompt` (an omitted/`None` default prompt clears the inherited default). `thread_id` routes the command to the session root thread; admission rejects only a `Closed` thread with `ThreadClosed`, while unknown threads remain `ThreadNotFound`. The command never mutates thread transcripts, pinned `SystemPrompt`s, tool authorization/permission fields, or checkpoint state.
- Each admitted `UpdateSessionSurface` emits one durable `RuntimeEventPayload::SessionSurfaceUpdated { signature, tool_count }` correlated by `command_id` and `thread_id` with `run_id`/`step_id` `None`, so `StepOutput::state_changed` is `true` and the Host can commit its summary and audit in the same commit frame.
- New `tests/runtime_surface.rs` coverage for admission, same-step `CloseThread` preemption, command-id correlation/replay, serde round-trip, checkpoint/config separation, fresh child default prompt propagation, and recovery with updated config. Golden command and event fixtures include the new wire shapes.

### Compatibility and recovery notes

- Zero checkpoint schema changes: `RuntimeConfig` is still not persisted in `CoreCheckpoint`/`CoreCheckpointV3`. Existing 0.8.0/0.9.0 checkpoints decode and recover unchanged; `recover_v3` with an updated `RuntimeConfig` makes the next `RunModelOperation.tools` and `context_estimate_tokens` use the supplied tools/default prompt, while existing threads keep their pinned `SystemPrompt` until the Host applies `SetSystemPrompt`.
- `Runtime` still performs no internal command-id deduplication; `CommandId` is correlation metadata and idempotency remains the Host's responsibility. `UpdateSessionSurface` and `SetSystemPrompt` compose in one step/commit frame.

## [0.9.0] - 2026-12-31

### Breaking changes

- `ToolEvidence` and `CallFact` no longer carry `verified_refs` or `unknown_scope`; `ToolEvidence::verified` and `ToolEvidence::with_unknown_scope` are removed. `ToolEvidence` remains the pure-data side-effect metadata carrier (`source`, `remote_id`, `consumed_background_job_id`, `remaining_effect`, `uncertainty_reason`) with `unverified`/`unknown` constructors and `with_*` builders. Update struct literals and remove object-level verified/unknown-scope callers.
- `RunFacts` no longer carries `verified`. Its bounded first-settlement counters are `terminated`, `unknown`, `not_executed`, `overflowed`, and `coverage`. Update struct literals and serialized fixtures that spell out all fields.
- `remaining_effect` is governed solely by the explicit `ToolEvidence.remaining_effect` value; the implicit promotion to `Unknown` when an `unknown_scope` string was present is removed. Adapters that report an uncertain result set `RemainingEffect::Unknown` explicitly (for example through `ToolEvidence::unknown`).

### Compatibility and recovery notes

- Removed metadata was optional review-only annotation without a runtime consumer: side-effect status on errors, `CallFact` core/background fields, `remaining_effect`, and `uncertainty_reason` remain for host execution details, background job tracking, and safe aggregate statistics.
- `CoreCheckpointV3` keeps schema version 3 and its envelope. Existing 0.8.0 checkpoints and `RunSettled` events carrying the removed JSON keys decode and recover unchanged because those structs ignore unknown fields; a compatibility fixture and recovery test pin the 0.8.0 checkpoint, event, and evidence shapes.
- Newly serialized checkpoints, events, call facts, and evidence omit the removed keys; retained fields and all state transitions are unchanged.

## [0.8.0] - 2026-12-29

### Added

- `Runtime::context_estimate_tokens(&ThreadId) -> Option<u64>`: a pure read-only estimate of the input tokens the next `RunModel` operation for that thread would carry. It uses the exact same system prompt, projected active transcript messages, effective tool list, and deterministic estimator as Stage 5b dispatch, sharing the request-part construction with the pressure-compaction check. It does not mutate state, allocate identities, emit events, advance a step, or read I/O.

### Compatibility and recovery notes

- Zero checkpoint format changes, zero wire-protocol field changes, and unchanged state-machine transitions. Existing pressure compaction, provider fitting, and golden fixtures are unchanged; only the private estimator implementation is factored into a shared request-parts helper.

## [0.7.0] - 2026-12-29

### Added

- `CompactionPolicy.pressure_trigger_tokens: Option<u64>` (default `None`, omitted from JSON when `None`) and `CompactionPolicy::with_pressure_trigger_tokens`. When set, Context Pressure Compaction (`CompactionReason::Threshold`) triggers inside an active `Run` at a `Step` dispatch boundary (after queued child notices and steers are appended to the transcript and before the next `RunModel` is issued) whenever the estimated input reaches the threshold, a compaction plan exists, and at least one `Message` entry has been appended after the latest compaction barrier (or the branch has never compacted).
- `estimate_input_tokens(&RunModelOperation) -> u64` and `BLOB_REF_ESTIMATED_TOKENS` (`1_024`): a pure, deterministic input token estimator shared by runtime pressure checks and host-side providers. ASCII text is estimated at `ceil(bytes / 4)`, non-ASCII characters at `1` token each, matching leading system messages are deduplicated like host providers, and `BlobRef` blocks use a fixed placeholder without reading blob bytes. `OperationId`, `deadline` and other routing fields are ignored.
- `Runtime::set_compaction_policy(CompactionPolicy)`: pure in-memory policy replacement with no events, operations or checkpoint mutation. The `Host` persists `RuntimeConfig` changes in its durable store first and calls this afterwards (and after `recover` loads the persisted config).

### Compatibility and recovery notes

- Zero checkpoint format changes, zero `ThreadStatus`/`RunOutcome`/`RuntimeCommand`/`CompactionReason` variant additions, and unchanged golden fixtures. Manual `Compact` admission remains unchanged (`Idle | WaitingInput | Errored`).
- Pressure compactions reuse the overflow suspend/resume machinery (releasing the Run slot and resuming the same `Run` automatically after the compaction barrier) but do not increment `overflow_compactions`, so an earlier pressure compaction never consumes the per-`Run` `auto_compact_on_overflow` retry budget. Only `Overflow` compactions increment `overflow_compactions` (unchanged behavior compared with `0.6.0`, where only overflow compactions carried a suspended run).
- Crash recovery follows the existing fail-closed compaction contract (`recover` never replays an in-flight `CompactContext`): an interrupted pressure compaction settles as `compaction_failed` with no fabricated summary barrier and the untrimmed transcript intact, identical to `Overflow` compactions.

## [0.6.0] - 2026-12-27

### Breaking changes

- `RuntimeCommand` adds `BackgroundNotice(BackgroundNoticeCommand)`. Update exhaustive matches. The command remains distinct from a user Prompt and preserves its notification metadata in the transcript.
- `ToolEvidence` and `CallFact` add optional `remote_id` and `consumed_background_job_id` fields, and `ToolOperationResult` adds optional `background: Option<BackgroundExecution>`. Update struct literals and exhaustive matches; prefer the provided constructors and builders.

### Added

- `BackgroundNoticeCommand` and `BackgroundNoticeCommand::into_prompt` carry daemon-owned background completion notices through Runtime admission with `notification_type = "background_tool_result"`, `job_id`, `tool_name`, and `state` metadata. Notices queue behind active work, approvals, waits, or compaction instead of entering as ordinary user input. A notice for a closed Thread is appended to its transcript without starting a new Run.
- `BackgroundExecution` reports that a tool adapter accepted work which will settle through a separate Host-owned background notice, while the originating `RunTool` still settles once.
- `ToolEvidence::with_remote_id`, `ToolEvidence::with_consumed_background_job`, `OperationResult::with_background`, and the corresponding `CallFact` fields propagate stable background job identity and an atomic notice-consumption marker for Host commit frames.
- `PromptCommand.metadata` is preserved on appended canonical transcript messages.

## [0.5.0] - 2026-12-23

### Breaking changes

- `AbortCommand`, `SteerCommand` and `FollowUpCommand` require an explicit `ControlTarget`. Capture `ThreadSummary::control_target` when choosing the action; a later `ControlTargetChanged` rejection never redirects the command to a successor. Wait targets carry both the initiating `command_id` and a monotonic runtime `operation_id`, so reusing a command id cannot revive an old target. Checkpoints preserve that `operation_id` for active waits while remaining readable for checkpoints written before it existed.
- `RuntimeEventPayload::RunSettled` adds optional `abort_origin`; `ThreadSummary` adds `latest_run_id` (an exact decimal string on the wire) and `has_pending_work`. Update struct literals and exhaustive matches. Older events decode without an origin. Older graph summaries lack a latest identity and conservatively report pending work.
- `RuntimeEventPayload::RunStarted` adds optional `continued_from`. Update struct literals and exhaustive matches. Ordinary Prompts omit this field, and earlier events still decode.

### Added

- `ThreadCheckpoint::has_pending_work()` mirrors live pending work without recovery. `Runtime::last_run_outcome` borrows the existing thread outcome without copying the transcript. Neither the outcome nor its reason establishes abort provenance; persist the actual Run's `RunSettled` with its step.
- `RuntimeCommand::ContinueRun` starts a new Run linked to the same Thread's latest Run or rejects without queuing. `ContinueRunCommand::predecessor_run_id` and `RunStarted.continued_from` use canonical decimal strings. The Host verifies interruption provenance and authorization.

## [0.4.0] - 2026-12-18

### Breaking changes

- Public event, view, receipt, and step-output types have new fields and enum variants. Update struct literals and exhaustive matches. Prefer the `OperationResult` constructors for tool receipts.
- Model responses must agree with the assistant message's ordered tool calls. Use `ModelResponse::from_message` for canonical messages or `ModelResponse::from_legacy_tool_calls` for providers that supply a separate list. Conflicts fail the model operation before tool authorization.
- Recovery rejects missing entries, broken tool groups, and inconsistent checkpoint windows. Hosts must supply the complete active windows.

### Added

- `CallRef` identifies a call across recovery and forks. `OpRef` identifies an operation in one runtime incarnation. `StepOutput` reports each call's first terminal outcome and bounded run summaries, including verified evidence and remaining uncertainty.
- `Runtime::checkpoint_v3` and `Runtime::recover_v3` preserve execution identities, summaries, and coverage. Existing v2 APIs remain available. `checkpoint::decode_checkpoint_envelope` reads either version and marks incomplete legacy coverage.
- `Runtime::step_with_mode` supports finalization without starting new work. `Runtime::step_with_proofs` accepts host evidence for operations that never started. A write-blocked batch drains in-flight work before settling.

### Fixed

- Work that becomes runnable after a concurrency slot is freed can advance in the same step. Shutdown settles buffered inputs and preserves completed tool outcomes.

## [0.3.0] - 2026-12-15

**No API is removed relative to `0.2.0`.** One block reads differently: a `thinking` block is `ContentBlock::Thinking`, no longer `Unknown`.

### Added

- `ContentBlock::Thinking { thinking, extra }`: a model's reasoning as a block of its own beside `Text`, on the wire as `{"type": "thinking", "thinking": "…", "extra": {…}}` ([ADR-0005](docs/adr/0005-thinking-is-a-block-of-its-own-and-the-loop-only-carries-it.md)). The loop carries it and never reads it: it is not the text of a message (`SubagentCompleted.final_text` leaves it out), it neither opens nor closes an assistant-tool group, and a Fork's seed copies it with its entry. Whether a model is shown its earlier thinking again is the `Host`'s and its provider adapters' business; what a provider wants back with a block, a signature for one, travels in `extra`. `ContentBlock::thinking(…)` builds one.
- `tests/thinking_block.rs`: the block through the loop's external interface.

### Changed

- A `thinking` object no longer reads as `ContentBlock::Unknown`. A field a provider put beside `thinking` at the top level of the object is dropped, as it always was from a known block; a `Host` that needs one writes it under `extra`.
- A `ContentBlock::Unknown` whose raw object carries the `thinking` tag is written wrapped as `{"type": "unknown", "raw": …}`, like one that collides with any other known tag.
- The message golden fixture keeps its thinking block with the provider's fields under `extra`, and carries a `redacted_thinking` block for what is still unknown.

## [0.2.0] - 2026-12-08

**Everything below is breaking relative to `0.1.1`.**

### Removed

- Crates `agentkit-runtime-store`, `agentkit-runtime-host`, and the `agentkit-runtime` umbrella facade, together with the `basic_turn`, `human_approval`, and `sqlite_crash_recovery` examples. The repository now contains the single crate `agentkit-runtime-core`.
- Storage operations from `Operation`: `PersistCommitBatch`, `LoadThread`, `CreateThread`, `ForkThread`, `DeleteThread`, and their request and result types.
- `ThreadStatus::{PendingCreate, Loading, Closing, OrphanCleanupPending}`, `RunPhase::AwaitingWal`, and `ToolCallItemState::AwaitingWalFor{Approval, RunTool, Fork}`.
- `PersistenceMode` — including the second argument of `AttachThreadSpec::new` and the `persistence_mode` field of the `spawn_agent` arguments, `ThreadView`, `ThreadSummary`, `ThreadAttached`, and `ThreadSpawned`.
- `DirtyCut`, `CommitBatch`, `CheckpointId`, `ColdThreadSpec`, `Runtime::register_cold_thread`, `Runtime::uncommitted_dirty_cuts`, `Runtime::has_pending_persist`, and `Runtime::has_uncommitted_durable_state`.
- `StorageFailureKind`, `OperationErrorKind::Storage`, `CoreError::OwnerFenced`, `RuntimeCommand::ConvergeClosingThreads`, `RuntimeEventPayload::{ThreadAttached, ThreadLoaded}`, and the events `CommitPersisted`, `PersistRetryScheduled`, `OwnerFenced`.
- `RuntimeConfig` fields `max_persist_retries`, `persist_retry_initial_backoff_ms`, `persist_retry_max_backoff_ms`, and `closing_persist_timeout_ms`, plus their `.with_*()` builders.
- `ThreadView::{persistence_mode, persisted_watermark, loaded}`, `ThreadSummary::{persistence_mode, persisted_watermark}`, `GraphView::owner_fenced`, `IdCounters::next_checkpoint_id`, and the `owner_fenced` / `pending_orphan_deletions` fields of the runtime checkpoint.
- `TranscriptEntryKind::{ToolStarted, ApprovalRequested, ApprovalResolved}` legacy write-ahead audit variants (`TranscriptEntryKind` now has `SystemPrompt`, `Message`, and `Compaction`).

### Changed

- `Runtime` is a 5-phase pure loop that owns no storage and depends only on `serde`, `serde_json`, and `thiserror`. `StepOutput` gains `state_changed`, `command_outcomes`, `new_threads`, and `new_entries` on top of the `0.1` fields (`operations`, `events`, `next_wakeup`) and becomes the complete delta of the tick.
- `Operation` has six variants: `RunModel`, `AuthorizeTool`, `RequestApproval`, `RunTool`, `CompactContext`, `Cancel`. `ThreadStatus` has eight, `RunPhase` five.
- Every command accepted by `ingest_command` reports exactly one `CommandOutcome` (`Admitted` or `Rejected`) in the step that evaluates it, so a command preempted later in the same step is reported instead of dropped. (An eager `ingest_command` rejection still returns `Err`, as in `0.1`.)
- `Runtime::snapshot()` is `Runtime::checkpoint() -> CoreCheckpoint` with `SCHEMA_VERSION = 2`. It never inlines transcript bodies; each `ThreadCheckpoint` records `active_from_entry_id`, `leaf_id`, `forked_from`, `depth`, and `created_at`, and `ActiveRunCheckpoint::run_timeout` is a `RunTimeoutCheckpoint` (`None`, `Active { deadline }`, or `Paused { remaining_ms }`) instead of a remaining-milliseconds number. Checkpoints from `0.1` are rejected with `UnsupportedSchemaVersion`.
- `Runtime::restore` and `Runtime::restore_with_orphans` are replaced by `Runtime::recover(config, checkpoint, active_entries, logical_time, policy) -> Result<(Runtime, StepOutput), CoreError>`. The active transcript windows are passed in and validated; the returned `StepOutput` always has `state_changed == true`.
- All checkpoint types are renamed from `*Snapshot` to `*Checkpoint`, `RestorePolicy` is renamed to `RecoveryPolicy`, and `CoreError::CorruptedSnapshot` is `CoreError::CorruptedCheckpoint` (code `corrupted_checkpoint`).
- `AttachThreadSpec::new(thread_id)` takes one argument; `parent_thread_id`, `system_prompt`, `initial_entries`, and `suppress_parent_notify` are optional struct fields.
- `spawn_agent` creates the child synchronously inside the step: its `ThreadHeader` is in `StepOutput::new_threads`, and the seed entries of a Fork — the parent's active window cut to a safe prefix (the in-progress assistant message and any incomplete assistant-tool group excluded), with their original ids — are in `StepOutput::new_entries` under the child's id. `forked_from` is set on the child. The tool result payload is `{thread_id, parent_thread_id, mode, status, run_id}`.
- `CloseThread` cancels in-flight operations and closes the target and all descendants parent-before-child inside the same step.
- A successful `Compaction` trims the superseded prefix from memory and advances `active_from_entry_id`; the trimmed history stays with the embedding `Host`.
- `RuntimeCommand::thread_id()` returns `&ThreadId` (every command now has a thread).
- `ThreadView` gains `forked_from`, `depth`, `created_at`, and `active_from_entry_id`; `ThreadSummary` gains `forked_from` and `depth`; `ThreadSpawned` no longer carries a persistence mode.
- Vocabulary is aligned with `daemon-coding-agent/GLOSSARY.md`: the daemon-owned `CommitFrame` replaces `CommitBatch`, and `DirtyCut` and `OrphanCleanupPending` are retired. ADR-0001 is superseded by ADR-0004.

### Added

- `CommandOutcome`, `ThreadHeader`, `ThreadEntryDelta`, `RunTimeoutCheckpoint`, and the per-thread window bounds on `CoreCheckpoint`.
- Golden fixtures for the `0.2` wire format (`tests/fixtures/{checkpoint,step_output,views}.json`) and the `UPDATE_GOLDEN=1` mode that rewrites them.
- The `readme_quickstart` example, contract tests for `StepOutput`, the thread graph, and checkpoint/recovery, and a workspace audit that keeps the README quickstart identical to the compiled example.

### Fixed

- A command buffered behind a same-step `Abort` or `CloseThread` (for example a `Steer`) is reported as `CommandOutcome::Rejected` instead of being dropped silently.
- `state_changed` is `false` only on pure no-op ticks; it is `true` whenever any durable field moved, including a slot grant that produces no other output, and no step that reports `false` carries a non-`Diagnostic` event.

## [0.1.1] - 2026-12-07

### Added

- Automated GitHub Actions release workflow (`.github/workflows/release.yml`) triggered by `v*` tags using crates.io Trusted Publishing (OIDC) and GitHub Release generation.

### Changed

- Updated declared MSRV (`rust-version`) from `1.85` to `1.88` to match Edition 2024 `let_chains` usage verified in CI.
- Adopted Rust 1.88 `slice::as_chunks` in internal SHA-256 hashing and collapsed nested `if` blocks to `let_chains` to satisfy MSRV-aware Clippy lints.

## [0.1.0] - 2026-12-06

### Added

- **Workspace & umbrella facade (`agentkit-runtime`)**: Re-exports `core`, `store`, and `host` behind composable Cargo features (`default = ["host", "sqlite"]`, `store`, `sqlite`, `host`).
- **`agentkit-runtime-core` (`#![forbid(unsafe_code)]`, pure Sans-I/O, callback-free)**:
  - Single-writer, 6-phase deterministic `Runtime::step(logical_time)` engine with monotonic `LogicalTime` validation and `now == deadline` semantics.
  - Minimal orthogonal fencing via `RuntimeIncarnation`, persisted monotonic `IdCounters`, and non-reusable `ThreadId`.
  - Independent RFC 8785 (JCS) canonical JSON serializer and FIPS 180-4 SHA-256 hashing (invariant under workspace `serde_json/preserve_order` feature unification).
  - Pre-execution `Operation::AuthorizeTool`, sequential/shared tool batch scheduling with strict assistant call-order commit, `ContentBlock::BlobRef` and lossless `ContentBlock::Unknown`, and `ToolSpec::interrupts_run` (`WaitingInput`).
  - First-class `ThreadStatus::WaitingApproval`, paused `run_timeout`, concurrency slot release with FIFO `RunPhase::AwaitingSlot`, and sole `RuntimeCommand::ResolveApproval` command seam.
  - `Prompt` / `Steer` / `FollowUp` mid-run control matrix and same-tick `ToolResult` > `Abort` priority.
  - Built-in sequential multi-agent collaboration tools (`spawn_agent`, `wait_agents`, `close_agent`), parent-before-child `CloseThread`, and cross-tick `OrphanCleanupPending` cleanup.
  - Single-path `Operation::CompactContext` barriers with pinned versioned `SystemPrompt`, atomic trailing tool-group preservation, and failure/abort terminal closure for queued prompts.
  - Write-Ahead persistence barriers, snapshot-only `CommitBatch` emission for transcript-clean transitions, bounded `Persist` retry with `Abort`/`CloseThread` penetration, `OwnerFenced` halt, and `Runtime::restore` / `Runtime::restore_with_orphans`.
  - Stratified machine-readable `CoreError` and `OperationError` (with closed-set `ModelFailureKind` and `emitted_partial_output` non-retry rule).
  - `#[non_exhaustive]` public enums/configs, `snapshot` submodule organization, and fluent `.with_*()` config builders.
- **`agentkit-runtime-store`**:
  - Atomic `CommitBatch` `Store` trait with `OwnerEpoch` fencing and optional `CommitExtension` slot.
  - `MemoryStore` (zero C dependencies with `default-features = false`) and optional `SqliteStore` (default `sqlite` feature, WAL mode, versioned migrations, child-only orphan scanning, and serialized open/drop guard avoiding SQLite 3.51.1 Unix VFS open/close lock-order inversion).
- **`agentkit-runtime-host`**:
  - Single-writer Tokio `Host` driver with bounded worker concurrency, dedicated non-starvable storage lane, panic isolation, and `next_wakeup` timers.
  - Always-on lightweight stream egress gate dropping post-cancel, post-final, and stale-attempt deltas, plus optional `CrossLaneSequencer`.
  - Host-only `CancelAck` and `InDoubtWorker` tracking, graceful quiescence and forced shutdown with structured `ShutdownReport`, and `Host::restore` startup recovery.
  - DX helpers: `AllowAllAuthorizer` (dev/demo only), fluent `HostConfig` builders, and `HostHandle::prompt_and_wait`.
- **Examples & CI**: Three runnable examples (`basic_turn`, `human_approval`, `sqlite_crash_recovery`) and GitHub Actions CI covering tests, feature matrix, docs, MSRV 1.85, and crate packaging.
