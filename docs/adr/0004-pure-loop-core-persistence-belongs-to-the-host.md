---
status: accepted
---

# Pure Loop: Persistence Belongs to the Embedding `Host`

Bundling async persistence operations (`PersistCommitBatch`, `LoadThread`, `CreateThread`, `ForkThread`, `DeleteThread`), in-core write-ahead barriers (`AwaitingWal`), a `Store` trait with a SQLite adapter, and a Tokio `Host` driver inside this repository tied the agent loop to one storage model and one process shape. The loop could not run without a store, a durable thread needed extra phases before a tool could start, and an embedder that needed different transaction boundaries — a journal and command-idempotency records in the same commit — had to work around the core. We supersede [ADR-0001](./0001-sqlite-atomic-commit-batch.md) and reduce the repository to a single crate, `agentkit-runtime-core`, that owns the loop and nothing else. The daemon-side counterpart of this decision is ADR-0010 in `daemon-coding-agent`.

## Decision

- **One crate, zero persistence.** The repository contains only `agentkit-runtime-core` (`#![forbid(unsafe_code)]`; depends on `serde`, `serde_json`, `thiserror`). `agentkit-runtime-store`, `agentkit-runtime-host`, and the `agentkit-runtime` facade are removed.
- **Six `Operation` variants.** `RunModel`, `AuthorizeTool`, `RequestApproval`, `RunTool`, `CompactContext`, `Cancel`. All threads share one lifecycle: `PendingCreate`, `Loading`, `Closing`, `OrphanCleanupPending`, `PersistenceMode`, `DirtyCut`, and `CommitBatch` no longer exist.
- **The step returns its own delta.** `Runtime::step` returns a `StepOutput` (`command_outcomes`, `new_threads`, `new_entries`, `operations`, `events`, `next_wakeup`, `state_changed`). Every command buffered by `ingest_command` gets exactly one `CommandOutcome`, so a command preempted inside a step is reported as `Rejected` instead of vanishing.
- **The thread graph stays in memory.** `spawn_agent` creates a child synchronously inside the step, and a Fork copies the safe prefix of the parent's active window into `new_entries`. Child creation is atomic with the parent's step, so a half-created orphan cannot exist.
- **Checkpoints are O(1); the `Host` supplies the transcript.** `Runtime::checkpoint` carries per-thread window bounds (`active_from_entry_id`, `leaf_id`) instead of entry bodies, a successful `Compaction` trims the superseded prefix from memory, and `Runtime::recover` takes the checkpoint plus those windows.

## Considered Options

- **Keep the `Store` seam and add commit hooks (rejected)**: keeps write-ahead barriers, `DirtyCut` tracking, retry-on-persist, and orphan cleanup inside the loop, and still decides transaction boundaries on the embedder's behalf.
- **Fine-grained persistence callbacks (`save_entry`, `save_checkpoint`) in the core (rejected)**: reintroduces user callbacks that [ADR-0002](./0002-callback-free-pure-data-core.md) removes, and the core cannot know when the embedder's transaction is complete.
- **Drop the multi-agent thread graph from the core as well (rejected)**: with synchronous child creation the graph is small, and keeping it makes a `spawn_agent`, its Fork seed, and the parent's step one atomic `StepOutput`.

## Consequences

- `Runtime` holds no storage state and emits no storage operations; `step()` is a pure function of `(state, buffered inputs, logical_time)`.
- Durability becomes the `Host`'s responsibility: it commits the `StepOutput` of every step with `state_changed == true` before dispatching `Operation`s or releasing events. The write-ahead guarantee of ADR-0001 now follows from that commit order instead of from a core phase.
- A crash is recovered from the last committed `CoreCheckpoint` plus the active transcript windows that the `Host` hands back to `Runtime::recover`; the core never replays external work.
- `Runtime::snapshot` becomes `Runtime::checkpoint` and `Runtime::restore` becomes `Runtime::recover`. `SCHEMA_VERSION` remains `2` for the host write path; unknown versions are rejected as `UnsupportedSchemaVersion`, and the explicit v3 compatibility reader below accepts v2 and v3.
- Vocabulary follows the daemon glossary: `CommitBatch` is replaced by the daemon-owned `CommitFrame`, and `DirtyCut` and `OrphanCleanupPending` are retired.

## Amendment: explicit v2 compatibility and v3 read path

`Runtime::checkpoint` continues to write schema version 2 so existing hosts keep their ordinary write path. The kernel also owns an explicit compatibility reader (`checkpoint::decode_checkpoint_*` and `CoreCheckpointV3`):

- It checks `schema_version` before decoding, rejects unsupported versions as `UnsupportedSchemaVersion`, and for stored envelopes requires the outer envelope version and inner payload version to agree before conversion.
- It validates a v2 checkpoint structurally and converts it explicitly to v3 marked `legacy_partial`; no execution ids or run summaries are fabricated, and public readouts expose missing information and pre-history completed tool items (including explicit unknown write effects).
- v3 checkpoints reuse the v2 checkpoint body and add only a `coverage` marker plus bounded optional execution facts for active/suspended tool batches (never copied into history); they share the structural validation and are accepted through the same reader without fabricating or discarding facts.
- Active-window recovery validates Session ownership, Thread references, counters, window endpoints, adjacent `parent_entry_id` predecessor links and tool-result pairing. Entry ids may skip numbers belonging to other threads; only a retained first entry at a known compaction/Fork boundary may point outside its window. Missing internal entries, the latest compaction barrier, or required first/last entries fail as `CorruptedCheckpoint` instead of falling back to older semantics.
- A new Fork child records the first copied seed entry in `active_from_entry_id`, even when the parent's active window was already compacted and even if the parent compacts again later; recovery then rejects a dropped leading Prompt or ordinary text entry. A legacy v2 Fork checkpoint has no recorded seed start: when its first entry points at a trimmed predecessor we accept it so legal replays are not falsely rejected, and the inability to prove a dropped leading text entry remains an explicit v2 limitation.
- Hosts that need execution evidence use `Runtime::checkpoint_v3` and store it with the `call_facts` and `run_fact_updates` of the same step. The checkpoint retains the execution identifiers of completed calls in open batches and a fixed-width summary for each active, compaction-suspended and most recently settled Run. Historical details belong to the host. The same summary appears on `RunSettled` and the thread views.
- `Runtime::recover_v3` accepts the validated v3 form, including converted v2 data. Missing summaries remain `legacy_partial` across later checkpoints. New Runs begin with complete coverage. Reading does not issue operations or rewrite stored history.
