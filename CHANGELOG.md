# Changelog

All notable changes to `agentkit-runtime` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
