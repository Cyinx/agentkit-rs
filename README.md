# `agentkit-runtime-core`

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV: 1.88](https://img.shields.io/badge/MSRV-1.88-orange.svg)](Cargo.toml)

A **deterministic, Sans-I/O, single-writer Rust agent loop**: a pure-data state machine with first-class human approval (`WaitingApproval`), an in-memory multi-agent `Thread` graph, mid-run steering, context compaction, and honest crash recovery. It owns **no storage, no threads, and no I/O**.

## What It Is — and Is Not

Think of `agentkit-runtime-core` like **`quinn-proto`** or **`raft-rs`**, but for long-running AI agents:

- **It IS** a transport-, provider-, and tool-agnostic **runtime kernel** that turns untrusted async I/O into a deterministic state machine with strict tool pairing, frozen approval hashes (RFC 8785 JCS), an explicit per-step delta, and bounded concurrency.
- **It is NOT** an LLM client, a tool suite, a database, an OS/filesystem sandbox, or a daemon. The embedding `Host` dispatches `Operation`s, commits each step's delta to a store of its own choosing, and feeds `OperationResult` receipts back.

The `Store` trait, the SQLite adapter, and the Tokio `Host` that shipped in `0.1` left this repository in `0.2`; see [ADR-0004](docs/adr/0004-pure-loop-core-persistence-belongs-to-the-host.md).

## Why a Pure Loop

- **Zero hidden dependencies (`#![forbid(unsafe_code)]`)**: no Tokio, SQLite, filesystem, network, randomness, system clocks, locks, or user callbacks. Feed commands, receipts, and a monotonic `LogicalTime` to replay any scenario byte-for-byte; the `tests/workspace-audit` crate enforces this on every `cargo test --workspace`.
- **One step, one delta**: `Runtime::step` returns a `StepOutput` with `command_outcomes`, `new_threads`, `new_entries`, `operations`, `events`, `call_facts`, `run_fact_updates`, `next_wakeup`, and `state_changed`. Persist execution facts alongside each step before dispatching work.
- **Exactly one outcome per command**: a command accepted by `ingest_command` always produces `CommandOutcome::Admitted` or `CommandOutcome::Rejected`, even when a same-step `Abort` or `CloseThread` preempts it.
- **Bounded execution summaries**: `Runtime::checkpoint_v3` preserves run summaries and active execution identities without copying transcript bodies. Restore with `Runtime::recover_v3` and the surviving transcript windows. The runtime never replays a model call or tool on recovery.
- **Single-entry human approvals**: `Operation::AuthorizeTool` handles policy and argument rewriting before freezing the RFC 8785 (JCS) `args_hash`; human decisions return only through `RuntimeCommand::ResolveApproval`.
- **Mid-run steering & collaboration**: the `Prompt` / `Steer` / `FollowUp` matrix, run-interrupting tools, and built-in sequential `spawn_agent` / `wait_agents` / `close_agent` on a pure in-memory thread graph.

## Architecture

```mermaid
flowchart LR
    Caller["Caller / Daemon / UI"] -->|RuntimeCommand| Host
    Host -->|ingest_command / ingest_result| Runtime["Runtime (Sans-I/O loop)"]
    Runtime -->|"step(LogicalTime) -> StepOutput"| Host
    Host -->|"commit when state_changed"| Store["Store of the Host's choice"]
    Host -->|Operation| Workers["Off-Loop Workers\n(Model / Authorize / Tool / Compactor)"]
    Workers -->|OperationResult| Host
    Host -->|"RuntimeEvent (DurabilityClass)"| Caller
```

This repository is the `Runtime` box only. `Host`, `Store`, and the workers belong to the embedder.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [GLOSSARY.md](GLOSSARY.md), and the Architecture Decision Records in [docs/adr/](docs/adr/).

## Usage

```toml
[dependencies]
agentkit-runtime-core = "0.10"
```

## Quickstart

```rust
//! Minimal loop: attach a Thread, run one Prompt to completion, take a checkpoint.
//!
//! The "model" here is a stub that answers inline; a real caller dispatches
//! `Operation::RunModel` to an LLM SDK off-loop and feeds the receipt back.

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationResult, PromptCommand, Runtime, RuntimeCommand, RuntimeConfig, SessionId,
    ThreadId,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = RuntimeConfig::new(SessionId::new("demo-session"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0))?;

    // A Thread attached by the caller never shows up in `StepOutput::new_threads`:
    // the caller persists `spec.initial_entries` itself.
    let thread = ThreadId::new("main");
    rt.attach_thread(AttachThreadSpec::new(thread.clone()))?;

    // `ingest_*` only validates and buffers; `step` is the only per-tick
    // state-advancing call. (`attach_thread` above already mutated state: a
    // real caller persists the checkpoint and `spec.initial_entries`.)
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-1"),
        thread.clone(),
        "Say hello",
    )))?;

    let mut now = LogicalTime::from_millis(10);
    loop {
        // One step returns the whole delta of that tick. A durable caller commits it
        // (when `state_changed`) before dispatching `operations` or releasing `events`.
        let out = rt.step(now)?;
        for operation in &out.operations {
            match operation {
                Operation::RunModel(op) => {
                    rt.ingest_result(OperationResult::model_ok(
                        op.runtime_incarnation,
                        op.operation_id,
                        op.thread_id.clone(),
                        op.run_id,
                        op.step_id,
                        op.attempt,
                        false,
                        ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "Hello from agentkit-runtime-core!",
                        )),
                    ))?;
                }
                other => return Err(format!("unexpected operation: {other:?}").into()),
            }
        }
        // Nothing in flight and no timer armed: the Run has settled.
        if out.operations.is_empty() && out.next_wakeup.is_none() {
            break;
        }
        now = now.saturating_add_millis(10);
    }

    let view = rt.inspect_thread(&thread).expect("thread is attached");
    println!("status: {:?}", view.status);
    println!("transcript entries: {}", view.transcript.len());
    println!(
        "checkpoint bytes: {}",
        serde_json::to_string(&rt.checkpoint())?.len()
    );
    Ok(())
}
```

Run it with:

```bash
cargo run -p agentkit-runtime-core --example readme_quickstart
```

## The Step Contract

| Call | Role |
| --- | --- |
| `attach_thread(spec)` | Registers a root (or explicitly parented) `Thread` with optional pinned history and returns its `ThreadView`. It mutates durable state (the thread registry and possibly `next_entry_id`); the caller persists the checkpoint and `spec.initial_entries`. |
| `ingest_command(cmd)` | Validates eagerly, then buffers. An `Err` means the command was never buffered. |
| `ingest_result(result)` | Checks protocol integrity, then buffers. A receipt that merely lost an async race (stale, late, duplicate) is accepted and reported as a `Diagnostic` event in the next step. |
| `step(logical_time)` | Advance the state machine and return that tick's complete `StepOutput`. |
| `step_with_mode` / `step_with_proofs` | Finalize without dispatching more work, or supply host proofs that specific tool operations have never started. |
| `inspect_thread` / `inspect_graph` / `pending_approvals` | Read-only views. Capture the `ThreadSummary::control_target` the user chose for `Abort`, `Steer` and `FollowUp`. |
| `control_target(thread_id)` | Check the supplied target against live work without cloning the graph. Never retarget a delayed command. |
| `checkpoint_v3()` / `recover_v3(...)` | Preserve execution identities and bounded run summaries. Use `checkpoint::decode_checkpoint_envelope` to read v2 or v3. |
| `checkpoint()` / `recover(...)` | Legacy v2 checkpoint path. Its coverage of past execution effects is incomplete. |

A durable `Host` commits the `StepOutput` of every step that reports `state_changed == true` before it dispatches `operations` or releases `events`.

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md) — the 5-phase `step()`, admission, approvals, steering, the thread graph, compaction, checkpoints, and recovery.
- [Domain Glossary](GLOSSARY.md) — canonical vocabulary, aligned with `daemon-coding-agent/GLOSSARY.md`.
- [Architecture Decision Records](docs/adr/):
  - [ADR-0001](docs/adr/0001-sqlite-atomic-commit-batch.md) — SQLite (WAL) with atomic `CommitBatch` *(superseded)*
  - [ADR-0002](docs/adr/0002-callback-free-pure-data-core.md) — Callback-free pure-data core with `Operation::AuthorizeTool`
  - [ADR-0003](docs/adr/0003-first-class-approval-and-command-seam.md) — First-class `WaitingApproval` and `RuntimeCommand::ResolveApproval`
  - [ADR-0004](docs/adr/0004-pure-loop-core-persistence-belongs-to-the-host.md) — Pure loop; persistence belongs to the embedding `Host`
- [Security Policy](SECURITY.md) — Trust boundaries (approval is not containment).
- [Contributing Guide](CONTRIBUTING.md) — Test matrix, purity audits, and development rules.
- [Changelog](CHANGELOG.md) — Release history and the `0.1` → `0.2` migration list.

## Releasing & Publishing (Maintainers)

Releases are published to crates.io via [`.github/workflows/release.yml`](.github/workflows/release.yml) using [crates.io Trusted Publishing (OIDC)](https://crates.io/docs/trusted-publishing) whenever a `v*` tag is pushed:

1. Set `[workspace.package].version` in the root `Cargo.toml` and update `CHANGELOG.md`.
2. Refresh both lockfiles: `cargo check --workspace` and `cargo check --manifest-path tests/preserve-order-regression/Cargo.toml --target-dir target/preserve-order-regression`.
3. Commit to `main`, create an annotated tag matching `v<version>`, and push both:

```bash
git tag -a v0.2.0 -m "v0.2.0"
git push origin main v0.2.0
```

If publishing manually with a local Cargo token instead:

```bash
cargo publish -p agentkit-runtime-core --locked
```

## MSRV & License

- **MSRV**: Rust **1.88** (Edition 2024)
- **License**: [Apache-2.0](LICENSE)
