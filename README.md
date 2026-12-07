# `agentkit-runtime`

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV: 1.88](https://img.shields.io/badge/MSRV-1.88-orange.svg)](Cargo.toml)

A **deterministic, Sans-I/O, single-writer Rust agent runtime** with first-class human approval (`WaitingApproval`), Write-Ahead atomic SQLite (WAL) persistence, multi-agent collaboration, mid-run steering, context compaction, and honest crash recovery.

## What `agentkit-runtime` Is — and Is Not

Think of `agentkit-runtime` like **`quinn-proto`** or **`raft-rs`**, but for long-running AI agents:

- **It IS** a transport-, provider-, and tool-agnostic **runtime kernel** that turns untrusted async I/O into a 100% deterministic, replayable state machine with strict tool pairing, frozen approval hashes (RFC 8785 JCS), atomic crash-safe checkpoints, and bounded concurrency.
- **It is NOT** an LLM HTTP client SDK, a prompt-chaining framework, a built-in coding tool suite, a web daemon, or an OS/filesystem sandbox. Plug *any* LLM SDK (`async-openai`, `rig`, `genai`, custom gateways) and *any* tool stack (MCP, local tools, domain APIs) into five compact adapter traits plus `Store`.

## Why Sans-I/O + Atomic `CommitBatch`?

- **Pure, callback-free core (`#![forbid(unsafe_code)]`)**: Zero Tokio, SQLite, filesystem, network, randomness, system clocks, locks, or user hook traits inside `agentkit-runtime-core`. Feed commands + `OperationResult` receipts + monotonic `LogicalTime` to replay any scenario byte-for-byte.
- **Honest crash recovery**: Mandatory Write-Ahead persistence barriers before non-`read_only` `RunTool` and `RequestApproval` guarantee that interrupted tools surface with `SideEffectStatus::Unknown` (never silently replayed), while zero-side-effect `WaitingApproval` prompts survive restarts seamlessly while before `approval_deadline`.
- **Single-entry human approvals**: `Operation::AuthorizeTool` handles policy, pre-tool hooks, and argument rewriting *before* freezing the RFC 8785 (JCS) `args_hash`; human decisions return exclusively through `RuntimeCommand::ResolveApproval` (pausing `run_timeout` and releasing concurrency slots while awaiting human action).
- **Mid-run steering & collaboration**: `Prompt` / `Steer` / `FollowUp` matrix (skipping unstarted/unapproved tools with paired `skipped_by_steer` results), `RunInterruptingTool` → `WaitingInput`, built-in sequential `spawn_agent` / `wait_agents` / `close_agent`, cross-tick `OrphanCleanupPending` cleanup, and single-path `CompactContext`.
- **Stream egress gating**: `Host` separates transient model stream deltas from authoritative `RuntimeEvent`s and transcript commits, deterministically dropping post-cancel, post-final, and stale-attempt deltas without requiring an external sequencer.

## Architecture

```mermaid
flowchart LR
    Caller["Caller / Daemon / UI"] -->|RuntimeCommand| Host
    Host -->|ingest_command / ingest_result| Runtime["Runtime (Sans-I/O Core)"]
    Runtime -->|"step(LogicalTime) -> StepOutput"| Host
    Host -->|Operation| Workers["Off-Loop Workers\n(Model / Authorize / Tool / Compactor)"]
    Workers -->|OperationResult| Host
    Workers -.->|"Transient Stream Delta"| Gate["Stream Egress Gate"]
    Gate -.-> Caller
    Host -->|"Atomic CommitBatch + OwnerEpoch"| Store["Store\n(SqliteStore WAL / MemoryStore / Custom)"]
    Host -->|"RuntimeEvent (DurabilityClass)"| Caller
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [GLOSSARY.md](GLOSSARY.md), and the Architecture Decision Records in [docs/adr/](docs/adr/).

## Crates & Feature Flags

Most applications only need the single umbrella crate **`agentkit-runtime`**:

```toml
# Batteries included: core + MemoryStore + SqliteStore (WAL) + Tokio Host
[dependencies]
agentkit-runtime = "0.1"
```

Pick only the layers you need via Cargo features (or depend on individual crates directly):

| Configuration | Included | C / SQLite dep? | Tokio dep? |
| --- | --- | --- | --- |
| `agentkit-runtime` *(default: `host`, `sqlite`)* | `core` + `store` (`MemoryStore` + `SqliteStore`) + `host` | Yes (bundled) | Yes |
| `default-features = false, features = ["host"]` | `core` + `store` (`MemoryStore` + `Store` trait) + `host` | **No** | Yes |
| `default-features = false, features = ["store"]` | `core` + `store` (`MemoryStore` + `Store` trait) | **No** | **No** |
| `default-features = false` | `core` only (pure Sans-I/O state machine) | **No** | **No** |

Direct workspace crates:

- **`agentkit-runtime-core`** — Pure Sans-I/O `Runtime`, protocol types, RFC 8785 (JCS) canonical hashing, and deterministic recovery.
- **`agentkit-runtime-store`** — `Store` trait, `OwnerEpoch` lease fencing, `MemoryStore`, and optional `SqliteStore` (default feature `sqlite`).
- **`agentkit-runtime-host`** — Single-writer Tokio `Host` driver, adapter traits (`ModelProvider`, `ToolAuthorizer`, `ToolRunner`, `ApprovalHandler`, `Compactor`), stream egress gate, and graceful/forced shutdown.

## Quickstart

```rust
use std::collections::BTreeMap;
use std::sync::Arc;
use agentkit_runtime::*;
use serde_json::{Value, json};

struct EchoModel;
impl ModelProvider for EchoModel {
    fn run_model(
        &self,
        _op: agentkit_runtime::core::RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "Hello from agentkit-runtime!",
                ))),
            }
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("demo-session")),
        LogicalTime::from_millis(0),
    )?;
    let store: Arc<dyn Store> = Arc::new(MemoryStore::new());
    let host_config = HostConfig::new(OwnerEpoch::INITIAL)
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer)); // dev/demo only!

    let handle = Host::spawn(runtime, store, Arc::new(EchoModel), host_config);
    let thread_id = ThreadId::new("main");
    handle
        .attach_thread(AttachThreadSpec::new(thread_id.clone(), PersistenceMode::Durable))
        .await?;

    let outcome = handle
        .prompt_and_wait(PromptCommand::text(
            CommandId::new("cmd-1"),
            thread_id,
            "Say hello",
        ))
        .await?;
    println!("Run outcome: {outcome:?}");

    let report = handle.shutdown().await?;
    assert!(report.all_durable_committed);
    Ok(())
}
```

## Runnable Examples

| Example | Demonstrates | Command |
| --- | --- | --- |
| `basic_turn` | `Prompt` → `RunModel` → `AllowAllAuthorizer` → `RunTool` → final answer via `prompt_and_wait` | `cargo run -p agentkit-runtime --example basic_turn` |
| `human_approval` | `AuthorizeTool::RequireApproval` → `WaitingApproval` → frozen JCS `args_hash` → `ResolveApproval` → `RunTool` | `cargo run -p agentkit-runtime --example human_approval` |
| `sqlite_crash_recovery` | SQLite WAL persistence barrier → forced restart mid-`WaitingApproval` → `Host::restore` seamless resumption & follow-up turn | `cargo run -p agentkit-runtime --example sqlite_crash_recovery` |

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md) — 6-phase `step()`, fencing, approvals, steering, multi-agent collaboration, compaction, WAL barriers, and crash recovery.
- [Domain Glossary](GLOSSARY.md) — Canonical vocabulary across all crates.
- [Architecture Decision Records](docs/adr/):
  - [ADR-0001](docs/adr/0001-sqlite-atomic-commit-batch.md) — SQLite (WAL) with atomic `CommitBatch`
  - [ADR-0002](docs/adr/0002-callback-free-pure-data-core.md) — Callback-free pure-data core with `Operation::AuthorizeTool`
  - [ADR-0003](docs/adr/0003-first-class-approval-and-command-seam.md) — First-class `WaitingApproval` and `RuntimeCommand::ResolveApproval`
- [Security Policy](SECURITY.md) — Trust boundaries (approval is not containment).
- [Contributing Guide](CONTRIBUTING.md) — Test matrix, purity audits, and development rules.
- [Changelog](CHANGELOG.md) — Release history.

## Releasing & Publishing (Maintainers)

Releases are published automatically to crates.io via [`.github/workflows/release.yml`](.github/workflows/release.yml) using [crates.io Trusted Publishing (OIDC)](https://crates.io/docs/trusted-publishing) whenever a `v*` tag is pushed:

1. Bump `[workspace.package].version` and the internal `[workspace.dependencies]` versions (`agentkit-runtime-core`, `agentkit-runtime-store`, `agentkit-runtime-host`) in root `Cargo.toml`.
2. Update `CHANGELOG.md` and refresh both lockfiles: `cargo check --workspace --offline` and `cargo check --manifest-path tests/preserve-order-regression/Cargo.toml --target-dir target/preserve-order-regression --offline`.
3. Commit to `main`, create an annotated tag matching `v<version>`, and push both:

```bash
git tag -a v0.1.1 -m "v0.1.1"
git push origin main v0.1.1
```

If publishing manually with a local Cargo token instead:

```bash
cargo publish --workspace --exclude agentkit-runtime-workspace-audit --locked
```

## MSRV & License

- **MSRV**: Rust **1.88** (Edition 2024)
- **License**: [Apache-2.0](LICENSE)
