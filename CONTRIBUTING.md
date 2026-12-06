# Contributing to `agentkit-runtime`

Thank you for your interest in contributing to `agentkit-runtime`!

## Guiding Principles

1. **Keep `agentkit-runtime-core` pure Sans-I/O & callback-free**:
   - `#![forbid(unsafe_code)]` is mandatory.
   - No `tokio`, `rusqlite`, `std::fs`, `std::net`, `std::process`, `std::thread`, `SystemTime`/`Instant`, interior locks, randomness, or synchronous user hook traits (see [ADR-0002](docs/adr/0002-callback-free-pure-data-core.md)).
   - The `tests/workspace-audit` crate automatically audits `Cargo.toml`, transitive `Cargo.lock` dependencies, and source files during `cargo test --workspace`.
2. **Respect canonical vocabulary & ADRs**:
   - Read [GLOSSARY.md](GLOSSARY.md) before naming new public types, events, errors, or tests. Avoid listed `_Avoid_` synonyms.
   - Read [docs/adr/](docs/adr/) before changing persistence, authorization, or approval contracts. If a proposal contradicts an existing ADR, call it out explicitly.
3. **Test through high-level seams**:
   - Test `agentkit-runtime-core` through `Runtime`'s external interface (`ingest_command`, `ingest_result`, `step`, `inspect_*`, `snapshot`, `restore`).
   - Test `agentkit-runtime-store` through the shared `Store` contract suite running identically against both `MemoryStore` and `SqliteStore`.
   - Test `agentkit-runtime-host` through `Host` / `HostHandle` with fakes only at the external adapter traits.

## Local Verification Checklist

Before opening a pull request, run:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Feature matrix checks (ensure zero unintended SQLite/Tokio coupling)
cargo test -p agentkit-runtime-store --no-default-features
cargo check -p agentkit-runtime --no-default-features
cargo check -p agentkit-runtime --no-default-features --features store
cargo check -p agentkit-runtime --no-default-features --features host
cargo check -p agentkit-runtime-host

# Rustdoc & examples
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features
cargo run -p agentkit-runtime --example basic_turn
cargo run -p agentkit-runtime --example human_approval
cargo run -p agentkit-runtime --example sqlite_crash_recovery

# Full workspace packaging & standalone registry verification (all 4 crates)
cargo package --workspace --exclude agentkit-runtime-workspace-audit --allow-dirty
```

## MSRV & Licensing

- **MSRV**: Rust 1.85 (Edition 2024). Do not introduce language features or dependency minimums exceeding 1.85 without bumping `rust-version` intentionally.
- **License**: All contributions are licensed under [Apache-2.0](LICENSE).
