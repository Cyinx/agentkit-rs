# Contributing to `agentkit-runtime-core`

Thank you for your interest in contributing to `agentkit-runtime-core`!

## Guiding Principles

1. **Keep `agentkit-runtime-core` a pure loop**:
   - `#![forbid(unsafe_code)]` is mandatory.
   - No `tokio`, `rusqlite`, `std::fs`, `std::net`, `std::process`, `std::thread`, `SystemTime`/`Instant`, interior locks, randomness, or synchronous user hook traits (see [ADR-0002](docs/adr/0002-callback-free-pure-data-core.md)).
   - No storage state, storage operations, or write-ahead phases either: durability is the embedding `Host`'s job (see [ADR-0004](docs/adr/0004-pure-loop-core-persistence-belongs-to-the-host.md)).
   - The `tests/workspace-audit` crate audits `Cargo.toml`, transitive `Cargo.lock` dependencies, and source files during `cargo test --workspace`.
2. **Respect canonical vocabulary & ADRs**:
   - Read [GLOSSARY.md](GLOSSARY.md) before naming new public types, events, errors, or tests. Avoid listed `_Avoid_` synonyms, and keep shared terms worded exactly as in `daemon-coding-agent/GLOSSARY.md`.
   - Read [docs/adr/](docs/adr/) before changing authorization, approval, step-output, or recovery contracts. If a proposal contradicts an existing ADR, call it out explicitly.
3. **Test through the loop's external interface only**:
   - Drive `Runtime` through `attach_thread`, `ingest_command`, `ingest_result`, `step`, `inspect_*`, `checkpoint`, and `recover`. Assert on `StepOutput` and the read views, never on private state.
   - Every new durable field must be visible in a `StepOutput` (`command_outcomes`, `new_threads`, `new_entries`, `events`, or `state_changed`); otherwise the caller cannot commit it.
   - Wire-format changes must update the golden fixtures: run `UPDATE_GOLDEN=1 cargo test -p agentkit-runtime-core --test serde_golden_fixtures`, review the diff, then re-run without the variable.
   - The README quickstart must stay identical to `crates/agentkit-runtime-core/examples/readme_quickstart.rs`; the audit crate fails otherwise.

## Local Verification Checklist

Before opening a pull request, run:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace        # core suite + purity audit + preserve-order regression

# Rustdoc must build without warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Packaging: the crate must build on its own, with its README and lockfile
cargo package -p agentkit-runtime-core --allow-dirty
```

`tests/preserve-order-regression` is excluded from the workspace on purpose: it enables `serde_json/preserve_order` for its own dependency tree. `cargo test --workspace` runs it through the audit crate; to run it alone:

```bash
cargo test --manifest-path tests/preserve-order-regression/Cargo.toml --target-dir target/preserve-order-regression --locked
```

## MSRV & Licensing

- **MSRV**: Rust 1.88 (Edition 2024). Do not introduce language features or dependency minimums exceeding 1.88 without bumping `rust-version` intentionally.
- **License**: All contributions are licensed under [Apache-2.0](LICENSE).
