//! Workspace-level packaging, Sans-I/O purity, and cross-crate feature-unification audits.
//!
//! Kept in a dedicated `publish = false` workspace member so `cargo test --workspace` enforces
//! every workspace invariant while `crates/agentkit-runtime-core` stays self-contained for
//! `cargo package` / `cargo publish`.
