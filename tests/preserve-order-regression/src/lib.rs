//! Cross-crate feature-unification test fixture crate that depends on both `agentkit-runtime-core`
//! and `serde_json` with `features = ["preserve_order"]`.

pub use agentkit_runtime_core;
pub use serde_json;
