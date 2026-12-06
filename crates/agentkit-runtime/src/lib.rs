#![forbid(unsafe_code)]
//! # `agentkit-runtime`
//!
//! Umbrella facade crate for the deterministic, Sans-I/O Rust agent runtime.
//!
//! ## Architecture
//!
//! - [`core`] (`agentkit-runtime-core`) — Pure, callback-free Sans-I/O state machine with
//!   deterministic logical time, RFC 8785 (JCS) canonical hashing, approvals, subagent
//!   collaboration, and context compaction.
//! - [`store`] (`agentkit-runtime-store`, enabled via `feature = "store"`) — Atomic
//!   `CommitBatch` persistence seam with [`MemoryStore`] and optional [`SqliteStore`]
//!   (`feature = "sqlite"`).
//! - [`host`] (`agentkit-runtime-host`, enabled via `feature = "host"`) — Single-writer Tokio
//!   driver owning [`Runtime`], executing off-loop workers with bounded concurrency, stream
//!   egress gating, cooperative cancellation, and graceful/forced shutdown.
//!
//! ## Feature Flags
//!
//! - `default = ["host", "sqlite"]`
//! - `store` — Enables [`store`] (`MemoryStore`, [`Store`]) without SQLite/C compilation.
//! - `sqlite` — Enables `store` plus [`SqliteStore`] (bundled SQLite in WAL mode).
//! - `host` — Enables `store` plus [`host`] ([`Host`], [`HostConfig`], [`HostHandle`]) without
//!   forcing SQLite.

pub use agentkit_runtime_core as core;
#[cfg(feature = "host")]
pub use agentkit_runtime_host as host;
#[cfg(feature = "store")]
pub use agentkit_runtime_store as store;

pub use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, FollowUpCommand, LogicalTime,
    MessageRole, ModelResponse, Operation, OperationError, OperationResult, PersistenceMode,
    PromptCommand, ResolveApprovalCommand, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, SessionId, SteerCommand, ThreadId, ThreadStatus, ToolCall, ToolCallId, ToolSpec,
};

#[cfg(feature = "store")]
pub use agentkit_runtime_store::{MemoryStore, OwnerEpoch, Store, StoreError};

#[cfg(feature = "sqlite")]
pub use agentkit_runtime_store::SqliteStore;

#[cfg(feature = "host")]
pub use agentkit_runtime_host::{
    AllowAllAuthorizer, ApprovalHandler, BoxFuture, Compactor, Host, HostConfig, HostError,
    HostHandle, ModelExecutionContext, ModelExecutionOutput, ModelProvider, ShutdownReport,
    ToolAuthorizer, ToolExecutionContext, ToolRunner,
};
