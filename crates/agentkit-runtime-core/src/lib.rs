#![forbid(unsafe_code)]
//! # `agentkit-runtime-core`
//!
//! Pure, deterministic, callback-free Sans-I/O state machine kernel for AI agents.
//!
//! This crate performs **zero** external I/O, allocates no threads or locks, reads no system
//! clock, uses no randomness, and invokes no user callbacks. Callers feed [`RuntimeCommand`]
//! values and [`OperationResult`] receipts into [`Runtime`], then call [`Runtime::step`] with a
//! monotonic [`LogicalTime`] to receive the step's full delta ([`StepOutput`]): every appended
//! transcript entry, every created thread, the outcome of every command, the outbound
//! [`Operation`] requests, authoritative [`RuntimeEvent`] facts, and the earliest `next_wakeup`.
//!
//! ## Core Capabilities
//!
//! - Single-writer, 5-phase deterministic [`Runtime::step`] engine that owns no storage
//! - Explicit per-step delta: [`StepOutput`] tells the caller exactly what to commit
//! - Minimal orthogonal fencing via [`RuntimeIncarnation`], monotonic [`OperationId`], and
//!   non-reusable [`ThreadId`]
//! - Independent RFC 8785 (JCS) canonical JSON serialization and SHA-256 hashing (`hash`)
//! - Pre-execution tool authorization, first-class `WaitingApproval` with frozen JCS hashes,
//!   and sole `ResolveApproval` command resolution
//! - `Prompt` / `ContinueRun` / `Steer` / `FollowUp` control matrix and run-interrupting tool support
//! - Built-in sequential multi-agent collaboration (`spawn_agent`, `wait_agents`, `close_agent`)
//!   as a pure in-memory thread graph with synchronous child creation and forking
//! - Single-path `CompactContext` barriers that trim superseded entries from memory
//! - `O(1)` [`CoreCheckpoint`] plus honest crash recovery via [`Runtime::recover`]

pub mod checkpoint;
pub mod collab;
pub mod compaction;
pub mod error;
pub mod hash;
pub mod identity;
pub mod ids;
mod jcs;
pub mod protocol;
pub mod runtime;
mod tool_batch;
pub mod types;

pub use checkpoint::{
    ActiveCompactionCheckpoint, ActiveRunCheckpoint, ActiveWaitCheckpoint, CheckpointCoverage,
    CheckpointRunFacts, CoreCheckpoint, CoreCheckpointV3, RecoveryPolicy, RunFactScope,
    RunTimeoutCheckpoint, SCHEMA_VERSION, ThreadCheckpoint,
};
pub use collab::{
    ChildNotice, CloseAgentArgs, DEFAULT_MAX_CHILDREN_PER_PARENT, DEFAULT_MAX_DEPTH,
    SPAWN_APPROVAL_POLICY_VERSION, SpawnAgentArgs, SpawnMode, TOOL_CLOSE_AGENT, TOOL_SPAWN_AGENT,
    TOOL_WAIT_AGENTS, WaitAgentsArgs, WaitMode, WaitOutcomeStatus, WaitResult, WaitTargetSnapshot,
    WaitView,
};
pub use compaction::{
    BLOB_REF_ESTIMATED_TOKENS, CompactionPolicy, CompactionReason, CompactionSummary,
    DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES, compute_compaction_context_hash,
    estimate_input_tokens,
};
pub use error::{
    CoreError, ModelFailureKind, OperationError, OperationErrorKind, SideEffectStatus,
    ToolFailureKind,
};
pub use hash::{
    jcs_canonicalize, jcs_canonicalize_value, jcs_sha256_bytes, jcs_sha256_hex,
    jcs_sha256_value_bytes, jcs_sha256_value_hex, sha256_bytes, sha256_hex,
};
pub use identity::{CallRef, ControlTarget, OpRef};
pub use ids::{
    CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, SessionId,
    StepId, ThreadId, ToolCallId,
};
pub use protocol::{
    AbortCommand, ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome,
    AuthorizeToolOperation, AuthorizeToolOperationResult, BackgroundExecution,
    BackgroundNoticeCommand, CallDisposition, CallFact, CancelOperation, CloseThreadCommand,
    CommandAck, CommandOutcome, CompactCommand, CompactContextOperation, CompactionOperationResult,
    ContinueRunCommand, FollowUpCommand, IgnoredResultReason, ModelOperationResult, Operation,
    OperationKind, OperationResult, OperationResultPayload, PromptCommand, RemainingEffect,
    RequestApprovalOperation, ResolveApprovalCommand, RunAbortOrigin, RunFactUpdate, RunFacts,
    RunModelOperation, RunOutcome, RunToolOperation, RuntimeCommand, RuntimeEvent,
    RuntimeEventPayload, SetSystemPromptCommand, SteerCommand, StepOutput, ThreadEntryDelta,
    ThreadHeader, ToolAuthorizationDecision, ToolAuthorizationOutcome, ToolEvidence,
    ToolOperationResult, UpdateSessionSurfaceCommand, WaitCommand,
};
pub use runtime::{Runtime, StepMode};
pub use types::{
    AttachThreadSpec, BlobRef, CanonicalMessage, ContentBlock, DEFAULT_APPROVAL_TIMEOUT_MS,
    DurabilityClass, GraphView, MessageRole, ModelResponse, ModelRetryPolicy, PendingApprovalView,
    RunPhase, RuntimeConfig, SystemPrompt, ThreadStatus, ThreadSummary, ThreadView, TokenUsage,
    ToolAuthorizationMode, ToolCall, ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
