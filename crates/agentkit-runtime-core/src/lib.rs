#![forbid(unsafe_code)]
//! # `agentkit-runtime-core`
//!
//! Pure, deterministic, callback-free Sans-I/O state machine kernel for AI agents.
//!
//! This crate performs **zero** external I/O, allocates no threads or locks, reads no system
//! clock, uses no randomness, and invokes no user callbacks. Callers feed [`RuntimeCommand`]
//! values and [`OperationResult`] receipts into [`Runtime`], then call [`Runtime::step`] with a
//! monotonic [`LogicalTime`] to receive outbound [`Operation`] requests, authoritative
//! [`RuntimeEvent`] facts, and the earliest `next_wakeup` deadline.
//!
//! ## Core Capabilities
//!
//! - Single-writer, 6-phase deterministic [`Runtime::step`] engine
//! - Minimal orthogonal fencing via [`RuntimeIncarnation`], monotonic [`OperationId`], and
//!   non-reusable [`ThreadId`]
//! - Independent RFC 8785 (JCS) canonical JSON serialization and SHA-256 hashing (`hash`)
//! - Pre-execution `ToolAuthorization`, first-class `WaitingApproval` with frozen JCS hashes,
//!   and sole `ResolveApproval` command resolution
//! - `Prompt` / `Steer` / `FollowUp` mid-run control matrix and `RunInterruptingTool` support
//! - Built-in sequential multi-agent collaboration (`spawn_agent`, `wait_agents`, `close_agent`),
//!   parent-before-child teardown, and `OrphanCleanupPending` cross-tick orphan scrubbing
//! - Single-path `CompactContext` barriers and Write-Ahead persistence barriers via [`CommitBatch`]
//! - Honest crash recovery via [`Runtime::restore`] and [`Runtime::restore_with_orphans`]

pub mod collab;
pub mod compaction;
pub mod error;
pub mod hash;
pub mod ids;
mod jcs;
pub mod protocol;
pub mod runtime;
pub mod snapshot;
mod tool_batch;
pub mod types;

pub use collab::{
    ChildNotice, CloseAgentArgs, DEFAULT_MAX_CHILDREN_PER_PARENT, DEFAULT_MAX_DEPTH,
    SPAWN_APPROVAL_POLICY_VERSION, SpawnAgentArgs, SpawnMode, TOOL_CLOSE_AGENT, TOOL_SPAWN_AGENT,
    TOOL_WAIT_AGENTS, WaitAgentsArgs, WaitMode, WaitOutcomeStatus, WaitResult, WaitTargetSnapshot,
    WaitView,
};
pub use compaction::{
    CompactionPolicy, CompactionReason, CompactionSummary, DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
    compute_compaction_context_hash,
};
pub use error::{
    CoreError, ModelFailureKind, OperationError, OperationErrorKind, SideEffectStatus,
    StorageFailureKind, ToolFailureKind,
};
pub use hash::{
    jcs_canonicalize, jcs_canonicalize_value, jcs_sha256_bytes, jcs_sha256_hex,
    jcs_sha256_value_bytes, jcs_sha256_value_hex, sha256_bytes, sha256_hex,
};
pub use ids::{
    CheckpointId, CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId,
    RuntimeIncarnation, SessionId, StepId, ThreadId, ToolCallId,
};
pub use protocol::{
    AbortCommand, ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome,
    AuthorizeToolOperation, AuthorizeToolOperationResult, CancelOperation, CloseThreadCommand,
    CommandAck, CompactCommand, CompactContextOperation, CompactionOperationResult,
    ConvergeClosingThreadsCommand, CreateThreadOperation, CreateThreadOperationResult,
    DeleteThreadOperation, DeleteThreadOperationResult, FollowUpCommand, ForkThreadOperation,
    ForkThreadOperationResult, IgnoredResultReason, LoadThreadOperation, LoadThreadOperationResult,
    LoadedThreadPayload, ModelOperationResult, Operation, OperationKind, OperationResult,
    OperationResultPayload, PersistCommitBatchOperation, PersistCommitBatchResult, PromptCommand,
    RequestApprovalOperation, ResolveApprovalCommand, RunModelOperation, RunOutcome,
    RunToolOperation, RuntimeCommand, RuntimeEvent, RuntimeEventPayload, SetSystemPromptCommand,
    SteerCommand, StepOutput, ToolAuthorizationDecision, ToolAuthorizationOutcome,
    ToolOperationResult, WaitCommand,
};
pub use runtime::Runtime;
pub use snapshot::{RestorePolicy, RuntimeSnapshot, SCHEMA_VERSION, ThreadSnapshot};
pub use types::{
    AttachThreadSpec, BlobRef, CanonicalMessage, ColdThreadSpec, CommitBatch, ContentBlock,
    DEFAULT_APPROVAL_TIMEOUT_MS, DEFAULT_PERSIST_RETRY_INITIAL_BACKOFF_MS,
    DEFAULT_PERSIST_RETRY_MAX_BACKOFF_MS, DirtyCut, DurabilityClass, GraphView, MessageRole,
    ModelResponse, ModelRetryPolicy, PendingApprovalView, PersistenceMode, RunPhase, RuntimeConfig,
    SystemPrompt, ThreadStatus, ThreadSummary, ThreadView, TokenUsage, ToolAuthorizationMode,
    ToolCall, ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
