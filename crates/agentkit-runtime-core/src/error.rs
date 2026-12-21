use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ids::{
    EntryId, LogicalTime, OperationId, RunId, RuntimeIncarnation, StepId, ThreadId, ToolCallId,
};
use crate::protocol::OperationKind;
use crate::types::ThreadStatus;

/// Whether an operation or failure may have caused external side effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SideEffectStatus {
    None,
    Unknown,
    Committed,
}

/// Closed-set model failure taxonomy mapped by Host provider adapters.
/// `Runtime` is the sole authority deciding retries and backoff from this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelFailureKind {
    RateLimited,
    Transient,
    Timeout,
    ContextOverflow,
    Authentication,
    InvalidRequest,
    ContentPolicy,
    WorkerPanic,
    Fatal,
}

impl ModelFailureKind {
    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::RateLimited | Self::Transient | Self::Timeout)
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::RateLimited => "model_rate_limited",
            Self::Transient => "model_transient",
            Self::Timeout => "model_timeout",
            Self::ContextOverflow => "model_context_overflow",
            Self::Authentication => "model_authentication",
            Self::InvalidRequest => "model_invalid_request",
            Self::ContentPolicy => "model_content_policy",
            Self::WorkerPanic => "model_worker_panic",
            Self::Fatal => "model_fatal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolFailureKind {
    ExecutionFailed,
    Timeout,
    Denied,
    UnknownTool,
    MalformedArguments,
    WorkerPanic,
    /// Interception before the tool started; only paired with a matching never-started proof.
    NotStarted,
    /// Interception before a write started because the task paused new writes.
    WritePaused,
}

impl ToolFailureKind {
    pub const fn code(self) -> &'static str {
        match self {
            Self::ExecutionFailed => "tool_execution_failed",
            Self::Timeout => "tool_timeout",
            Self::Denied => "tool_denied",
            Self::UnknownTool => "unknown_tool",
            Self::MalformedArguments => "malformed_arguments",
            Self::WorkerPanic => "tool_worker_panic",
            Self::NotStarted => "tool_not_started",
            Self::WritePaused => "tool_write_paused",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "category", rename_all = "snake_case")]
#[non_exhaustive]
pub enum OperationErrorKind {
    Model { failure_kind: ModelFailureKind },
    Tool { failure_kind: ToolFailureKind },
    CompactionFailed,
    WorkerPanic,
    Cancelled,
    Timeout,
}

/// Machine-readable error returned inside `OperationResult` or attached to terminal `RunOutcome::Failed`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("{code}: {message}")]
#[serde(rename_all = "snake_case")]
pub struct OperationError {
    pub code: String,
    pub message: String,
    pub kind: OperationErrorKind,
    pub side_effect_status: SideEffectStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
}

impl OperationError {
    pub fn model(failure_kind: ModelFailureKind, message: impl Into<String>) -> Self {
        Self {
            code: failure_kind.code().to_string(),
            message: message.into(),
            kind: OperationErrorKind::Model { failure_kind },
            side_effect_status: SideEffectStatus::None,
            retry_after_ms: None,
        }
    }

    pub fn with_retry_after_ms(mut self, retry_after_ms: u64) -> Self {
        self.retry_after_ms = Some(retry_after_ms);
        self
    }

    pub fn with_side_effect_status(mut self, status: SideEffectStatus) -> Self {
        self.side_effect_status = status;
        self
    }

    pub fn tool(
        failure_kind: ToolFailureKind,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
    ) -> Self {
        Self {
            code: failure_kind.code().to_string(),
            message: message.into(),
            kind: OperationErrorKind::Tool { failure_kind },
            side_effect_status,
            retry_after_ms: None,
        }
    }

    pub fn compaction_failed(message: impl Into<String>) -> Self {
        Self {
            code: "compaction_failed".to_string(),
            message: message.into(),
            kind: OperationErrorKind::CompactionFailed,
            side_effect_status: SideEffectStatus::None,
            retry_after_ms: None,
        }
    }

    pub fn worker_panic(
        operation_kind: OperationKind,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
    ) -> Self {
        let kind = match operation_kind {
            OperationKind::RunModel => OperationErrorKind::Model {
                failure_kind: ModelFailureKind::WorkerPanic,
            },
            OperationKind::RunTool | OperationKind::AuthorizeTool => OperationErrorKind::Tool {
                failure_kind: ToolFailureKind::WorkerPanic,
            },
            _ => OperationErrorKind::WorkerPanic,
        };
        Self {
            code: "worker_panic".to_string(),
            message: message.into(),
            kind,
            side_effect_status,
            retry_after_ms: None,
        }
    }

    pub fn timeout(message: impl Into<String>, side_effect_status: SideEffectStatus) -> Self {
        Self {
            code: "timeout".to_string(),
            message: message.into(),
            kind: OperationErrorKind::Timeout,
            side_effect_status,
            retry_after_ms: None,
        }
    }

    pub fn cancelled(message: impl Into<String>, side_effect_status: SideEffectStatus) -> Self {
        Self {
            code: "cancelled".to_string(),
            message: message.into(),
            kind: OperationErrorKind::Cancelled,
            side_effect_status,
            retry_after_ms: None,
        }
    }

    /// Explicit pre-start interception error. The Runtime only turns this into
    /// `CallDisposition::NotStarted` when the same step carries the exact never-started proof.
    pub fn tool_not_started(message: impl Into<String>) -> Self {
        Self::tool(ToolFailureKind::NotStarted, message, SideEffectStatus::None)
    }

    /// Whether this error explicitly reports interception before the tool started.
    pub fn is_tool_not_started(&self) -> bool {
        self.kind
            == OperationErrorKind::Tool {
                failure_kind: ToolFailureKind::NotStarted,
            }
            && self.side_effect_status == SideEffectStatus::None
    }

    /// Explicit pre-start write interception caused by a task-wide write pause. Runtime never
    /// derives this from message text; the structured kind and clean side-effect status decide.
    pub fn write_paused(message: impl Into<String>) -> Self {
        Self::tool(
            ToolFailureKind::WritePaused,
            message,
            SideEffectStatus::None,
        )
    }

    /// Structural write-pause marker. Terminal blocked-Run errors may carry the aggregate
    /// side-effect status of real in-flight results, so cleanliness is checked separately when
    /// accepting an interception receipt.
    pub fn is_write_paused(&self) -> bool {
        self.kind
            == OperationErrorKind::Tool {
                failure_kind: ToolFailureKind::WritePaused,
            }
    }

    /// Whether this is a clean pre-start write-pause interception receipt.
    pub fn is_write_paused_not_started(&self) -> bool {
        self.is_write_paused() && self.side_effect_status == SideEffectStatus::None
    }
}

/// Core protocol, validation, and state-admission errors returned synchronously by `Runtime`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "code", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CoreError {
    #[error("invalid runtime configuration: {message}")]
    InvalidConfig { message: String },

    #[error("non-monotonic logical time: previous {previous}, provided {provided}")]
    NonMonotonicTime {
        previous: LogicalTime,
        provided: LogicalTime,
    },

    #[error("thread not found: {thread_id}")]
    ThreadNotFound { thread_id: ThreadId },

    #[error("duplicate thread id: {thread_id}")]
    DuplicateThreadId { thread_id: ThreadId },

    #[error("invalid thread id: {reason}")]
    InvalidThreadId { reason: String },

    #[error("thread {thread_id} is busy in status {status:?}")]
    #[serde(rename = "busy")]
    ThreadBusy {
        thread_id: ThreadId,
        status: ThreadStatus,
    },

    #[error("thread {thread_id} is closed ({status:?})")]
    ThreadClosed {
        thread_id: ThreadId,
        status: ThreadStatus,
    },

    #[error("command `{command}` is not allowed on thread {thread_id} in status {status:?}")]
    InvalidStateForCommand {
        thread_id: ThreadId,
        status: ThreadStatus,
        command: String,
    },

    #[error("the control target on thread {thread_id} is no longer available")]
    ControlTargetChanged { thread_id: ThreadId },

    #[error("cannot start `{command}` during finalization")]
    Finalizing { command: String },

    #[error("wrong operation kind for {operation_id}: expected {expected:?}, got {actual:?}")]
    #[serde(rename = "wrong_kind")]
    WrongOperationKind {
        operation_id: OperationId,
        expected: OperationKind,
        actual: OperationKind,
    },

    #[error("unknown operation id: {operation_id}")]
    UnknownOperationId { operation_id: OperationId },

    #[error("mismatched thread id for {operation_id}: expected {expected}, got {actual}")]
    MismatchedThreadId {
        operation_id: OperationId,
        expected: ThreadId,
        actual: ThreadId,
    },

    #[error("mismatched run id for {operation_id}: expected {expected:?}, got {actual:?}")]
    MismatchedRunId {
        operation_id: OperationId,
        expected: Option<RunId>,
        actual: Option<RunId>,
    },

    #[error("mismatched step id for {operation_id}: expected {expected:?}, got {actual:?}")]
    MismatchedStepId {
        operation_id: OperationId,
        expected: Option<StepId>,
        actual: Option<StepId>,
    },

    #[error("mismatched call id for {operation_id}: expected {expected:?}, got {actual:?}")]
    MismatchedCallId {
        operation_id: OperationId,
        expected: Option<ToolCallId>,
        actual: Option<ToolCallId>,
    },

    #[error("mismatched attempt for {operation_id}: expected {expected:?}, got {actual:?}")]
    MismatchedAttempt {
        operation_id: OperationId,
        expected: Option<u32>,
        actual: Option<u32>,
    },

    #[error("mismatched source_leaf_id for {operation_id}: expected {expected}, got {actual}")]
    MismatchedSourceLeafId {
        operation_id: OperationId,
        expected: EntryId,
        actual: EntryId,
    },

    #[error("mismatched context_hash for {operation_id}: expected {expected}, got {actual}")]
    MismatchedContextHash {
        operation_id: OperationId,
        expected: String,
        actual: String,
    },

    #[error("future runtime incarnation: current {current}, provided {provided}")]
    FutureRuntimeIncarnation {
        current: RuntimeIncarnation,
        provided: RuntimeIncarnation,
    },

    #[error("stale runtime incarnation: current {current}, provided {provided}")]
    StaleRuntimeIncarnation {
        current: RuntimeIncarnation,
        provided: RuntimeIncarnation,
    },

    #[error("pending approval not found on thread {thread_id} for {operation_id}")]
    ApprovalNotFound {
        thread_id: ThreadId,
        operation_id: OperationId,
    },

    #[error("mismatched args_hash for {operation_id}: expected {expected}, got {actual}")]
    MismatchedArgsHash {
        operation_id: OperationId,
        expected: String,
        actual: String,
    },

    #[error("mismatched policy_version for {operation_id}: expected {expected}, got {actual}")]
    MismatchedPolicyVersion {
        operation_id: OperationId,
        expected: String,
        actual: String,
    },

    #[error(
        "approval {operation_id} on thread {thread_id} expired at {deadline} (logical_time={logical_time})"
    )]
    ApprovalExpired {
        thread_id: ThreadId,
        operation_id: OperationId,
        deadline: LogicalTime,
        logical_time: LogicalTime,
    },

    #[error("approval {operation_id} on thread {thread_id} was already resolved")]
    ApprovalAlreadyResolved {
        thread_id: ThreadId,
        operation_id: OperationId,
    },

    #[error("unsupported schema version: expected {expected}, got {actual}")]
    UnsupportedSchemaVersion { expected: u32, actual: u32 },

    #[error("corrupted checkpoint: {message}")]
    CorruptedCheckpoint { message: String },

    #[error("canonical JSON (RFC 8785) encoding failed: {message}")]
    CanonicalizationFailed { message: String },

    #[error("wait targets on thread {thread_id} must not be empty")]
    EmptyWaitTargets { thread_id: ThreadId },

    #[error("wait target {target_thread_id} is not a descendant of thread {thread_id}")]
    NonDescendantWaitTarget {
        thread_id: ThreadId,
        target_thread_id: ThreadId,
    },
}

impl CoreError {
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidConfig { .. } => "invalid_config",
            Self::NonMonotonicTime { .. } => "non_monotonic_time",
            Self::ThreadNotFound { .. } => "thread_not_found",
            Self::DuplicateThreadId { .. } => "duplicate_thread_id",
            Self::InvalidThreadId { .. } => "invalid_thread_id",
            Self::ThreadBusy { .. } => "busy",
            Self::ThreadClosed { .. } => "thread_closed",
            Self::InvalidStateForCommand { .. } => "invalid_state_for_command",
            Self::ControlTargetChanged { .. } => "control_target_changed",
            Self::Finalizing { .. } => "finalizing",
            Self::WrongOperationKind { .. } => "wrong_kind",
            Self::UnknownOperationId { .. } => "unknown_operation_id",
            Self::MismatchedThreadId { .. } => "mismatched_thread_id",
            Self::MismatchedRunId { .. } => "mismatched_run_id",
            Self::MismatchedStepId { .. } => "mismatched_step_id",
            Self::MismatchedCallId { .. } => "mismatched_call_id",
            Self::MismatchedAttempt { .. } => "mismatched_attempt",
            Self::MismatchedSourceLeafId { .. } => "mismatched_source_leaf_id",
            Self::MismatchedContextHash { .. } => "mismatched_context_hash",
            Self::FutureRuntimeIncarnation { .. } => "future_runtime_incarnation",
            Self::StaleRuntimeIncarnation { .. } => "stale_runtime_incarnation",
            Self::ApprovalNotFound { .. } => "approval_not_found",
            Self::MismatchedArgsHash { .. } => "mismatched_args_hash",
            Self::MismatchedPolicyVersion { .. } => "mismatched_policy_version",
            Self::ApprovalExpired { .. } => "approval_expired",
            Self::ApprovalAlreadyResolved { .. } => "approval_already_resolved",
            Self::UnsupportedSchemaVersion { .. } => "unsupported_schema_version",
            Self::CorruptedCheckpoint { .. } => "corrupted_checkpoint",
            Self::CanonicalizationFailed { .. } => "canonicalization_failed",
            Self::EmptyWaitTargets { .. } => "empty_wait_targets",
            Self::NonDescendantWaitTarget { .. } => "non_descendant_wait_target",
        }
    }

    pub const fn side_effect_status(&self) -> SideEffectStatus {
        SideEffectStatus::None
    }
}
