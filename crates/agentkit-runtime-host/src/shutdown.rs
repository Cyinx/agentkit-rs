use agentkit_runtime_core::{
    CheckpointId, DirtyCut, EntryId, LogicalTime, OperationId, PersistenceMode, RunId, ThreadId,
    ThreadStatus, ToolCallId,
};
use serde::{Deserialize, Serialize};

use crate::worker::{CancelAckRecord, InDoubtWorker};

/// Shutdown mode requested on `HostHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ShutdownMode {
    Graceful,
    Forced,
}

/// Honest terminal classification of a `Host` shutdown sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ShutdownOutcome {
    /// Graceful shutdown drained all workers, committed all durable `DirtyCut`s, and left zero in-doubt workers.
    Clean,
    /// Graceful shutdown deadline expired with still-running workers or uncommitted durable data.
    TimedOut,
    /// Immediate forced shutdown was executed without waiting for workers or pending commits.
    Forced,
    /// `Runtime` was owner-fenced; uncommitted durable data could not be committed.
    OwnerFenced,
    /// Persistence failed or retries were exhausted before all durable `DirtyCut`s were committed.
    IncompletePersist,
}

/// Per-thread committed vs leaf watermark summary in `ShutdownReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadCommitWatermark {
    pub thread_id: ThreadId,
    pub persistence_mode: PersistenceMode,
    pub status: ThreadStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
}

/// Pending human approval recorded in `ShutdownReport` when threads remain in `WaitingApproval`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PendingApprovalInfo {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<OperationId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<ToolCallId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_deadline: Option<LogicalTime>,
}

/// Honest structured report returned by `Host` shutdown (graceful, timed-out, or forced).
/// Never claims uncommitted durable data was persisted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ShutdownReport {
    pub mode: ShutdownMode,
    pub outcome: ShutdownOutcome,
    /// `true` ONLY when all durable `DirtyCut`s have been committed and `owner_fenced` is `false`.
    pub all_durable_committed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_committed_checkpoint_id: Option<CheckpointId>,
    pub thread_watermarks: Vec<ThreadCommitWatermark>,
    pub uncommitted_dirty_cuts: Vec<DirtyCut>,
    pub in_doubt_workers: Vec<InDoubtWorker>,
    pub cancel_acks: Vec<CancelAckRecord>,
    pub pending_approvals: Vec<PendingApprovalInfo>,
    pub owner_fenced: bool,
}
