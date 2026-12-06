use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::collab::{SpawnMode, WaitMode, WaitResult};
use crate::compaction::{CompactionReason, CompactionSummary};
use crate::error::{
    CoreError, ModelFailureKind, OperationError, SideEffectStatus, StorageFailureKind,
};
use crate::hash::{jcs_canonicalize_value, sha256_hex};
use crate::ids::{
    CheckpointId, CommandId, EntryId, LogicalTime, OperationId, RunId, RuntimeIncarnation, StepId,
    ThreadId, ToolCallId,
};
use crate::types::{
    CanonicalMessage, CommitBatch, ContentBlock, DurabilityClass, MessageRole, ModelResponse,
    PersistenceMode, SystemPrompt, ThreadStatus, ToolSpec, TranscriptEntry,
};

// ---------------------------------------------------------------------------
// RuntimeCommand & CommandAck
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PromptCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub content: Vec<ContentBlock>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl PromptCommand {
    pub fn text(command_id: CommandId, thread_id: ThreadId, text: impl Into<String>) -> Self {
        Self {
            command_id,
            thread_id,
            content: vec![ContentBlock::text(text)],
            metadata: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SteerCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub content: Vec<ContentBlock>,
}

impl SteerCommand {
    pub fn text(command_id: CommandId, thread_id: ThreadId, text: impl Into<String>) -> Self {
        Self {
            command_id,
            thread_id,
            content: vec![ContentBlock::text(text)],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct FollowUpCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub content: Vec<ContentBlock>,
}

impl FollowUpCommand {
    pub fn text(command_id: CommandId, thread_id: ThreadId, text: impl Into<String>) -> Self {
        Self {
            command_id,
            thread_id,
            content: vec![ContentBlock::text(text)],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AbortCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SetSystemPromptCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub content: String,
}

impl SetSystemPromptCommand {
    pub fn new(command_id: CommandId, thread_id: ThreadId, content: impl Into<String>) -> Self {
        Self {
            command_id,
            thread_id,
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ApprovalDecision {
    Approve,
    Deny,
}

/// Policy action taken when a tool approval request is denied or its `approval_deadline` expires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ApprovalRejectionAction {
    /// Default: synthesize a paired error ToolResult (`approval_denied` / `approval_expired`,
    /// `side_effect_status = None`) and continue model reasoning.
    #[default]
    ReturnToModel,
    /// Explicitly abort the active `Run` on approval denial or expiration.
    AbortRun,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ResolveApprovalCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub call_id: ToolCallId,
    pub args_hash: String,
    pub policy_version: String,
    pub decision: ApprovalDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CloseThreadCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
}

/// Bounded shutdown convergence command: transitions all threads currently in
/// `ThreadStatus::Closing` to `ThreadStatus::Closed` in strict parent-before-child order
/// during the sole `Runtime::step(logical_time)` entry point while honestly preserving
/// any uncommitted Durable watermarks for `ShutdownReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ConvergeClosingThreadsCommand {
    pub command_id: CommandId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CompactCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WaitCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub targets: Vec<ThreadId>,
    #[serde(default)]
    pub mode: WaitMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// External intent submitted to `Runtime::ingest_command`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RuntimeCommand {
    Prompt(PromptCommand),
    Steer(SteerCommand),
    FollowUp(FollowUpCommand),
    Abort(AbortCommand),
    SetSystemPrompt(SetSystemPromptCommand),
    ResolveApproval(ResolveApprovalCommand),
    CloseThread(CloseThreadCommand),
    ConvergeClosingThreads(ConvergeClosingThreadsCommand),
    Compact(CompactCommand),
    Wait(WaitCommand),
}

impl RuntimeCommand {
    pub fn command_id(&self) -> &CommandId {
        match self {
            Self::Prompt(c) => &c.command_id,
            Self::Steer(c) => &c.command_id,
            Self::FollowUp(c) => &c.command_id,
            Self::Abort(c) => &c.command_id,
            Self::SetSystemPrompt(c) => &c.command_id,
            Self::ResolveApproval(c) => &c.command_id,
            Self::CloseThread(c) => &c.command_id,
            Self::ConvergeClosingThreads(c) => &c.command_id,
            Self::Compact(c) => &c.command_id,
            Self::Wait(c) => &c.command_id,
        }
    }

    pub fn thread_id(&self) -> Option<&ThreadId> {
        match self {
            Self::Prompt(c) => Some(&c.thread_id),
            Self::Steer(c) => Some(&c.thread_id),
            Self::FollowUp(c) => Some(&c.thread_id),
            Self::Abort(c) => Some(&c.thread_id),
            Self::SetSystemPrompt(c) => Some(&c.thread_id),
            Self::ResolveApproval(c) => Some(&c.thread_id),
            Self::CloseThread(c) => Some(&c.thread_id),
            Self::ConvergeClosingThreads(_) => None,
            Self::Compact(c) => Some(&c.thread_id),
            Self::Wait(c) => Some(&c.thread_id),
        }
    }

    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Prompt(_) => "prompt",
            Self::Steer(_) => "steer",
            Self::FollowUp(_) => "follow_up",
            Self::Abort(_) => "abort",
            Self::SetSystemPrompt(_) => "set_system_prompt",
            Self::ResolveApproval(_) => "resolve_approval",
            Self::CloseThread(_) => "close_thread",
            Self::ConvergeClosingThreads(_) => "converge_closing_threads",
            Self::Compact(_) => "compact",
            Self::Wait(_) => "wait",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CommandAck {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
}

// ---------------------------------------------------------------------------
// Operation & OperationKind
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OperationKind {
    RunModel,
    AuthorizeTool,
    RequestApproval,
    RunTool,
    CompactContext,
    PersistCommitBatch,
    LoadThread,
    CreateThread,
    ForkThread,
    DeleteThread,
    Cancel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RunModelOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub attempt: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<SystemPrompt>,
    pub messages: Vec<CanonicalMessage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline: Option<LogicalTime>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AuthorizeToolOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub raw_arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RequestApprovalOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub canonical_arguments: Value,
    pub args_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_scope: Option<String>,
    pub policy_version: String,
    pub approval_deadline: LogicalTime,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RunToolOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub canonical_arguments: Value,
    pub args_hash: String,
    pub read_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CompactContextOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub source_leaf_id: EntryId,
    pub context_hash: String,
    pub reason: CompactionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<SystemPrompt>,
    pub messages: Vec<CanonicalMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_kept_entry_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline: Option<LogicalTime>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PersistCommitBatchOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub batch: CommitBatch,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LoadThreadOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CreateThreadOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_entries: Vec<TranscriptEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ForkThreadOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub source_thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seed_entries: Vec<TranscriptEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DeleteThreadOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CancelOperation {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub thread_id: ThreadId,
    pub target_operation_id: OperationId,
    pub target_operation_kind: OperationKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Pure-data request emitted by `Runtime` asking `Host` to perform external work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Operation {
    RunModel(RunModelOperation),
    AuthorizeTool(AuthorizeToolOperation),
    RequestApproval(RequestApprovalOperation),
    RunTool(RunToolOperation),
    CompactContext(CompactContextOperation),
    PersistCommitBatch(PersistCommitBatchOperation),
    LoadThread(LoadThreadOperation),
    CreateThread(CreateThreadOperation),
    ForkThread(ForkThreadOperation),
    DeleteThread(DeleteThreadOperation),
    Cancel(CancelOperation),
}

impl Operation {
    pub const fn kind(&self) -> OperationKind {
        match self {
            Self::RunModel(_) => OperationKind::RunModel,
            Self::AuthorizeTool(_) => OperationKind::AuthorizeTool,
            Self::RequestApproval(_) => OperationKind::RequestApproval,
            Self::RunTool(_) => OperationKind::RunTool,
            Self::CompactContext(_) => OperationKind::CompactContext,
            Self::PersistCommitBatch(_) => OperationKind::PersistCommitBatch,
            Self::LoadThread(_) => OperationKind::LoadThread,
            Self::CreateThread(_) => OperationKind::CreateThread,
            Self::ForkThread(_) => OperationKind::ForkThread,
            Self::DeleteThread(_) => OperationKind::DeleteThread,
            Self::Cancel(_) => OperationKind::Cancel,
        }
    }

    pub const fn operation_id(&self) -> OperationId {
        match self {
            Self::RunModel(op) => op.operation_id,
            Self::AuthorizeTool(op) => op.operation_id,
            Self::RequestApproval(op) => op.operation_id,
            Self::RunTool(op) => op.operation_id,
            Self::CompactContext(op) => op.operation_id,
            Self::PersistCommitBatch(op) => op.operation_id,
            Self::LoadThread(op) => op.operation_id,
            Self::CreateThread(op) => op.operation_id,
            Self::ForkThread(op) => op.operation_id,
            Self::DeleteThread(op) => op.operation_id,
            Self::Cancel(op) => op.operation_id,
        }
    }

    pub const fn runtime_incarnation(&self) -> RuntimeIncarnation {
        match self {
            Self::RunModel(op) => op.runtime_incarnation,
            Self::AuthorizeTool(op) => op.runtime_incarnation,
            Self::RequestApproval(op) => op.runtime_incarnation,
            Self::RunTool(op) => op.runtime_incarnation,
            Self::CompactContext(op) => op.runtime_incarnation,
            Self::PersistCommitBatch(op) => op.runtime_incarnation,
            Self::LoadThread(op) => op.runtime_incarnation,
            Self::CreateThread(op) => op.runtime_incarnation,
            Self::ForkThread(op) => op.runtime_incarnation,
            Self::DeleteThread(op) => op.runtime_incarnation,
            Self::Cancel(op) => op.runtime_incarnation,
        }
    }

    pub fn thread_id(&self) -> &ThreadId {
        match self {
            Self::RunModel(op) => &op.thread_id,
            Self::AuthorizeTool(op) => &op.thread_id,
            Self::RequestApproval(op) => &op.thread_id,
            Self::RunTool(op) => &op.thread_id,
            Self::CompactContext(op) => &op.thread_id,
            Self::PersistCommitBatch(op) => &op.thread_id,
            Self::LoadThread(op) => &op.thread_id,
            Self::CreateThread(op) => &op.thread_id,
            Self::ForkThread(op) => &op.thread_id,
            Self::DeleteThread(op) => &op.thread_id,
            Self::Cancel(op) => &op.thread_id,
        }
    }
}

// ---------------------------------------------------------------------------
// OperationResult (discriminated typed envelope)
// ---------------------------------------------------------------------------

mod snake_case_result {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum Repr<T, E> {
        Ok(T),
        Err(E),
    }

    pub fn serialize<T, E, S>(value: &Result<T, E>, serializer: S) -> Result<S::Ok, S::Error>
    where
        T: Serialize,
        E: Serialize,
        S: Serializer,
    {
        match value {
            Ok(v) => Repr::<&T, &E>::Ok(v).serialize(serializer),
            Err(e) => Repr::<&T, &E>::Err(e).serialize(serializer),
        }
    }

    pub fn deserialize<'de, T, E, D>(deserializer: D) -> Result<Result<T, E>, D::Error>
    where
        T: Deserialize<'de>,
        E: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        match Repr::<T, E>::deserialize(deserializer)? {
            Repr::Ok(v) => Ok(Ok(v)),
            Repr::Err(e) => Ok(Err(e)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelOperationResult {
    /// Required flag indicating whether any streaming/partial output was already emitted downstream.
    /// When `true`, `Runtime` MUST NOT auto-retry on any error kind.
    pub emitted_partial_output: bool,
    #[serde(with = "snake_case_result")]
    pub outcome: Result<ModelResponse, OperationError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PersistCommitBatchResult {
    pub checkpoint_id: CheckpointId,
    #[serde(with = "snake_case_result")]
    pub outcome: Result<(), OperationError>,
}

/// Pre-execution policy, hook, and argument-canonicalization decision returned by `Host`
/// in response to `Operation::AuthorizeTool` (ADR-0002).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolAuthorizationDecision {
    Allow {
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_version: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
    Deny {
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_version: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
    RequireApproval {
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        policy_version: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        approval_timeout_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on_reject: Option<ApprovalRejectionAction>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
}

impl ToolAuthorizationDecision {
    /// Builds an `Allow` decision after RFC 8785 (JCS) canonicalizing `arguments`
    /// and computing its JCS SHA-256 `args_hash`.
    pub fn allow(arguments: Value) -> Result<Self, CoreError> {
        let canonical_json = jcs_canonicalize_value(&arguments)?;
        let args_hash = sha256_hex(canonical_json.as_bytes());
        let canonical_arguments: Value = serde_json::from_str(&canonical_json).map_err(|err| {
            CoreError::CanonicalizationFailed {
                message: format!("failed to parse canonical arguments JSON: {err}"),
            }
        })?;
        Ok(Self::Allow {
            canonical_arguments,
            args_hash,
            target_scope: None,
            policy_version: None,
            metadata: BTreeMap::new(),
        })
    }

    pub fn deny(reason: impl Into<String>) -> Self {
        Self::Deny {
            reason: reason.into(),
            code: None,
            target_scope: None,
            policy_version: None,
            metadata: BTreeMap::new(),
        }
    }

    /// Builds a `RequireApproval` decision with RFC 8785 (JCS) canonicalized `arguments`
    /// and frozen JCS SHA-256 `args_hash`.
    pub fn require_approval(
        arguments: Value,
        policy_version: impl Into<String>,
    ) -> Result<Self, CoreError> {
        let canonical_json = jcs_canonicalize_value(&arguments)?;
        let args_hash = sha256_hex(canonical_json.as_bytes());
        let canonical_arguments: Value = serde_json::from_str(&canonical_json).map_err(|err| {
            CoreError::CanonicalizationFailed {
                message: format!("failed to parse canonical arguments JSON: {err}"),
            }
        })?;
        Ok(Self::RequireApproval {
            canonical_arguments,
            args_hash,
            target_scope: None,
            policy_version: policy_version.into(),
            approval_timeout_ms: None,
            on_reject: None,
            metadata: BTreeMap::new(),
        })
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        if let Self::Deny { code: slot, .. } = &mut self {
            *slot = Some(code.into());
        }
        self
    }

    pub fn with_target_scope(mut self, scope: impl Into<String>) -> Self {
        let scope = Some(scope.into());
        match &mut self {
            Self::Allow { target_scope, .. }
            | Self::Deny { target_scope, .. }
            | Self::RequireApproval { target_scope, .. } => {
                *target_scope = scope;
            }
        }
        self
    }

    pub fn with_policy_version(mut self, version: impl Into<String>) -> Self {
        let version = version.into();
        match &mut self {
            Self::Allow { policy_version, .. } | Self::Deny { policy_version, .. } => {
                *policy_version = Some(version);
            }
            Self::RequireApproval { policy_version, .. } => {
                *policy_version = version;
            }
        }
        self
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: Value) -> Self {
        match &mut self {
            Self::Allow { metadata, .. }
            | Self::Deny { metadata, .. }
            | Self::RequireApproval { metadata, .. } => {
                metadata.insert(key.into(), value);
            }
        }
        self
    }

    pub fn with_approval_timeout_ms(mut self, timeout_ms: u64) -> Self {
        if let Self::RequireApproval {
            approval_timeout_ms,
            ..
        } = &mut self
        {
            *approval_timeout_ms = Some(timeout_ms);
        }
        self
    }

    pub fn with_on_reject(mut self, action: ApprovalRejectionAction) -> Self {
        if let Self::RequireApproval { on_reject, .. } = &mut self {
            *on_reject = Some(action);
        }
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct AuthorizeToolOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<ToolAuthorizationDecision, OperationError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<Value, OperationError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LoadedThreadPayload {
    pub entries: Vec<TranscriptEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct LoadThreadOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<LoadedThreadPayload, OperationError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CreateThreadOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<(), OperationError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ForkThreadOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<(), OperationError>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DeleteThreadOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<(), OperationError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CompactionOperationResult {
    pub source_leaf_id: EntryId,
    pub context_hash: String,
    #[serde(with = "snake_case_result")]
    pub outcome: Result<CompactionSummary, OperationError>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result_kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum OperationResultPayload {
    RunModel(ModelOperationResult),
    AuthorizeTool(AuthorizeToolOperationResult),
    RunTool(ToolOperationResult),
    Compaction(CompactionOperationResult),
    PersistCommitBatch(PersistCommitBatchResult),
    LoadThread(LoadThreadOperationResult),
    CreateThread(CreateThreadOperationResult),
    ForkThread(ForkThreadOperationResult),
    DeleteThread(DeleteThreadOperationResult),
}

impl OperationResultPayload {
    pub const fn kind(&self) -> OperationKind {
        match self {
            Self::RunModel(_) => OperationKind::RunModel,
            Self::AuthorizeTool(_) => OperationKind::AuthorizeTool,
            Self::RunTool(_) => OperationKind::RunTool,
            Self::Compaction(_) => OperationKind::CompactContext,
            Self::PersistCommitBatch(_) => OperationKind::PersistCommitBatch,
            Self::LoadThread(_) => OperationKind::LoadThread,
            Self::CreateThread(_) => OperationKind::CreateThread,
            Self::ForkThread(_) => OperationKind::ForkThread,
            Self::DeleteThread(_) => OperationKind::DeleteThread,
        }
    }
}

/// Authoritative completion receipt returned by `Host` to `Runtime::ingest_result`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct OperationResult {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub operation_kind: OperationKind,
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<ToolCallId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    pub payload: OperationResultPayload,
}

impl OperationResult {
    #[allow(clippy::too_many_arguments)]
    pub fn model_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        attempt: u32,
        emitted_partial_output: bool,
        response: ModelResponse,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::RunModel,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: None,
            attempt: Some(attempt),
            payload: OperationResultPayload::RunModel(ModelOperationResult {
                emitted_partial_output,
                outcome: Ok(response),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn model_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        attempt: u32,
        emitted_partial_output: bool,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::RunModel,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: None,
            attempt: Some(attempt),
            payload: OperationResultPayload::RunModel(ModelOperationResult {
                emitted_partial_output,
                outcome: Err(error),
            }),
        }
    }

    pub fn persist_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        checkpoint_id: CheckpointId,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::PersistCommitBatch,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::PersistCommitBatch(PersistCommitBatchResult {
                checkpoint_id,
                outcome: Ok(()),
            }),
        }
    }

    pub fn persist_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        checkpoint_id: CheckpointId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::PersistCommitBatch,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::PersistCommitBatch(PersistCommitBatchResult {
                checkpoint_id,
                outcome: Err(error),
            }),
        }
    }

    pub fn authorize_tool_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        decision: ToolAuthorizationDecision,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::AuthorizeTool,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: Some(call_id),
            attempt: None,
            payload: OperationResultPayload::AuthorizeTool(AuthorizeToolOperationResult {
                outcome: Ok(decision),
            }),
        }
    }

    pub fn authorize_tool_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::AuthorizeTool,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: Some(call_id),
            attempt: None,
            payload: OperationResultPayload::AuthorizeTool(AuthorizeToolOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn tool_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        output: Value,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::RunTool,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: Some(call_id),
            attempt: None,
            payload: OperationResultPayload::RunTool(ToolOperationResult {
                outcome: Ok(output),
            }),
        }
    }

    pub fn tool_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::RunTool,
            thread_id,
            run_id: Some(run_id),
            step_id: Some(step_id),
            call_id: Some(call_id),
            attempt: None,
            payload: OperationResultPayload::RunTool(ToolOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn load_thread_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        entries: Vec<TranscriptEntry>,
        leaf_id: Option<EntryId>,
        persisted_watermark: Option<EntryId>,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::LoadThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::LoadThread(LoadThreadOperationResult {
                outcome: Ok(LoadedThreadPayload {
                    entries,
                    leaf_id,
                    persisted_watermark,
                }),
            }),
        }
    }

    pub fn load_thread_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::LoadThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::LoadThread(LoadThreadOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn create_thread_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::CreateThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::CreateThread(CreateThreadOperationResult {
                outcome: Ok(()),
            }),
        }
    }

    pub fn create_thread_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::CreateThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::CreateThread(CreateThreadOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn fork_thread_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::ForkThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::ForkThread(ForkThreadOperationResult {
                outcome: Ok(()),
            }),
        }
    }

    pub fn fork_thread_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::ForkThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::ForkThread(ForkThreadOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn delete_thread_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::DeleteThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::DeleteThread(DeleteThreadOperationResult {
                outcome: Ok(()),
            }),
        }
    }

    pub fn delete_thread_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::DeleteThread,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::DeleteThread(DeleteThreadOperationResult {
                outcome: Err(error),
            }),
        }
    }

    pub fn compaction_ok(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        source_leaf_id: EntryId,
        context_hash: String,
        summary: CompactionSummary,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::CompactContext,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::Compaction(CompactionOperationResult {
                source_leaf_id,
                context_hash,
                outcome: Ok(summary),
            }),
        }
    }

    pub fn compaction_err(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        source_leaf_id: EntryId,
        context_hash: String,
        error: OperationError,
    ) -> Self {
        Self {
            runtime_incarnation,
            operation_id,
            operation_kind: OperationKind::CompactContext,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            payload: OperationResultPayload::Compaction(CompactionOperationResult {
                source_leaf_id,
                context_hash,
                outcome: Err(error),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// RuntimeEvent & StepOutput
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IgnoredResultReason {
    StaleIncarnation,
    Late,
    Duplicate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RunOutcome {
    Settled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_entry_id: Option<EntryId>,
    },
    InputRequired {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_entry_id: Option<EntryId>,
    },
    Aborted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        side_effect_status: SideEffectStatus,
    },
    Failed {
        error: OperationError,
    },
    Interrupted {
        reason: String,
        side_effect_status: SideEffectStatus,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolAuthorizationOutcome {
    Allowed,
    Denied,
    ApprovalRequired,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ApprovalResolutionOutcome {
    Approved,
    Denied,
    Expired,
    Aborted,
    Steered,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event_type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RuntimeEventPayload {
    ThreadAttached {
        persistence_mode: PersistenceMode,
    },
    ThreadLoaded {
        entry_count: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leaf_id: Option<EntryId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        persisted_watermark: Option<EntryId>,
    },
    SystemPromptUpdated {
        version: u64,
        content_hash: String,
        entry_id: EntryId,
    },
    RunStarted {
        prompt_entry_id: EntryId,
    },
    StepStarted,
    MessageAppended {
        entry_id: EntryId,
        role: MessageRole,
    },
    SteerQueued,
    SteerApplied {
        entry_id: EntryId,
    },
    FollowUpQueued,
    FollowUpApplied {
        entry_id: EntryId,
    },
    ToolAuthorizationResolved {
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        decision: ToolAuthorizationOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        args_hash: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    ApprovalRequested {
        operation_id: OperationId,
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        schema_version: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        policy_version: String,
        approval_deadline: LogicalTime,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
    ApprovalResolved {
        operation_id: OperationId,
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        outcome: ApprovalResolutionOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    ApprovalResolutionRejected {
        operation_id: OperationId,
        call_id: ToolCallId,
        reason: String,
    },
    ToolCallCompleted {
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        is_error: bool,
        side_effect_status: SideEffectStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_code: Option<String>,
    },
    ModelRetryScheduled {
        failed_operation_id: OperationId,
        failed_attempt: u32,
        next_attempt: u32,
        retry_at: LogicalTime,
        failure_kind: ModelFailureKind,
    },
    RunSettled {
        outcome: RunOutcome,
    },
    CommitPersisted {
        checkpoint_id: CheckpointId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        persisted_watermark: Option<EntryId>,
    },
    PersistRetryScheduled {
        checkpoint_id: CheckpointId,
        failed_operation_id: OperationId,
        failed_attempt: u32,
        next_attempt: u32,
        retry_at: LogicalTime,
        failure_kind: StorageFailureKind,
    },
    ThreadClosed,
    ThreadSpawned {
        parent_thread_id: ThreadId,
        child_thread_id: ThreadId,
        mode: SpawnMode,
        persistence_mode: PersistenceMode,
    },
    WaitStarted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<ToolCallId>,
        mode: WaitMode,
        targets: Vec<ThreadId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline: Option<LogicalTime>,
    },
    WaitCompleted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<ToolCallId>,
        result: WaitResult,
    },
    SubagentCompleted {
        child_thread_id: ThreadId,
        child_status: ThreadStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        child_run_id: Option<RunId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outcome: Option<RunOutcome>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_text: Option<String>,
    },
    CompactionStarted {
        operation_id: OperationId,
        source_leaf_id: EntryId,
        context_hash: String,
        reason: CompactionReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline: Option<LogicalTime>,
    },
    CompactionCompleted {
        operation_id: OperationId,
        barrier_entry_id: EntryId,
        source_leaf_id: EntryId,
        context_hash: String,
        reason: CompactionReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_kept_entry_id: Option<EntryId>,
    },
    CompactionFailed {
        operation_id: OperationId,
        source_leaf_id: EntryId,
        context_hash: String,
        reason: CompactionReason,
        error: OperationError,
    },
    CompactionAborted {
        operation_id: OperationId,
        source_leaf_id: EntryId,
        context_hash: String,
        reason: CompactionReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        abort_reason: Option<String>,
    },
    OwnerFenced {
        message: String,
    },
    IgnoredOperationResult {
        operation_id: OperationId,
        operation_kind: OperationKind,
        result_incarnation: RuntimeIncarnation,
        reason: IgnoredResultReason,
    },
}

/// Authoritative state fact confirmed and emitted by `Runtime` during `step()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RuntimeEvent {
    pub runtime_incarnation: RuntimeIncarnation,
    pub logical_time: LogicalTime,
    pub durability: DurabilityClass,
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_id: Option<CommandId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    pub payload: RuntimeEventPayload,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct StepOutput {
    pub operations: Vec<Operation>,
    pub events: Vec<RuntimeEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_wakeup: Option<LogicalTime>,
}
