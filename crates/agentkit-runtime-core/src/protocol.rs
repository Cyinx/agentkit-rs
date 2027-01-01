use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::checkpoint::CheckpointCoverage;
use crate::collab::{SpawnMode, WaitMode, WaitResult};
use crate::compaction::{CompactionReason, CompactionSummary};
use crate::error::{CoreError, ModelFailureKind, OperationError, SideEffectStatus};
use crate::hash::{jcs_canonicalize_value, sha256_hex};
use crate::identity::{CallRef, ControlTarget, OpRef};
use crate::ids::{
    CommandId, EntryId, LogicalTime, OperationId, RunId, RuntimeIncarnation, StepId, ThreadId,
    ToolCallId,
};
use crate::types::{
    CanonicalMessage, ContentBlock, DurabilityClass, MessageRole, ModelResponse, SystemPrompt,
    ThreadStatus, ToolSpec, TranscriptEntry,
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

/// Daemon-owned completion notice for work that continued after its originating operation
/// returned. This command remains distinct from a user Prompt all the way to transcript
/// metadata, so a background result cannot be mistaken for user-authored input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct BackgroundNoticeCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub job_id: String,
    pub tool_name: String,
    pub state: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl BackgroundNoticeCommand {
    pub fn into_prompt(self) -> PromptCommand {
        let mut metadata = self.metadata;
        metadata.insert(
            "notification_type".to_string(),
            Value::String("background_tool_result".to_string()),
        );
        metadata.insert("job_id".to_string(), Value::String(self.job_id));
        metadata.insert("tool_name".to_string(), Value::String(self.tool_name));
        metadata.insert("state".to_string(), Value::String(self.state));
        PromptCommand {
            command_id: self.command_id,
            thread_id: self.thread_id,
            content: vec![ContentBlock::text(self.text)],
            metadata,
        }
    }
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

/// Starts a successor to the latest Run on a Thread without queuing a Prompt.
/// The Host verifies the predecessor's interruption and the user's authority to continue it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct ContinueRunCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    /// The exact Run confirmed by the caller, encoded as a canonical decimal string.
    #[serde(
        serialize_with = "crate::identity::serialize_run_id",
        deserialize_with = "crate::identity::deserialize_run_id"
    )]
    pub predecessor_run_id: RunId,
    /// Nonblank user input, preserved verbatim as a single text block.
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SteerCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    #[serde(deserialize_with = "deserialize_run_target")]
    pub target: ControlTarget,
    pub content: Vec<ContentBlock>,
}

impl SteerCommand {
    pub fn text(
        command_id: CommandId,
        thread_id: ThreadId,
        target: ControlTarget,
        text: impl Into<String>,
    ) -> Self {
        Self {
            command_id,
            thread_id,
            target,
            content: vec![ContentBlock::text(text)],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct FollowUpCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    #[serde(deserialize_with = "deserialize_run_target")]
    pub target: ControlTarget,
    pub content: Vec<ContentBlock>,
}

impl FollowUpCommand {
    pub fn text(
        command_id: CommandId,
        thread_id: ThreadId,
        target: ControlTarget,
        text: impl Into<String>,
    ) -> Self {
        Self {
            command_id,
            thread_id,
            target,
            content: vec![ContentBlock::text(text)],
        }
    }
}

fn deserialize_run_target<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<ControlTarget, D::Error> {
    let target = ControlTarget::deserialize(deserializer)?;
    if !target.is_run() {
        return Err(serde::de::Error::custom(
            "mid-run input requires a Run target",
        ));
    }
    Ok(target)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct AbortCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub target: ControlTarget,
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

/// Replaces the in-memory session surface (`RuntimeConfig::tools` and
/// `RuntimeConfig::default_system_prompt`) at a Host-chosen safe boundary.
///
/// `thread_id` is the session root thread used only for `RuntimeCommand` routing. The command
/// leaves every thread's transcript and pinned `SystemPrompt` untouched, and emits a durable
/// `SessionSurfaceUpdated` event so the Host can commit its summary and audit in the same frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct UpdateSessionSurfaceCommand {
    pub command_id: CommandId,
    pub thread_id: ThreadId,
    pub tools: Vec<ToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_system_prompt: Option<SystemPrompt>,
    pub signature: String,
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
    BackgroundNotice(BackgroundNoticeCommand),
    ContinueRun(ContinueRunCommand),
    Steer(SteerCommand),
    FollowUp(FollowUpCommand),
    Abort(AbortCommand),
    SetSystemPrompt(SetSystemPromptCommand),
    UpdateSessionSurface(UpdateSessionSurfaceCommand),
    ResolveApproval(ResolveApprovalCommand),
    CloseThread(CloseThreadCommand),
    Compact(CompactCommand),
    Wait(WaitCommand),
}

impl RuntimeCommand {
    /// The execution chosen by the caller, only for commands bound to existing work.
    pub fn control_target(&self) -> Option<&ControlTarget> {
        match self {
            Self::Abort(cmd) => Some(&cmd.target),
            Self::Steer(cmd) => Some(&cmd.target),
            Self::FollowUp(cmd) => Some(&cmd.target),
            Self::Prompt(_)
            | Self::BackgroundNotice(_)
            | Self::ContinueRun(_)
            | Self::SetSystemPrompt(_)
            | Self::UpdateSessionSurface(_)
            | Self::ResolveApproval(_)
            | Self::CloseThread(_)
            | Self::Compact(_)
            | Self::Wait(_) => None,
        }
    }

    pub fn command_id(&self) -> &CommandId {
        match self {
            Self::Prompt(c) => &c.command_id,
            Self::BackgroundNotice(c) => &c.command_id,
            Self::ContinueRun(c) => &c.command_id,
            Self::Steer(c) => &c.command_id,
            Self::FollowUp(c) => &c.command_id,
            Self::Abort(c) => &c.command_id,
            Self::SetSystemPrompt(c) => &c.command_id,
            Self::UpdateSessionSurface(c) => &c.command_id,
            Self::ResolveApproval(c) => &c.command_id,
            Self::CloseThread(c) => &c.command_id,
            Self::Compact(c) => &c.command_id,
            Self::Wait(c) => &c.command_id,
        }
    }

    pub fn thread_id(&self) -> &ThreadId {
        match self {
            Self::Prompt(c) => &c.thread_id,
            Self::BackgroundNotice(c) => &c.thread_id,
            Self::ContinueRun(c) => &c.thread_id,
            Self::Steer(c) => &c.thread_id,
            Self::FollowUp(c) => &c.thread_id,
            Self::Abort(c) => &c.thread_id,
            Self::SetSystemPrompt(c) => &c.thread_id,
            Self::UpdateSessionSurface(c) => &c.thread_id,
            Self::ResolveApproval(c) => &c.thread_id,
            Self::CloseThread(c) => &c.thread_id,
            Self::Compact(c) => &c.thread_id,
            Self::Wait(c) => &c.thread_id,
        }
    }

    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Prompt(_) => "prompt",
            Self::BackgroundNotice(_) => "background_notice",
            Self::ContinueRun(_) => "continue_run",
            Self::Steer(_) => "steer",
            Self::FollowUp(_) => "follow_up",
            Self::Abort(_) => "abort",
            Self::SetSystemPrompt(_) => "set_system_prompt",
            Self::UpdateSessionSurface(_) => "update_session_surface",
            Self::ResolveApproval(_) => "resolve_approval",
            Self::CloseThread(_) => "close_thread",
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

/// Whether a tool call can be shown to have started and whether a final execution receipt
/// was obtained. Command exit codes belong to the tool adapter and are never inferred here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CallDisposition {
    /// Proven not to have started (or no execution intent was ever issued).
    NotStarted,
    /// A final successful execution receipt returned.
    ReturnedOk,
    /// A final error execution receipt returned.
    ReturnedError,
    /// Execution started but ended without a final receipt (cancel/timeout/recovery).
    Interrupted,
}

/// Residual external side-effect uncertainty after a tool call settles, taken verbatim from
/// trusted `ToolEvidence` or derived conservatively when a receipt carries no evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RemainingEffect {
    /// No residual external effect (not started, trusted read-only/collaboration call, or
    /// proven settled without remaining effects).
    #[default]
    None,
    /// The call settled without evidence proving the absence of residual effects. Counted in
    /// `RunFacts::terminated` but not in `RunFacts::unknown`.
    Unverified,
    /// Side effects may remain and their outcome is uncertain (for example an interrupted or
    /// unconfirmed write). Counted in `RunFacts::unknown`.
    Unknown,
}

/// Trusted, pure-data side-effect metadata supplied by the Host tool adapter for one execution
/// receipt.
///
/// The Runtime never derives side-effect state from tool output text, tool names, exit codes,
/// or model statements. `remaining_effect` is authoritative on its own; legacy receipts without
/// evidence remain accepted and are classified conservatively.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub struct ToolEvidence {
    /// Trusted adapter/evidence source that produced the observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Stable adapter-owned identity for work that continues after the originating call returns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_id: Option<String>,
    /// Background job whose terminal notice was consumed by this tool call. The Host clears that
    /// job's pending notice in the same CommitFrame as this call's settlement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_background_job_id: Option<String>,
    /// Remaining external effect after this receipt, or `unknown` when the adapter cannot prove
    /// it fully settled.
    #[serde(default)]
    pub remaining_effect: RemainingEffect,
    /// Why the remaining effect is unverified or unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_reason: Option<String>,
}

impl ToolEvidence {
    /// Evidence reporting [`RemainingEffect::Unverified`] with no `source` and no `uncertainty_reason`.
    pub fn unverified() -> Self {
        Self {
            remaining_effect: RemainingEffect::Unverified,
            ..Self::default()
        }
    }

    /// Evidence whose remaining effect is explicitly unknown.
    pub fn unknown(reason: impl Into<String>) -> Self {
        Self {
            remaining_effect: RemainingEffect::Unknown,
            uncertainty_reason: Some(reason.into()),
            ..Self::default()
        }
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    pub fn with_remote_id(mut self, remote_id: impl Into<String>) -> Self {
        self.remote_id = Some(remote_id.into());
        self
    }

    pub fn with_consumed_background_job(mut self, job_id: impl Into<String>) -> Self {
        self.consumed_background_job_id = Some(job_id.into());
        self
    }

    pub fn with_remaining_effect(mut self, remaining_effect: RemainingEffect) -> Self {
        self.remaining_effect = remaining_effect;
        self
    }

    pub fn with_uncertainty_reason(mut self, reason: impl Into<String>) -> Self {
        self.uncertainty_reason = Some(reason.into());
        self
    }
}

/// First-settlement execution fact for one tool call.
///
/// Emitted once together with the matching `ToolCallCompleted` event, including facts for
/// synthetic terminal outcomes produced by cancellation, timeout, shutdown, or recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CallFact {
    /// Stable identity of the original tool call.
    pub call: CallRef,
    /// Operation identity of the actual `RunTool` execution intent, when one was issued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<OpRef>,
    pub disposition: CallDisposition,
    /// Trusted adapter/evidence source that produced the evidence, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_background_job_id: Option<String>,
    /// Remaining external effect after this first settlement.
    #[serde(default)]
    pub remaining_effect: RemainingEffect,
    /// Explanation of why the remaining effect is unverified or unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_reason: Option<String>,
}

/// Bounded, fixed-width per-Run summary of first-settled tool-call facts.
///
/// `terminated` counts every finalized tool call; `unknown` counts calls whose remaining
/// effect is unknown; `not_executed` counts calls proven not to have started. Counters
/// saturate at `u32::MAX` and set `overflowed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RunFacts {
    #[serde(default)]
    pub terminated: u32,
    #[serde(default)]
    pub unknown: u32,
    #[serde(default)]
    pub not_executed: u32,
    #[serde(default)]
    pub overflowed: bool,
    #[serde(default = "default_run_facts_coverage")]
    pub coverage: CheckpointCoverage,
}

fn default_run_facts_coverage() -> CheckpointCoverage {
    CheckpointCoverage::Complete
}

impl Default for RunFacts {
    fn default() -> Self {
        Self::complete()
    }
}

fn saturating_add_counter(counter: &mut u32, overflowed: &mut bool, amount: u32) {
    if amount == 0 {
        return;
    }
    match counter.checked_add(amount) {
        Some(next) => *counter = next,
        None => {
            *counter = u32::MAX;
            *overflowed = true;
        }
    }
}

impl RunFacts {
    /// Empty facts with complete coverage for a newly started Run.
    pub const fn complete() -> Self {
        Self {
            terminated: 0,
            unknown: 0,
            not_executed: 0,
            overflowed: false,
            coverage: CheckpointCoverage::Complete,
        }
    }

    /// Empty facts that explicitly state no complete history summary exists (v2 legacy data).
    pub const fn legacy_partial() -> Self {
        Self {
            terminated: 0,
            unknown: 0,
            not_executed: 0,
            overflowed: false,
            coverage: CheckpointCoverage::LegacyPartial,
        }
    }

    /// Counts one first-settlement call fact. Calling it for the same call more than once would
    /// double count, so callers must rely on the batch's first-settlement guarantee.
    pub fn record_call_fact(&mut self, fact: &CallFact) {
        saturating_add_counter(&mut self.terminated, &mut self.overflowed, 1);
        if fact.remaining_effect == RemainingEffect::Unknown {
            saturating_add_counter(&mut self.unknown, &mut self.overflowed, 1);
        }
        if fact.disposition == CallDisposition::NotStarted {
            saturating_add_counter(&mut self.not_executed, &mut self.overflowed, 1);
        }
    }

    /// Merges another bounded summary using saturating counters and legacy-preserving coverage.
    pub fn merge(&mut self, other: &RunFacts) {
        saturating_add_counter(&mut self.terminated, &mut self.overflowed, other.terminated);
        saturating_add_counter(&mut self.unknown, &mut self.overflowed, other.unknown);
        saturating_add_counter(
            &mut self.not_executed,
            &mut self.overflowed,
            other.not_executed,
        );
        self.overflowed |= other.overflowed;
        if other.coverage == CheckpointCoverage::LegacyPartial {
            self.coverage = CheckpointCoverage::LegacyPartial;
        }
    }
}

/// Cumulative RunFacts snapshot for one Run touched during a step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RunFactUpdate {
    pub thread_id: ThreadId,
    pub run_id: RunId,
    /// `true` when this step emitted the Run's terminal `RunSettled`.
    pub terminal: bool,
    pub facts: RunFacts,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolOperationResult {
    #[serde(with = "snake_case_result")]
    pub outcome: Result<Value, OperationError>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<ToolEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<BackgroundExecution>,
}

/// Receipt for work that was accepted by a tool adapter and will settle through a separate
/// daemon-owned background notice. This is metadata about the already-started job, not a second
/// `RunTool` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct BackgroundExecution {
    pub job_id: String,
    pub tool_name: String,
}

impl ToolOperationResult {
    pub fn with_evidence(mut self, evidence: ToolEvidence) -> Self {
        self.evidence = Some(evidence);
        self
    }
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
}

impl OperationResultPayload {
    pub const fn kind(&self) -> OperationKind {
        match self {
            Self::RunModel(_) => OperationKind::RunModel,
            Self::AuthorizeTool(_) => OperationKind::AuthorizeTool,
            Self::RunTool(_) => OperationKind::RunTool,
            Self::Compaction(_) => OperationKind::CompactContext,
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
                evidence: None,
                background: None,
            }),
        }
    }

    /// Compatible tool success receipt carrying trusted, pure-data evidence from the adapter.
    #[allow(clippy::too_many_arguments)]
    pub fn tool_ok_with_evidence(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        output: Value,
        evidence: ToolEvidence,
    ) -> Self {
        Self::tool_ok(
            runtime_incarnation,
            operation_id,
            thread_id,
            run_id,
            step_id,
            call_id,
            output,
        )
        .with_tool_evidence(evidence)
    }

    /// Explicit pre-start write-pause interception receipt. The Runtime requires a matching
    /// same-step `never_started` proof and then blocks the remaining batch's writes.
    #[allow(clippy::too_many_arguments)]
    pub fn write_paused(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        message: impl Into<String>,
    ) -> Self {
        Self::tool_err(
            runtime_incarnation,
            operation_id,
            thread_id,
            run_id,
            step_id,
            call_id,
            OperationError::write_paused(message),
        )
    }

    /// Explicit pre-start interception receipt; the Runtime requires a matching same-step
    /// `never_started` proof before classifying it as `NotStarted`.
    #[allow(clippy::too_many_arguments)]
    pub fn tool_not_started(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        message: impl Into<String>,
    ) -> Self {
        Self::tool_err(
            runtime_incarnation,
            operation_id,
            thread_id,
            run_id,
            step_id,
            call_id,
            OperationError::tool_not_started(message),
        )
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
                evidence: None,
                background: None,
            }),
        }
    }

    /// Compatible tool error receipt carrying trusted, pure-data evidence for partial effects.
    #[allow(clippy::too_many_arguments)]
    pub fn tool_err_with_evidence(
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_id: ToolCallId,
        error: OperationError,
        evidence: ToolEvidence,
    ) -> Self {
        Self::tool_err(
            runtime_incarnation,
            operation_id,
            thread_id,
            run_id,
            step_id,
            call_id,
            error,
        )
        .with_tool_evidence(evidence)
    }

    /// Attaches trusted tool evidence to a `RunTool` receipt; no-op for other result kinds.
    pub fn with_tool_evidence(mut self, evidence: ToolEvidence) -> Self {
        if let OperationResultPayload::RunTool(result) = &mut self.payload {
            result.evidence = Some(evidence);
        }
        self
    }

    pub fn with_background(mut self, background: BackgroundExecution) -> Self {
        if let OperationResultPayload::RunTool(result) = &mut self.payload {
            result.background = Some(background);
        }
        self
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

/// The transition that actually aborted a Run, independent of the reason text or step mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RunAbortOrigin {
    /// An admitted [`RuntimeCommand::Abort`] stopped this Run.
    Command,
    /// Finalization stopped this still-unfinished Run after processing buffered inputs.
    Finalization,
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
    SystemPromptUpdated {
        version: u64,
        content_hash: String,
        entry_id: EntryId,
    },
    SessionSurfaceUpdated {
        signature: String,
        tool_count: usize,
    },
    RunStarted {
        prompt_entry_id: EntryId,
        /// The predecessor Run explicitly continued by this Run, when it started via
        /// [`RuntimeCommand::ContinueRun`]. Absent for ordinary Prompts and legacy records.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            serialize_with = "crate::identity::serialize_optional_run_id",
            deserialize_with = "crate::identity::present_run_id"
        )]
        continued_from: Option<RunId>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_ref: Option<CallRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        op_ref: Option<OpRef>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_ref: Option<CallRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        op_ref: Option<OpRef>,
    },
    ApprovalResolved {
        operation_id: OperationId,
        call_index: usize,
        call_id: ToolCallId,
        tool_name: String,
        outcome: ApprovalResolutionOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_ref: Option<CallRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        op_ref: Option<OpRef>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_ref: Option<CallRef>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        op_ref: Option<OpRef>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        run_facts: Option<RunFacts>,
        /// Present only for a Run aborted by an explicit Abort command or by finalization.
        /// Absent for legacy records, other outcomes or causes, and unstarted queued Prompts.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        abort_origin: Option<RunAbortOrigin>,
    },
    ThreadClosed,
    ThreadSpawned {
        parent_thread_id: ThreadId,
        child_thread_id: ThreadId,
        mode: SpawnMode,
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

/// Final outcome for exactly one command drained by `Runtime::step`.
///
/// Every command accepted by `Runtime::ingest_command` produces exactly one outcome, in the
/// deterministic order in which `step()` evaluated it. `Rejected` means the command changed
/// no `Thread` state (for example, an `Abort` evaluated earlier in the same step already
/// ended the Run a `Steer` was aiming at).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CommandOutcome {
    Admitted {
        command_id: CommandId,
        thread_id: ThreadId,
    },
    Rejected {
        command_id: CommandId,
        error: CoreError,
    },
}

impl CommandOutcome {
    pub fn command_id(&self) -> &CommandId {
        match self {
            Self::Admitted { command_id, .. } | Self::Rejected { command_id, .. } => command_id,
        }
    }
}

/// Immutable identity record for a `Thread` created inside `step()` (currently only a child
/// spawned by the built-in `spawn_agent` tool). Root threads are attached outside `step()`
/// through [`crate::Runtime::attach_thread`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadHeader {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    /// `(parent_thread_id, fork_leaf_id)` when the thread was created by `spawn_agent(Fork)`;
    /// `fork_leaf_id` is the parent entry the fork was cut at: the last copied entry when
    /// the copied prefix is non-empty, otherwise the parent entry just before the
    /// assistant message that issued the fork. `None` for Fresh threads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<(ThreadId, EntryId)>,
    /// `0` for root threads; `parent.depth + 1` for children.
    pub depth: u32,
    pub created_at: LogicalTime,
}

impl From<&crate::types::ThreadView> for ThreadHeader {
    fn from(view: &crate::types::ThreadView) -> Self {
        Self {
            thread_id: view.thread_id.clone(),
            parent_thread_id: view.parent_thread_id.clone(),
            forked_from: view.forked_from.clone(),
            depth: view.depth,
            created_at: view.created_at,
        }
    }
}

/// One `TranscriptEntry` appended to a `Thread` during `step()`, in append order.
///
/// Entries copied into a `spawn_agent(Fork)` child keep their parent `entry_id` values, so
/// `(thread_id, entry_id)` is the unique key and `entry_id` alone is not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadEntryDelta {
    pub thread_id: ThreadId,
    pub entry: TranscriptEntry,
}

/// Explicit per-step handoff returned by `Runtime::step`.
///
/// `state_changed` summarizes whether any durable `Runtime` field moved during the step: it
/// is `true` whenever the step admits a command, creates a `Thread`, appends an entry, emits
/// a non-empty `operations` list, emits a non-`Diagnostic` event, or mutates any phase,
/// deadline, counter, or queue. Steps that only ignored stale or late results report `false`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct StepOutput {
    pub state_changed: bool,
    pub command_outcomes: Vec<CommandOutcome>,
    pub new_threads: Vec<ThreadHeader>,
    pub new_entries: Vec<ThreadEntryDelta>,
    pub operations: Vec<Operation>,
    pub events: Vec<RuntimeEvent>,
    /// First-settlement execution facts for tool calls finalized during this step, paired with
    /// their `ToolCallCompleted` events. Empty for legacy outputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub call_facts: Vec<CallFact>,
    /// Cumulative bounded Run summaries for every Run touched during this step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_fact_updates: Vec<RunFactUpdate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_wakeup: Option<LogicalTime>,
}
