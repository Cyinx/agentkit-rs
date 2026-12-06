use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ids::{EntryId, LogicalTime, OperationId, RunId, StepId, ThreadId, ToolCallId};
use crate::protocol::{PromptCommand, RunOutcome};
use crate::types::{
    CanonicalMessage, ContentBlock, MessageRole, PersistenceMode, SystemPrompt, ThreadStatus,
    ToolSpec, TranscriptEntry, TranscriptEntryKind,
};

pub const DEFAULT_MAX_DEPTH: usize = 3;
pub const DEFAULT_MAX_CHILDREN_PER_PARENT: usize = 8;
pub const TOOL_SPAWN_AGENT: &str = "spawn_agent";
pub const TOOL_WAIT_AGENTS: &str = "wait_agents";
pub const TOOL_CLOSE_AGENT: &str = "close_agent";
pub const SPAWN_APPROVAL_POLICY_VERSION: &str = "core.collab.spawn_v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SpawnMode {
    #[default]
    Fresh,
    Fork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WaitMode {
    #[default]
    All,
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WaitOutcomeStatus {
    Completed,
    TimedOut,
    InterruptedBySteer,
    Aborted,
    Recovered,
}

/// Typed arguments accepted by the core-intercepted `spawn_agent` built-in collaboration tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SpawnAgentArgs {
    #[serde(default)]
    pub mode: SpawnMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistence_mode: Option<PersistenceMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppress_parent_notify: Option<bool>,
}

/// Typed arguments accepted by the core-intercepted `wait_agents` built-in collaboration tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct WaitAgentsArgs {
    pub targets: Vec<ThreadId>,
    #[serde(default)]
    pub mode: WaitMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Typed arguments accepted by the core-intercepted `close_agent` built-in collaboration tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct CloseAgentArgs {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Snapshot of a single awaited descendant `Thread` returned inside `WaitResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WaitTargetSnapshot {
    pub thread_id: ThreadId,
    pub status: ThreadStatus,
    pub ready: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_outcome: Option<RunOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
}

/// Authoritative settlement payload for `wait_agents` and `RuntimeCommand::Wait`,
/// strictly preserving deduplicated caller target order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WaitResult {
    pub mode: WaitMode,
    pub status: WaitOutcomeStatus,
    pub timed_out: bool,
    pub targets: Vec<ThreadId>,
    pub completed_targets: Vec<ThreadId>,
    pub snapshots: Vec<WaitTargetSnapshot>,
}

/// Read-only projection of an active wait on a `WaitingAgents` thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WaitView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<ToolCallId>,
    pub mode: WaitMode,
    pub targets: Vec<ThreadId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline: Option<LogicalTime>,
}

/// Background child completion notice queued on a parent `Thread` (persisted across
/// `Idle`, `WaitingInput`, `Errored`, and `Compacting` until delivered before the next `RunModel`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ChildNotice {
    pub child_thread_id: ThreadId,
    pub child_status: ThreadStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<RunOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_text: Option<String>,
    pub completed_at: LogicalTime,
}

impl ChildNotice {
    /// Converts this queued notice into a canonical `User`-role notification message so it can
    /// be appended safely to the parent's transcript without violating tool-call pairing invariants.
    pub(crate) fn to_canonical_message(&self) -> CanonicalMessage {
        let mut extra = BTreeMap::new();
        extra.insert(
            "notification_type".to_string(),
            Value::String("subagent_completed".to_string()),
        );
        extra.insert(
            "child_thread_id".to_string(),
            Value::String(self.child_thread_id.as_str().to_string()),
        );
        if let Ok(status_val) = serde_json::to_value(self.child_status) {
            extra.insert("child_status".to_string(), status_val);
        }
        if let Some(run_id) = self.run_id {
            extra.insert("child_run_id".to_string(), json!(run_id.0));
        }
        if let Some(outcome) = &self.outcome
            && let Ok(outcome_val) = serde_json::to_value(outcome)
        {
            extra.insert("outcome".to_string(), outcome_val);
        }
        extra.insert(
            "completed_at".to_string(),
            json!(self.completed_at.as_millis()),
        );

        let summary = match &self.final_text {
            Some(text) if !text.is_empty() => format!(
                "[subagent_completed] thread={} status={:?}: {}",
                self.child_thread_id, self.child_status, text
            ),
            _ => format!(
                "[subagent_completed] thread={} status={:?}",
                self.child_thread_id, self.child_status
            ),
        };

        CanonicalMessage {
            role: MessageRole::User,
            content: vec![ContentBlock::text(summary)],
            provider_metadata: BTreeMap::new(),
            extra,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuiltInCollabKind {
    SpawnAgent,
    WaitAgents,
    CloseAgent,
}

pub(crate) fn classify_builtin_collab_tool(name: &str) -> Option<BuiltInCollabKind> {
    match name {
        TOOL_SPAWN_AGENT => Some(BuiltInCollabKind::SpawnAgent),
        TOOL_WAIT_AGENTS => Some(BuiltInCollabKind::WaitAgents),
        TOOL_CLOSE_AGENT => Some(BuiltInCollabKind::CloseAgent),
        _ => None,
    }
}

/// Builds the effective `ToolSpec` list exposed in `RunModelOperation.tools`.
/// When `enable_collab_tools == true`, built-in `spawn_agent`, `wait_agents`, and `close_agent`
/// are always included with `sequential = true` and `interrupts_run = false`.
pub(crate) fn effective_model_tools(
    user_tools: &[ToolSpec],
    enable_collab_tools: bool,
) -> Vec<ToolSpec> {
    if !enable_collab_tools {
        return user_tools
            .iter()
            .filter(|t| classify_builtin_collab_tool(&t.name).is_none())
            .cloned()
            .collect();
    }

    let mut tools: Vec<ToolSpec> = Vec::with_capacity(user_tools.len() + 3);
    let mut has_spawn = false;
    let mut has_wait = false;
    let mut has_close = false;

    for spec in user_tools {
        match classify_builtin_collab_tool(&spec.name) {
            Some(BuiltInCollabKind::SpawnAgent) => {
                has_spawn = true;
                let mut normalized = spec.clone();
                normalized.read_only = false;
                normalized.sequential = true;
                normalized.interrupts_run = false;
                tools.push(normalized);
            }
            Some(BuiltInCollabKind::WaitAgents) => {
                has_wait = true;
                let mut normalized = spec.clone();
                normalized.read_only = true;
                normalized.sequential = true;
                normalized.interrupts_run = false;
                tools.push(normalized);
            }
            Some(BuiltInCollabKind::CloseAgent) => {
                has_close = true;
                let mut normalized = spec.clone();
                normalized.read_only = false;
                normalized.sequential = true;
                normalized.interrupts_run = false;
                tools.push(normalized);
            }
            None => tools.push(spec.clone()),
        }
    }

    if !has_spawn {
        let mut metadata = BTreeMap::new();
        metadata.insert("builtin_collab".to_string(), Value::Bool(true));
        tools.push(ToolSpec {
            name: TOOL_SPAWN_AGENT.to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata,
        });
    }
    if !has_wait {
        let mut metadata = BTreeMap::new();
        metadata.insert("builtin_collab".to_string(), Value::Bool(true));
        tools.push(ToolSpec {
            name: TOOL_WAIT_AGENTS.to_string(),
            read_only: true,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata,
        });
    }
    if !has_close {
        let mut metadata = BTreeMap::new();
        metadata.insert("builtin_collab".to_string(), Value::Bool(true));
        tools.push(ToolSpec {
            name: TOOL_CLOSE_AGENT.to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata,
        });
    }

    tools
}

/// Single authoritative predicate defining which `ThreadStatus` values may wake a `WaitingAgents`
/// waiter: ONLY `Idle`, `WaitingInput`, `Errored`, and `Closed`.
/// `WaitingApproval`, `Running` (including `AwaitingSlot`), `PendingCreate`, `Loading`,
/// `WaitingAgents`, `Compacting`, `Closing`, and `OrphanCleanupPending` MUST NOT wake waiters.
pub(crate) const fn is_wakeable_for_wait(status: ThreadStatus) -> bool {
    matches!(
        status,
        ThreadStatus::Idle
            | ThreadStatus::WaitingInput
            | ThreadStatus::Errored
            | ThreadStatus::Closed
    )
}

/// Tracks an in-flight durable `CreateThread` or `ForkThread` operation on a child thread in
/// `ThreadStatus::PendingCreate`.
#[derive(Debug, Clone)]
pub(crate) struct PendingCreateState {
    pub(crate) operation_id: OperationId,
    pub(crate) parent_thread_id: ThreadId,
    pub(crate) parent_run_id: RunId,
    pub(crate) parent_step_id: StepId,
    pub(crate) parent_call_id: ToolCallId,
    pub(crate) spawn_mode: SpawnMode,
    pub(crate) seed_entries: Vec<TranscriptEntry>,
    pub(crate) seed_system_prompt: Option<SystemPrompt>,
    pub(crate) opening_task: Option<String>,
    pub(crate) queued_prompt: Option<PromptCommand>,
}

/// Tracks the cleanup lifecycle of a Durable child `Thread` in `ThreadStatus::OrphanCleanupPending`
/// after its parent (or itself) closed while `CreateThread` / `ForkThread` was still in flight.
#[derive(Debug, Clone)]
pub(crate) enum OrphanCleanupPhase {
    /// Durable `CreateThread` or `ForkThread` is still in flight; `(RuntimeIncarnation, OperationId)`
    /// remains active in `Runtime::issued_ops` so even a cross-tick success triggers `DeleteThread`.
    AwaitingCreateCompletion { create_op_id: OperationId },
    /// Creation succeeded after close; `Operation::DeleteThread` is in flight awaiting completion.
    AwaitingDeleteCompletion {
        delete_op_id: OperationId,
        failed_attempts: u32,
    },
    /// Transient `DeleteThread` failure waiting for deterministic backoff before bounded retry.
    RetryDeleteWait {
        failed_attempts: u32,
        retry_at: LogicalTime,
    },
    /// Retry backoff expired; Phase 5 will emit the next `Operation::DeleteThread`.
    PendingDeleteDispatch { failed_attempts: u32 },
}

#[derive(Debug, Clone)]
pub(crate) enum WaitSource {
    ToolCall {
        call_index: usize,
        call_id: ToolCallId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: crate::ids::CommandId,
    },
    Command {
        command_id: crate::ids::CommandId,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveWait {
    pub(crate) source: WaitSource,
    pub(crate) targets: Vec<ThreadId>,
    pub(crate) mode: WaitMode,
    pub(crate) deadline: Option<LogicalTime>,
}

impl ActiveWait {
    pub(crate) fn to_view(&self) -> WaitView {
        let call_id = match &self.source {
            WaitSource::ToolCall { call_id, .. } => Some(call_id.clone()),
            WaitSource::Command { .. } => None,
        };
        WaitView {
            call_id,
            mode: self.mode,
            targets: self.targets.clone(),
            deadline: self.deadline,
        }
    }
}

/// Extracts the maximal prefix of `transcript` that contains ONLY complete atomic assistant+tool
/// groups (never dangling an unpaired `ToolUse` call, never including the in-progress assistant
/// message of `active_batch_assistant_entry_id`, and never including trailing unclosed WAL entries).
pub(crate) fn extract_safe_fork_seed(
    transcript: &[TranscriptEntry],
    active_batch_assistant_entry_id: Option<EntryId>,
) -> Vec<TranscriptEntry> {
    let candidate_len = match active_batch_assistant_entry_id {
        Some(stop_id) => transcript
            .iter()
            .position(|e| e.entry_id >= stop_id)
            .unwrap_or(transcript.len()),
        None => transcript.len(),
    };
    let slice = &transcript[..candidate_len];

    let mut open_tool_calls: Vec<ToolCallId> = Vec::new();
    let mut safe_prefix_len: usize = 0;

    for (idx, entry) in slice.iter().enumerate() {
        match &entry.kind {
            TranscriptEntryKind::SystemPrompt { .. } | TranscriptEntryKind::Compaction { .. } => {
                if open_tool_calls.is_empty() {
                    safe_prefix_len = idx + 1;
                }
            }
            TranscriptEntryKind::Message { message } => match message.role {
                MessageRole::Assistant => {
                    let mut calls = Vec::new();
                    for block in &message.content {
                        if let ContentBlock::ToolUse { call_id, .. } = block {
                            calls.push(call_id.clone());
                        }
                    }
                    if calls.is_empty() {
                        if open_tool_calls.is_empty() {
                            safe_prefix_len = idx + 1;
                        }
                    } else {
                        open_tool_calls.extend(calls);
                    }
                }
                MessageRole::Tool => {
                    for block in &message.content {
                        if let ContentBlock::ToolResult { call_id, .. } = block
                            && let Some(pos) = open_tool_calls.iter().position(|id| id == call_id)
                        {
                            open_tool_calls.remove(pos);
                        }
                    }
                    if open_tool_calls.is_empty() {
                        safe_prefix_len = idx + 1;
                    }
                }
                MessageRole::User | MessageRole::System => {
                    if open_tool_calls.is_empty() {
                        safe_prefix_len = idx + 1;
                    }
                }
            },
            TranscriptEntryKind::ToolStarted { .. }
            | TranscriptEntryKind::ApprovalRequested { .. }
            | TranscriptEntryKind::ApprovalResolved { .. } => {
                // WAL metadata inside a tool batch does not advance the safe prefix by itself;
                // it is captured once the matching closing ToolResult messages finish the group.
            }
        }
    }

    slice[..safe_prefix_len].to_vec()
}

/// Extracts concatenated text from the most recent `Assistant` message belonging to `run_id`
/// (returning `None` if `run_id` is `None` or no assistant text message was recorded for that run).
pub(crate) fn extract_final_assistant_text(
    transcript: &[TranscriptEntry],
    run_id: Option<RunId>,
) -> Option<String> {
    let target_run_id = run_id?;
    for entry in transcript.iter().rev() {
        if entry.run_id != Some(target_run_id) {
            continue;
        }
        if let TranscriptEntryKind::Message { message } = &entry.kind
            && message.role == MessageRole::Assistant
        {
            let mut text_parts = Vec::new();
            for block in &message.content {
                if let ContentBlock::Text { text, .. } = block {
                    text_parts.push(text.as_str());
                }
            }
            if !text_parts.is_empty() {
                return Some(text_parts.join(""));
            }
        }
    }
    None
}
