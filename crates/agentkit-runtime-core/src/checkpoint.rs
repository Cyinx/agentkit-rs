//! Serializable checkpoint DTOs and schema-versioned validation for `Runtime` checkpointing
//! and crash recovery.
//!
//! [`CoreCheckpoint`] never inlines [`crate::TranscriptEntry`] bodies: each
//! [`ThreadCheckpoint`] records only the identity of its active window
//! (`active_from_entry_id`, `leaf_id`), so serializing a checkpoint stays `O(1)` in transcript
//! length. [`crate::Runtime::recover`] receives the window entries separately.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::collab::{ChildNotice, WaitMode};
use crate::compaction::CompactionReason;
use crate::error::{CoreError, SideEffectStatus};
use crate::ids::{
    CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, SessionId,
    StepId, ThreadId, ToolCallId,
};
use crate::protocol::{ApprovalRejectionAction, PromptCommand, RunFacts, RunOutcome};
use crate::types::{ContentBlock, RunPhase, SystemPrompt, ThreadStatus, validate_thread_id};

/// Explicit v2 checkpoint schema version; the production write path stays on v2 for
/// existing hosts until a compatible host enables v3 writes.
pub const SCHEMA_VERSION_V2: u32 = 2;

/// Current production checkpoint schema version (v2); alias of [`SCHEMA_VERSION_V2`].
pub const SCHEMA_VERSION: u32 = SCHEMA_VERSION_V2;

/// Explicit v3 checkpoint schema version readable through the compatibility reader.
pub const SCHEMA_VERSION_V3: u32 = 3;

/// Policy deciding what happens to still-valid pending approvals during
/// [`crate::Runtime::recover`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RecoveryPolicy {
    /// Keep quiescent `WaitingApproval` pauses whose `approval_deadline` has not passed.
    #[default]
    PreserveValidApprovals,
    /// Settle every pending approval as `approval_expired` instead of preserving it.
    ExpireApprovals,
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExecutionModeCheckpoint {
    Sequential,
    Shared,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct FrozenApprovalCheckpoint {
    pub canonical_arguments: Value,
    pub args_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_scope: Option<String>,
    pub policy_version: String,
    pub approval_deadline: LogicalTime,
    #[serde(default)]
    pub on_reject: ApprovalRejectionAction,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ToolCallItemStateCheckpoint {
    Pending,
    Authorizing {
        operation_id: OperationId,
    },
    PendingApprovalRequest {
        spec: FrozenApprovalCheckpoint,
    },
    AwaitingApproval {
        operation_id: OperationId,
        spec: FrozenApprovalCheckpoint,
    },
    ReadyToRun {
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_scope: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_version: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        metadata: BTreeMap<String, Value>,
    },
    Running {
        operation_id: OperationId,
        canonical_arguments: Value,
        args_hash: String,
    },
    PendingCollab {
        canonical_arguments: Value,
        args_hash: String,
    },
    ApprovedCollab {
        canonical_arguments: Value,
        args_hash: String,
    },
    WaitingAgents,
    Completed {
        content: Value,
        is_error: bool,
        side_effect_status: SideEffectStatus,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_code: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        event_emitted: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolCallItemCheckpoint {
    pub call_index: usize,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub raw_arguments: Value,
    pub read_only: bool,
    pub interrupts_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    pub state: ToolCallItemStateCheckpoint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolBatchCheckpoint {
    pub mode: BatchExecutionModeCheckpoint,
    pub items: Vec<ToolCallItemCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted_by_tool: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_entry_id: Option<EntryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct QueuedUserInputCheckpoint {
    pub command_id: CommandId,
    pub content: Vec<ContentBlock>,
}

/// Checkpoint form of a run's wall-clock timeout. It mirrors the live state exactly, so a
/// checkpoint is a pure function of the `Runtime` state: an active timeout is recorded as its
/// absolute deadline, never as a duration measured at checkpoint time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum RunTimeoutCheckpoint {
    #[default]
    None,
    Active {
        deadline: LogicalTime,
    },
    Paused {
        remaining_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActiveRunCheckpoint {
    pub run_id: RunId,
    pub step_id: StepId,
    pub trigger_command_id: CommandId,
    pub phase: RunPhase,
    pub attempt: u32,
    #[serde(default)]
    pub overflow_compactions: u32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_in_flight_model: bool,
    #[serde(default)]
    pub run_timeout: RunTimeoutCheckpoint,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_batch: Option<ToolBatchCheckpoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_steers: Vec<QueuedUserInputCheckpoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_follow_ups: Vec<QueuedUserInputCheckpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum WaitSourceCheckpoint {
    ToolCall {
        call_index: usize,
        call_id: ToolCallId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: CommandId,
    },
    Command {
        command_id: CommandId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActiveWaitCheckpoint {
    pub source: WaitSourceCheckpoint,
    pub targets: Vec<ThreadId>,
    pub mode: WaitMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline: Option<LogicalTime>,
    /// Monotonic identity of a standalone Wait; absent in legacy checkpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<OperationId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActiveCompactionCheckpoint {
    pub operation_id: OperationId,
    pub source_leaf_id: EntryId,
    pub context_hash: String,
    pub reason: CompactionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_command_id: Option<CommandId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended_run: Option<ActiveRunCheckpoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued_prompts: Vec<PromptCommand>,
    pub return_status_on_idle: ThreadStatus,
}

/// Per-`Thread` slice of a [`CoreCheckpoint`]: identity, lifecycle, and in-flight work, with
/// transcript bodies replaced by the `active_from_entry_id` .. `leaf_id` window bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadCheckpoint {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    /// `(parent_thread_id, fork_leaf_id)` for a `spawn_agent(Fork)` child; see
    /// [`ThreadHeader::forked_from`](crate::ThreadHeader).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<(ThreadId, EntryId)>,
    pub depth: u32,
    pub created_at: LogicalTime,
    /// First entry of the active context window; `None` means the window starts at the first
    /// entry (or the transcript is empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_from_entry_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_system_prompt: Option<SystemPrompt>,
    pub status: ThreadStatus,
    #[serde(default, skip_serializing_if = "is_false")]
    pub suppress_parent_notify: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_outcome: Option<RunOutcome>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_child_notices: Vec<ChildNotice>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued_prompts: Vec<PromptCommand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run: Option<ActiveRunCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_wait: Option<ActiveWaitCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_compaction: Option<ActiveCompactionCheckpoint>,
}

impl ThreadCheckpoint {
    /// Whether this checkpoint has an active Run, wait, Compaction (including a suspended Run
    /// or its queue), or queued Prompt. Matches [`crate::ThreadSummary::has_pending_work`]
    /// without recovering the Runtime; pending child notices are not work.
    pub fn has_pending_work(&self) -> bool {
        crate::types::thread_has_pending_work(
            self.active_run.as_ref(),
            self.active_wait.as_ref(),
            self.active_compaction.as_ref(),
            self.queued_prompts.len(),
        )
    }

    /// Builds an empty, idle root-thread checkpoint; fill the remaining fields for richer
    /// fixtures.
    pub fn new(thread_id: ThreadId, status: ThreadStatus) -> Self {
        Self {
            thread_id,
            parent_thread_id: None,
            forked_from: None,
            depth: 0,
            created_at: LogicalTime::from_millis(0),
            active_from_entry_id: None,
            leaf_id: None,
            pinned_system_prompt: None,
            status,
            suppress_parent_notify: false,
            last_run_id: None,
            last_run_outcome: None,
            pending_child_notices: Vec::new(),
            queued_prompts: Vec::new(),
            active_run: None,
            active_wait: None,
            active_compaction: None,
        }
    }
}

/// `O(1)`-in-transcript-length checkpoint of every durable `Runtime` field, produced by
/// [`crate::Runtime::checkpoint`] and consumed by [`crate::Runtime::recover`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CoreCheckpoint {
    pub schema_version: u32,
    pub session_id: SessionId,
    pub runtime_incarnation: RuntimeIncarnation,
    pub last_logical_time: LogicalTime,
    pub counters: IdCounters,
    pub known_thread_ids: BTreeSet<ThreadId>,
    /// FIFO of main runs waiting for a main slot. Informational: [`crate::Runtime::recover`]
    /// starts from empty queues and re-grants slots in the next step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub main_slot_queue: Vec<ThreadId>,
    /// FIFO of sub runs waiting for a sub slot; informational like `main_slot_queue`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sub_slot_queue: Vec<ThreadId>,
    pub threads: Vec<ThreadCheckpoint>,
}

impl CoreCheckpoint {
    /// Parses a JSON string into a validated `CoreCheckpoint`, checking `schema_version`
    /// before attempting field deserialization so newer schema versions always surface
    /// `CoreError::UnsupportedSchemaVersion` rather than degrading or returning generic parse
    /// errors.
    pub fn from_json_str(raw: &str) -> Result<Self, CoreError> {
        let value: Value =
            serde_json::from_str(raw).map_err(|err| CoreError::CorruptedCheckpoint {
                message: format!("invalid checkpoint JSON: {err}"),
            })?;
        Self::from_json_value(value)
    }

    /// Parses a `serde_json::Value` into a validated `CoreCheckpoint` with explicit
    /// `schema_version` gating and structural graph validation.
    pub fn from_json_value(value: Value) -> Result<Self, CoreError> {
        let Some(obj) = value.as_object() else {
            return Err(CoreError::CorruptedCheckpoint {
                message: "checkpoint JSON must be an object".to_string(),
            });
        };
        let Some(version_val) = obj.get("schema_version") else {
            return Err(CoreError::CorruptedCheckpoint {
                message: "checkpoint missing required `schema_version` field".to_string(),
            });
        };
        let Some(version_u64) = version_val.as_u64() else {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "checkpoint `schema_version` must be an unsigned integer, got `{version_val}`"
                ),
            });
        };
        let actual = u32::try_from(version_u64).map_err(|_| CoreError::CorruptedCheckpoint {
            message: format!("checkpoint `schema_version` out of u32 range: {version_u64}"),
        })?;
        if actual != SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION,
                actual,
            });
        }

        let checkpoint: Self =
            serde_json::from_value(value).map_err(|err| CoreError::CorruptedCheckpoint {
                message: format!("malformed v{SCHEMA_VERSION} checkpoint payload: {err}"),
            })?;
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    /// Validates checkpoint schema version, monotonic counters, thread IDs, window bounds,
    /// and the parent-child graph (existence plus acyclicity).
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        self.validate_structure()
    }

    /// Validates the schema-independent checkpoint body. Shared with [`CoreCheckpointV3`].
    fn validate_structure(&self) -> Result<(), CoreError> {
        if self.session_id.as_str().trim().is_empty() {
            return Err(CoreError::CorruptedCheckpoint {
                message: "checkpoint session_id must not be empty".to_string(),
            });
        }
        if self.runtime_incarnation == RuntimeIncarnation(0) {
            return Err(CoreError::CorruptedCheckpoint {
                message: "checkpoint runtime_incarnation must be >= 1".to_string(),
            });
        }

        let c = &self.counters;
        if c.next_operation_id == 0
            || c.next_run_id == 0
            || c.next_step_id == 0
            || c.next_entry_id == 0
            || c.next_thread_seq == 0
        {
            return Err(CoreError::CorruptedCheckpoint {
                message: "checkpoint monotonic ID counters must all be >= 1".to_string(),
            });
        }

        for known_id in &self.known_thread_ids {
            validate_thread_id(known_id)?;
        }
        for queued_id in self
            .main_slot_queue
            .iter()
            .chain(self.sub_slot_queue.iter())
        {
            validate_thread_id(queued_id)?;
            if !self.known_thread_ids.contains(queued_id) {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "slot queue references thread `{queued_id}` missing from known_thread_ids"
                    ),
                });
            }
        }

        let mut depth_map: BTreeMap<&ThreadId, u32> = BTreeMap::new();
        let mut parent_map: BTreeMap<&ThreadId, Option<&ThreadId>> = BTreeMap::new();
        for t in &self.threads {
            validate_thread_id(&t.thread_id)?;
            if parent_map.contains_key(&t.thread_id) {
                return Err(CoreError::DuplicateThreadId {
                    thread_id: t.thread_id.clone(),
                });
            }
            if !self.known_thread_ids.contains(&t.thread_id) {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` is present in `threads` but missing from `known_thread_ids`",
                        t.thread_id
                    ),
                });
            }
            if let Some(parent) = &t.parent_thread_id {
                validate_thread_id(parent)?;
                if parent == &t.thread_id {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` cannot reference itself as parent_thread_id",
                            t.thread_id
                        ),
                    });
                }
            }
            if let Some((fork_parent, fork_leaf)) = &t.forked_from {
                if Some(fork_parent) != t.parent_thread_id.as_ref() {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` forked_from parent `{fork_parent}` must equal parent_thread_id",
                            t.thread_id
                        ),
                    });
                }
                if fork_leaf.0 >= self.counters.next_entry_id {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` forked_from leaf ({fork_leaf}) must be < counters.next_entry_id ({})",
                            t.thread_id, self.counters.next_entry_id
                        ),
                    });
                }
            }
            match (t.active_from_entry_id, t.leaf_id) {
                (Some(_), None) => {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` has active_from_entry_id without leaf_id",
                            t.thread_id
                        ),
                    });
                }
                (Some(from), Some(leaf)) if from > leaf => {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_from_entry_id ({from}) exceeds leaf_id ({leaf})",
                            t.thread_id
                        ),
                    });
                }
                _ => {}
            }
            if let Some(leaf) = t.leaf_id
                && leaf.0 >= self.counters.next_entry_id
            {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` leaf_id ({leaf}) must be < counters.next_entry_id ({})",
                        t.thread_id, self.counters.next_entry_id
                    ),
                });
            }
            if let Some(last_run_id) = t.last_run_id
                && last_run_id.0 >= self.counters.next_run_id
            {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` last_run_id ({last_run_id}) must be < counters.next_run_id ({})",
                        t.thread_id, self.counters.next_run_id
                    ),
                });
            }
            if t.status == ThreadStatus::WaitingApproval && t.active_run.is_none() {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` has status `waiting_approval` without an active_run",
                        t.thread_id
                    ),
                });
            }
            if let Some(run) = &t.active_run {
                validate_active_run_checkpoint(&t.thread_id, run, &self.counters)?;
            }
            if let Some(comp) = &t.active_compaction {
                if comp.operation_id.0 >= self.counters.next_operation_id {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_compaction operation_id ({}) must be < counters.next_operation_id ({})",
                            t.thread_id, comp.operation_id, self.counters.next_operation_id
                        ),
                    });
                }
                if comp.source_leaf_id.0 >= self.counters.next_entry_id {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_compaction source_leaf_id ({}) must be < counters.next_entry_id ({})",
                            t.thread_id, comp.source_leaf_id, self.counters.next_entry_id
                        ),
                    });
                }
                if let Some(suspended) = &comp.suspended_run {
                    validate_active_run_checkpoint(&t.thread_id, suspended, &self.counters)?;
                }
            }
            if let Some(wait) = &t.active_wait {
                if wait.targets.is_empty() {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_wait targets must not be empty",
                            t.thread_id
                        ),
                    });
                }
                if wait.operation_id.is_some()
                    && !matches!(&wait.source, WaitSourceCheckpoint::Command { .. })
                {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_wait operation_id is only valid for a command wait",
                            t.thread_id
                        ),
                    });
                }
                if let Some(operation_id) = wait.operation_id
                    && operation_id.0 >= self.counters.next_operation_id
                {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` active_wait operation_id ({}) must be < counters.next_operation_id ({})",
                            t.thread_id, operation_id, self.counters.next_operation_id
                        ),
                    });
                }
                for target in &wait.targets {
                    validate_thread_id(target)?;
                }
            }
            parent_map.insert(&t.thread_id, t.parent_thread_id.as_ref());
        }

        // Resolve every thread's depth from its parent chain, which verifies both that all
        // parent references exist and that the graph is a forest (zero cycles).
        for t in &self.threads {
            let mut visited = BTreeSet::new();
            visited.insert(&t.thread_id);
            let mut depth = 0u32;
            let mut cursor = t.parent_thread_id.as_ref();
            while let Some(curr) = cursor {
                if !parent_map.contains_key(curr) {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{}` references missing parent_thread_id `{curr}`",
                            t.thread_id
                        ),
                    });
                }
                if !visited.insert(curr) {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "cycle detected in thread parent graph involving `{curr}`"
                        ),
                    });
                }
                depth = depth.saturating_add(1);
                cursor = parent_map.get(curr).copied().flatten();
            }
            depth_map.insert(&t.thread_id, depth);
        }
        for t in &self.threads {
            let resolved = depth_map[&t.thread_id];
            if t.depth != resolved {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` depth ({}) does not match its parent chain depth ({resolved})",
                        t.thread_id, t.depth
                    ),
                });
            }
        }

        Ok(())
    }
}

fn validate_active_run_checkpoint(
    thread_id: &ThreadId,
    run: &ActiveRunCheckpoint,
    counters: &IdCounters,
) -> Result<(), CoreError> {
    if run.run_id.0 >= counters.next_run_id {
        return Err(CoreError::CorruptedCheckpoint {
            message: format!(
                "thread `{thread_id}` active_run run_id ({}) must be < counters.next_run_id ({})",
                run.run_id, counters.next_run_id
            ),
        });
    }
    if run.step_id.0 >= counters.next_step_id {
        return Err(CoreError::CorruptedCheckpoint {
            message: format!(
                "thread `{thread_id}` active_run step_id ({}) must be < counters.next_step_id ({})",
                run.step_id, counters.next_step_id
            ),
        });
    }
    if let Some(batch) = &run.tool_batch {
        if let Some(assistant_entry_id) = batch.assistant_entry_id
            && assistant_entry_id.0 >= counters.next_entry_id
        {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "thread `{thread_id}` tool_batch assistant_entry_id ({assistant_entry_id}) must be < counters.next_entry_id ({})",
                    counters.next_entry_id
                ),
            });
        }
        for item in &batch.items {
            match &item.state {
                ToolCallItemStateCheckpoint::AwaitingApproval { operation_id, spec } => {
                    if operation_id.0 >= counters.next_operation_id {
                        return Err(CoreError::CorruptedCheckpoint {
                            message: format!(
                                "thread `{thread_id}` pending approval operation_id ({operation_id}) must be < counters.next_operation_id ({})",
                                counters.next_operation_id
                            ),
                        });
                    }
                    if spec.policy_version.trim().is_empty() {
                        return Err(CoreError::CorruptedCheckpoint {
                            message: format!(
                                "thread `{thread_id}` pending approval policy_version must not be empty"
                            ),
                        });
                    }
                }
                ToolCallItemStateCheckpoint::Authorizing { operation_id }
                | ToolCallItemStateCheckpoint::Running { operation_id, .. }
                    if operation_id.0 >= counters.next_operation_id =>
                {
                    return Err(CoreError::CorruptedCheckpoint {
                        message: format!(
                            "thread `{thread_id}` in-flight tool operation_id ({operation_id}) must be < counters.next_operation_id ({})",
                            counters.next_operation_id
                        ),
                    });
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Completeness marker for execution facts carried by a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointCoverage {
    /// The checkpoint carries complete execution facts for the state it describes.
    Complete,
    /// The checkpoint predates complete execution facts and summaries (v2). Missing details
    /// stay marked instead of being guessed.
    LegacyPartial,
}

/// Information a legacy checkpoint cannot supply and must not fabricate during reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckpointMissingField {
    /// A completed tool item's execution operation id was not retained.
    ExecutionId,
    /// The source checkpoint predates complete per-run summary statistics.
    RunSummary,
}

/// Bounded execution annotation for a completed item of an active or compaction-suspended
/// tool batch. Kept only for active state so checkpoint size never grows with history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CheckpointExecutionFact {
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub call_index: usize,
    pub execution_id: OperationId,
}

/// Which live Run a bounded checkpoint summary belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunFactScope {
    Active,
    CompactionSuspended,
    LastTerminal,
}

/// Bounded per-Run summary persisted in a v3 checkpoint. Never copies per-call history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CheckpointRunFacts {
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub scope: RunFactScope,
    pub facts: RunFacts,
}

/// v3 checkpoint: reuses the exact v2 checkpoint body ([`CoreCheckpoint`] fields flattened at
/// the top level) and adds a coverage marker plus bounded optional execution facts. Existing
/// hosts keep writing v2 through `Runtime::checkpoint`; this form is decoded/read explicitly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CoreCheckpointV3 {
    #[serde(flatten)]
    pub body: CoreCheckpoint,
    pub coverage: CheckpointCoverage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub execution_facts: Vec<CheckpointExecutionFact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_facts: Vec<CheckpointRunFacts>,
}

impl CoreCheckpointV3 {
    /// Explicitly validates a v2 checkpoint and converts it to v3 by moving its body. No
    /// execution ids or run summaries are invented: the result is marked `legacy_partial` and
    /// its fact list is empty.
    pub fn from_v2(mut checkpoint: CoreCheckpoint) -> Result<Self, CoreError> {
        checkpoint.validate()?;
        checkpoint.schema_version = SCHEMA_VERSION_V3;
        Ok(Self {
            body: checkpoint,
            coverage: CheckpointCoverage::LegacyPartial,
            execution_facts: Vec::new(),
            run_facts: Vec::new(),
        })
    }

    /// Validates the v3 body with the same structural invariants as v2, plus the bounded
    /// execution-fact references and their monotonic operation ids.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.body.schema_version != SCHEMA_VERSION_V3 {
            return Err(CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION_V3,
                actual: self.body.schema_version,
            });
        }
        self.body.validate_structure()?;
        let counters = &self.body.counters;
        let mut seen: BTreeSet<(ThreadId, RunId, StepId, usize)> = BTreeSet::new();
        for fact in &self.execution_facts {
            validate_thread_id(&fact.thread_id)?;
            if fact.execution_id.0 >= counters.next_operation_id {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "thread `{}` execution fact for call_index {} has execution_id ({}) >= counters.next_operation_id ({})",
                        fact.thread_id,
                        fact.call_index,
                        fact.execution_id,
                        counters.next_operation_id
                    ),
                });
            }
            let matches_run = |run: &ActiveRunCheckpoint| {
                run.run_id == fact.run_id
                    && run.step_id == fact.step_id
                    && run.tool_batch.as_ref().is_some_and(|batch| {
                        batch.items.iter().any(|item| {
                            item.call_index == fact.call_index
                                && matches!(
                                    item.state,
                                    ToolCallItemStateCheckpoint::Completed { .. }
                                )
                        })
                    })
            };
            let thread = self
                .body
                .threads
                .iter()
                .find(|t| t.thread_id == fact.thread_id)
                .ok_or_else(|| CoreError::CorruptedCheckpoint {
                    message: format!(
                        "execution fact references unknown thread `{}`",
                        fact.thread_id
                    ),
                })?;
            let found = thread.active_run.as_ref().is_some_and(&matches_run)
                || thread
                    .active_compaction
                    .as_ref()
                    .and_then(|c| c.suspended_run.as_ref())
                    .is_some_and(&matches_run);
            if !found {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "execution fact for thread `{}` run {} step {} call_index {} does not match an active/suspended completed tool item",
                        fact.thread_id, fact.run_id, fact.step_id, fact.call_index
                    ),
                });
            }
            if !seen.insert((
                fact.thread_id.clone(),
                fact.run_id,
                fact.step_id,
                fact.call_index,
            )) {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "duplicate execution fact for thread `{}` run {} step {} call_index {}",
                        fact.thread_id, fact.run_id, fact.step_id, fact.call_index
                    ),
                });
            }
        }
        let mut seen_scopes: BTreeSet<(ThreadId, RunFactScope)> = BTreeSet::new();
        let mut seen_runs: BTreeSet<(ThreadId, RunId)> = BTreeSet::new();
        for entry in &self.run_facts {
            validate_thread_id(&entry.thread_id)?;
            let thread = self
                .body
                .threads
                .iter()
                .find(|t| t.thread_id == entry.thread_id)
                .ok_or_else(|| CoreError::CorruptedCheckpoint {
                    message: format!("run facts reference unknown thread `{}`", entry.thread_id),
                })?;
            let found = match entry.scope {
                RunFactScope::Active => thread
                    .active_run
                    .as_ref()
                    .is_some_and(|run| run.run_id == entry.run_id),
                RunFactScope::CompactionSuspended => thread
                    .active_compaction
                    .as_ref()
                    .and_then(|compaction| compaction.suspended_run.as_ref())
                    .is_some_and(|run| run.run_id == entry.run_id),
                RunFactScope::LastTerminal => {
                    thread.last_run_id == Some(entry.run_id) && thread.last_run_outcome.is_some()
                }
            };
            if !found {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "run facts for thread `{}` run {} scope {:?} do not match a live or last-terminal run",
                        entry.thread_id, entry.run_id, entry.scope
                    ),
                });
            }
            if !seen_scopes.insert((entry.thread_id.clone(), entry.scope)) {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "duplicate run facts scope {:?} for thread `{}`",
                        entry.scope, entry.thread_id
                    ),
                });
            }
            if !seen_runs.insert((entry.thread_id.clone(), entry.run_id)) {
                return Err(CoreError::CorruptedCheckpoint {
                    message: format!(
                        "duplicate run facts for thread `{}` run {}",
                        entry.thread_id, entry.run_id
                    ),
                });
            }
        }
        Ok(())
    }

    /// Public non-mutating readout of this checkpoint's coverage and unclosed batch items.
    pub fn readout(&self) -> CheckpointReadout {
        build_readout(
            &self.body,
            self.coverage,
            &self.execution_facts,
            &self.run_facts,
            SCHEMA_VERSION_V3,
        )
    }
}

impl TryFrom<CoreCheckpoint> for CoreCheckpointV3 {
    type Error = CoreError;

    fn try_from(checkpoint: CoreCheckpoint) -> Result<Self, Self::Error> {
        Self::from_v2(checkpoint)
    }
}

impl CoreCheckpoint {
    /// Public non-mutating readout of pre-history batch items on a v2 checkpoint. Every v2
    /// checkpoint is marked `legacy_partial` because it predates complete summaries.
    pub fn readout(&self) -> CheckpointReadout {
        build_readout(
            self,
            CheckpointCoverage::LegacyPartial,
            &[],
            &[],
            self.schema_version,
        )
    }
}

fn read_checkpoint_schema_version(value: &Value) -> Result<u32, CoreError> {
    let Some(obj) = value.as_object() else {
        return Err(CoreError::CorruptedCheckpoint {
            message: "checkpoint JSON must be an object".to_string(),
        });
    };
    let Some(version_val) = obj.get("schema_version") else {
        return Err(CoreError::CorruptedCheckpoint {
            message: "checkpoint missing required `schema_version` field".to_string(),
        });
    };
    let Some(version_u64) = version_val.as_u64() else {
        return Err(CoreError::CorruptedCheckpoint {
            message: format!(
                "checkpoint `schema_version` must be an unsigned integer, got `{version_val}`"
            ),
        });
    };
    u32::try_from(version_u64).map_err(|_| CoreError::CorruptedCheckpoint {
        message: format!("checkpoint `schema_version` out of u32 range: {version_u64}"),
    })
}

/// Parses a JSON string into a validated, converted checkpoint plus its compatibility readout.
/// Explicitly converts v2 and decodes native v3; all other versions are rejected.
pub fn decode_checkpoint_str(raw: &str) -> Result<DecodedCheckpoint, CoreError> {
    let value: Value = serde_json::from_str(raw).map_err(|err| CoreError::CorruptedCheckpoint {
        message: format!("invalid checkpoint JSON: {err}"),
    })?;
    decode_checkpoint_value(value)
}

/// Parses raw checkpoint bytes into a validated, converted checkpoint plus its readout.
pub fn decode_checkpoint_bytes(raw: &[u8]) -> Result<DecodedCheckpoint, CoreError> {
    let value: Value =
        serde_json::from_slice(raw).map_err(|err| CoreError::CorruptedCheckpoint {
            message: format!("invalid checkpoint JSON: {err}"),
        })?;
    decode_checkpoint_value(value)
}

/// Parses a `serde_json::Value` into a validated, converted checkpoint plus its readout.
pub fn decode_checkpoint_value(value: Value) -> Result<DecodedCheckpoint, CoreError> {
    let actual = read_checkpoint_schema_version(&value)?;
    match actual {
        SCHEMA_VERSION_V2 => {
            let checkpoint: CoreCheckpoint =
                serde_json::from_value(value).map_err(|err| CoreError::CorruptedCheckpoint {
                    message: format!("malformed v{SCHEMA_VERSION_V2} checkpoint payload: {err}"),
                })?;
            let converted = CoreCheckpointV3::from_v2(checkpoint)?;
            let readout = build_readout(
                &converted.body,
                converted.coverage,
                &converted.execution_facts,
                &converted.run_facts,
                SCHEMA_VERSION_V2,
            );
            Ok(DecodedCheckpoint {
                checkpoint: converted,
                readout,
            })
        }
        SCHEMA_VERSION_V3 => {
            let checkpoint: CoreCheckpointV3 =
                serde_json::from_value(value).map_err(|err| CoreError::CorruptedCheckpoint {
                    message: format!("malformed v{SCHEMA_VERSION_V3} checkpoint payload: {err}"),
                })?;
            checkpoint.validate()?;
            let readout = build_readout(
                &checkpoint.body,
                checkpoint.coverage,
                &checkpoint.execution_facts,
                &checkpoint.run_facts,
                SCHEMA_VERSION_V3,
            );
            Ok(DecodedCheckpoint {
                checkpoint,
                readout,
            })
        }
        other => Err(CoreError::UnsupportedSchemaVersion {
            expected: SCHEMA_VERSION_V3,
            actual: other,
        }),
    }
}

/// Decodes a host-stored `(envelope schema_version, payload bytes)` pair. The envelope and
/// payload versions must agree before any v2 -> v3 conversion happens.
pub fn decode_checkpoint_envelope(
    envelope_schema_version: u32,
    payload: &[u8],
) -> Result<DecodedCheckpoint, CoreError> {
    if !matches!(
        envelope_schema_version,
        SCHEMA_VERSION_V2 | SCHEMA_VERSION_V3
    ) {
        return Err(CoreError::UnsupportedSchemaVersion {
            expected: SCHEMA_VERSION_V3,
            actual: envelope_schema_version,
        });
    }
    let value: Value =
        serde_json::from_slice(payload).map_err(|err| CoreError::CorruptedCheckpoint {
            message: format!("invalid checkpoint JSON: {err}"),
        })?;
    let payload_version = read_checkpoint_schema_version(&value)?;
    if payload_version != envelope_schema_version {
        return Err(CoreError::CorruptedCheckpoint {
            message: format!(
                "checkpoint schema_version mismatch: envelope has {envelope_schema_version}, payload has {payload_version}"
            ),
        });
    }
    decode_checkpoint_value(value)
}

/// Convenience form of [`decode_checkpoint_envelope`] for string payloads.
pub fn decode_checkpoint_envelope_str(
    envelope_schema_version: u32,
    payload: &str,
) -> Result<DecodedCheckpoint, CoreError> {
    decode_checkpoint_envelope(envelope_schema_version, payload.as_bytes())
}

/// Result of reading a v2 or v3 checkpoint without mutating runtime state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DecodedCheckpoint {
    pub checkpoint: CoreCheckpointV3,
    pub readout: CheckpointReadout,
}

impl DecodedCheckpoint {
    /// Checks that the checkpoint belongs to `session_id` in addition to its own validation.
    pub fn validate_for_session(&self, session_id: &SessionId) -> Result<(), CoreError> {
        self.checkpoint.validate()?;
        if &self.checkpoint.body.session_id != session_id {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "checkpoint session_id `{}` does not match expected session_id `{session_id}`",
                    self.checkpoint.body.session_id
                ),
            });
        }
        Ok(())
    }
}

/// Coarse tool item state exposed by the compatibility readout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolItemReadState {
    Pending,
    Authorizing,
    PendingApprovalRequest,
    AwaitingApproval,
    ReadyToRun,
    Running,
    PendingCollab,
    ApprovedCollab,
    WaitingAgents,
    Completed,
}

/// Non-mutating description of one tool batch item stored in a checkpoint. Includes completed
/// items of an unclosed legacy batch whose effects have not been written to history yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CheckpointToolItemReadout {
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub suspended_by_compaction: bool,
    pub call_index: usize,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub read_only: bool,
    pub state: ToolItemReadState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_effect_status: Option<SideEffectStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    /// Execution operation id when retained; never borrowed from authorization/approval ops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<OperationId>,
    pub coverage: CheckpointCoverage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_fields: Vec<CheckpointMissingField>,
}

impl CheckpointToolItemReadout {
    pub fn is_completed(&self) -> bool {
        self.state == ToolItemReadState::Completed
    }

    /// True only when the record explicitly classified a writable completed item as Unknown.
    /// Missing fields never become an unknown or no-effect conclusion by themselves.
    pub fn is_unknown_write(&self) -> bool {
        !self.read_only && self.side_effect_status == Some(SideEffectStatus::Unknown)
    }
}

/// Public readout of a checkpoint's execution coverage and unclosed tool batch items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CheckpointReadout {
    pub source_schema_version: u32,
    pub coverage: CheckpointCoverage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_fields: Vec<CheckpointMissingField>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_items: Vec<CheckpointToolItemReadout>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_facts: Vec<CheckpointRunFacts>,
}

fn build_readout(
    checkpoint: &CoreCheckpoint,
    coverage: CheckpointCoverage,
    execution_facts: &[CheckpointExecutionFact],
    run_facts: &[CheckpointRunFacts],
    source_schema_version: u32,
) -> CheckpointReadout {
    let mut missing_fields = Vec::new();
    if coverage == CheckpointCoverage::LegacyPartial {
        missing_fields.push(CheckpointMissingField::RunSummary);
    }
    let mut tool_items = Vec::new();
    for thread in &checkpoint.threads {
        if let Some(run) = &thread.active_run {
            collect_run_readout(
                thread,
                run,
                false,
                coverage,
                execution_facts,
                &mut tool_items,
            );
        }
        if let Some(comp) = &thread.active_compaction
            && let Some(run) = &comp.suspended_run
        {
            collect_run_readout(
                thread,
                run,
                true,
                coverage,
                execution_facts,
                &mut tool_items,
            );
        }
    }
    CheckpointReadout {
        source_schema_version,
        coverage,
        missing_fields,
        tool_items,
        run_facts: run_facts.to_vec(),
    }
}

fn collect_run_readout(
    thread: &ThreadCheckpoint,
    run: &ActiveRunCheckpoint,
    suspended_by_compaction: bool,
    coverage: CheckpointCoverage,
    execution_facts: &[CheckpointExecutionFact],
    out: &mut Vec<CheckpointToolItemReadout>,
) {
    let Some(batch) = &run.tool_batch else {
        return;
    };
    for item in &batch.items {
        let (state, side_effect_status, is_error, error_code, state_execution_id) =
            match &item.state {
                ToolCallItemStateCheckpoint::Pending => {
                    (ToolItemReadState::Pending, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::Authorizing { .. } => {
                    (ToolItemReadState::Authorizing, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::PendingApprovalRequest { .. } => (
                    ToolItemReadState::PendingApprovalRequest,
                    None,
                    None,
                    None,
                    None,
                ),
                ToolCallItemStateCheckpoint::AwaitingApproval { .. } => {
                    (ToolItemReadState::AwaitingApproval, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::ReadyToRun { .. } => {
                    (ToolItemReadState::ReadyToRun, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::Running { operation_id, .. } => (
                    ToolItemReadState::Running,
                    None,
                    None,
                    None,
                    Some(*operation_id),
                ),
                ToolCallItemStateCheckpoint::PendingCollab { .. } => {
                    (ToolItemReadState::PendingCollab, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::ApprovedCollab { .. } => {
                    (ToolItemReadState::ApprovedCollab, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::WaitingAgents => {
                    (ToolItemReadState::WaitingAgents, None, None, None, None)
                }
                ToolCallItemStateCheckpoint::Completed {
                    is_error,
                    side_effect_status,
                    error_code,
                    ..
                } => (
                    ToolItemReadState::Completed,
                    Some(*side_effect_status),
                    Some(*is_error),
                    error_code.clone(),
                    None,
                ),
            };
        let execution_id = if state_execution_id.is_some() {
            state_execution_id
        } else if state == ToolItemReadState::Completed {
            execution_facts
                .iter()
                .find(|fact| {
                    fact.thread_id == thread.thread_id
                        && fact.run_id == run.run_id
                        && fact.step_id == run.step_id
                        && fact.call_index == item.call_index
                })
                .map(|fact| fact.execution_id)
        } else {
            None
        };
        let mut missing_fields = Vec::new();
        if coverage == CheckpointCoverage::LegacyPartial
            && state == ToolItemReadState::Completed
            && execution_id.is_none()
        {
            missing_fields.push(CheckpointMissingField::ExecutionId);
        }
        out.push(CheckpointToolItemReadout {
            thread_id: thread.thread_id.clone(),
            run_id: run.run_id,
            step_id: run.step_id,
            suspended_by_compaction,
            call_index: item.call_index,
            call_id: item.call_id.clone(),
            tool_name: item.tool_name.clone(),
            read_only: item.read_only,
            state,
            side_effect_status,
            is_error,
            error_code,
            execution_id,
            coverage,
            missing_fields,
        });
    }
}
