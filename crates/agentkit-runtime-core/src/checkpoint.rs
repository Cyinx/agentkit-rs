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
use crate::protocol::{ApprovalRejectionAction, PromptCommand, RunOutcome};
use crate::types::{ContentBlock, RunPhase, SystemPrompt, ThreadStatus, validate_thread_id};

pub const SCHEMA_VERSION: u32 = 2;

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
