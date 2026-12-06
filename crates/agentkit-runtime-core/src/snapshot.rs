//! Serializable snapshot DTOs and schema-versioned validation for `Runtime` checkpointing
//! and crash recovery.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::collab::{ChildNotice, SpawnMode, WaitMode};
use crate::compaction::CompactionReason;
use crate::error::{CoreError, SideEffectStatus};
use crate::ids::{
    CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, SessionId,
    StepId, ThreadId, ToolCallId,
};
use crate::protocol::{ApprovalRejectionAction, PromptCommand, RunOutcome};
use crate::types::{
    ContentBlock, PersistenceMode, RunPhase, SystemPrompt, ThreadStatus, validate_thread_id,
};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RestorePolicy {
    #[default]
    PreserveValidApprovals,
    ExpireApprovals,
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExecutionModeSnapshot {
    Sequential,
    Shared,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct FrozenApprovalSnapshot {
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
pub enum ToolCallItemStateSnapshot {
    Pending,
    Authorizing {
        operation_id: OperationId,
    },
    PendingApprovalRequest {
        spec: FrozenApprovalSnapshot,
    },
    AwaitingWalForApproval {
        operation_id: OperationId,
        required_watermark: EntryId,
        spec: FrozenApprovalSnapshot,
    },
    AwaitingApproval {
        operation_id: OperationId,
        spec: FrozenApprovalSnapshot,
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
    AwaitingWalForRunTool {
        required_watermark: EntryId,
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
    AwaitingWalForFork {
        required_watermark: EntryId,
        canonical_arguments: Value,
        args_hash: String,
        #[serde(default, skip_serializing_if = "is_false")]
        already_approved: bool,
    },
    PendingChildCreate {
        operation_id: OperationId,
        child_thread_id: ThreadId,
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
pub struct ToolCallItemSnapshot {
    pub call_index: usize,
    pub call_id: ToolCallId,
    pub tool_name: String,
    pub raw_arguments: Value,
    pub read_only: bool,
    pub interrupts_run: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    pub state: ToolCallItemStateSnapshot,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ToolBatchSnapshot {
    pub mode: BatchExecutionModeSnapshot,
    pub items: Vec<ToolCallItemSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted_by_tool: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_entry_id: Option<EntryId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct QueuedUserInputSnapshot {
    pub command_id: CommandId,
    pub content: Vec<ContentBlock>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActiveRunSnapshot {
    pub run_id: RunId,
    pub step_id: StepId,
    pub trigger_command_id: CommandId,
    pub phase: RunPhase,
    pub attempt: u32,
    #[serde(default)]
    pub overflow_compactions: u32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_in_flight_model: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_timeout_remaining_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_batch: Option<ToolBatchSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_steers: Vec<QueuedUserInputSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_follow_ups: Vec<QueuedUserInputSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum WaitSourceSnapshot {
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
pub struct ActiveWaitSnapshot {
    pub source: WaitSourceSnapshot,
    pub targets: Vec<ThreadId>,
    pub mode: WaitMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline: Option<LogicalTime>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActiveCompactionSnapshot {
    pub operation_id: OperationId,
    pub source_leaf_id: EntryId,
    pub context_hash: String,
    pub reason: CompactionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_command_id: Option<CommandId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended_run: Option<ActiveRunSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued_prompts: Vec<PromptCommand>,
    pub return_status_on_idle: ThreadStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PendingCreateSnapshot {
    pub parent_thread_id: ThreadId,
    pub parent_run_id: RunId,
    pub parent_step_id: StepId,
    pub parent_call_id: ToolCallId,
    pub spawn_mode: SpawnMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_prompt: Option<PromptCommand>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ThreadSnapshot {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    pub persistence_mode: PersistenceMode,
    pub status: ThreadStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<SystemPrompt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    pub loaded: bool,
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
    pub active_run: Option<ActiveRunSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_wait: Option<ActiveWaitSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_compaction: Option<ActiveCompactionSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_create: Option<PendingCreateSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_load_prompt: Option<PromptCommand>,
}

impl ThreadSnapshot {
    pub fn new(
        thread_id: ThreadId,
        persistence_mode: PersistenceMode,
        status: ThreadStatus,
    ) -> Self {
        Self {
            thread_id,
            parent_thread_id: None,
            persistence_mode,
            status,
            system_prompt: None,
            leaf_id: None,
            persisted_watermark: None,
            loaded: true,
            suppress_parent_notify: false,
            last_run_id: None,
            last_run_outcome: None,
            pending_child_notices: Vec::new(),
            queued_prompts: Vec::new(),
            active_run: None,
            active_wait: None,
            active_compaction: None,
            pending_create: None,
            pending_load_prompt: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct RuntimeSnapshot {
    pub schema_version: u32,
    pub session_id: SessionId,
    pub runtime_incarnation: RuntimeIncarnation,
    pub last_logical_time: LogicalTime,
    pub counters: IdCounters,
    pub known_thread_ids: BTreeSet<ThreadId>,
    pub threads: Vec<ThreadSnapshot>,
    pub owner_fenced: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_orphan_deletions: Vec<ThreadId>,
}

impl RuntimeSnapshot {
    /// Parses a JSON string into a validated `RuntimeSnapshot`, checking `schema_version`
    /// before attempting v1 field deserialization so newer schema versions always surface
    /// `CoreError::UnsupportedSchemaVersion` rather than degrading or returning generic parse errors.
    pub fn from_json_str(raw: &str) -> Result<Self, CoreError> {
        let value: Value =
            serde_json::from_str(raw).map_err(|err| CoreError::CorruptedSnapshot {
                message: format!("invalid snapshot JSON: {err}"),
            })?;
        Self::from_json_value(value)
    }

    /// Parses a `serde_json::Value` into a validated `RuntimeSnapshot` with explicit
    /// `schema_version` gating and structural graph validation.
    pub fn from_json_value(value: Value) -> Result<Self, CoreError> {
        let Some(obj) = value.as_object() else {
            return Err(CoreError::CorruptedSnapshot {
                message: "snapshot JSON must be an object".to_string(),
            });
        };
        let Some(version_val) = obj.get("schema_version") else {
            return Err(CoreError::CorruptedSnapshot {
                message: "snapshot missing required `schema_version` field".to_string(),
            });
        };
        let Some(version_u64) = version_val.as_u64() else {
            return Err(CoreError::CorruptedSnapshot {
                message: format!(
                    "snapshot `schema_version` must be an unsigned integer, got `{version_val}`"
                ),
            });
        };
        let actual = u32::try_from(version_u64).map_err(|_| CoreError::CorruptedSnapshot {
            message: format!("snapshot `schema_version` out of u32 range: {version_u64}"),
        })?;
        if actual != SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION,
                actual,
            });
        }

        let snapshot: Self =
            serde_json::from_value(value).map_err(|err| CoreError::CorruptedSnapshot {
                message: format!("malformed v{SCHEMA_VERSION} snapshot payload: {err}"),
            })?;
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Validates snapshot schema version, monotonic counters, thread IDs, watermarks,
    /// and parent-child graph acyclicity.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        if self.session_id.as_str().trim().is_empty() {
            return Err(CoreError::CorruptedSnapshot {
                message: "snapshot session_id must not be empty".to_string(),
            });
        }
        if self.runtime_incarnation == RuntimeIncarnation(0) {
            return Err(CoreError::CorruptedSnapshot {
                message: "snapshot runtime_incarnation must be >= 1".to_string(),
            });
        }

        let c = &self.counters;
        if c.next_operation_id == 0
            || c.next_run_id == 0
            || c.next_step_id == 0
            || c.next_entry_id == 0
            || c.next_thread_seq == 0
            || c.next_checkpoint_id == 0
        {
            return Err(CoreError::CorruptedSnapshot {
                message: "snapshot monotonic ID counters must all be >= 1".to_string(),
            });
        }

        for known_id in &self.known_thread_ids {
            validate_thread_id(known_id)?;
        }
        for orphan_id in &self.pending_orphan_deletions {
            validate_thread_id(orphan_id)?;
        }

        let mut parent_map: BTreeMap<&ThreadId, Option<&ThreadId>> = BTreeMap::new();
        for t in &self.threads {
            validate_thread_id(&t.thread_id)?;
            if parent_map.contains_key(&t.thread_id) {
                return Err(CoreError::DuplicateThreadId {
                    thread_id: t.thread_id.clone(),
                });
            }
            if !self.known_thread_ids.contains(&t.thread_id) {
                return Err(CoreError::CorruptedSnapshot {
                    message: format!(
                        "thread `{}` is present in `threads` but missing from `known_thread_ids`",
                        t.thread_id
                    ),
                });
            }
            if let Some(parent) = &t.parent_thread_id {
                validate_thread_id(parent)?;
                if parent == &t.thread_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` cannot reference itself as parent_thread_id",
                            t.thread_id
                        ),
                    });
                }
            }
            match (t.persisted_watermark, t.leaf_id) {
                (Some(_), None) => {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` has persisted_watermark without leaf_id",
                            t.thread_id
                        ),
                    });
                }
                (Some(wm), Some(leaf)) if wm > leaf => {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` persisted_watermark ({wm}) exceeds leaf_id ({leaf})",
                            t.thread_id
                        ),
                    });
                }
                _ => {}
            }
            if let Some(leaf) = t.leaf_id
                && leaf.0 >= self.counters.next_entry_id
            {
                return Err(CoreError::CorruptedSnapshot {
                    message: format!(
                        "thread `{}` leaf_id ({leaf}) must be < counters.next_entry_id ({})",
                        t.thread_id, self.counters.next_entry_id
                    ),
                });
            }
            if let Some(last_run_id) = t.last_run_id
                && last_run_id.0 >= self.counters.next_run_id
            {
                return Err(CoreError::CorruptedSnapshot {
                    message: format!(
                        "thread `{}` last_run_id ({last_run_id}) must be < counters.next_run_id ({})",
                        t.thread_id, self.counters.next_run_id
                    ),
                });
            }
            if let Some(run) = &t.active_run {
                validate_active_run_snapshot(&t.thread_id, run, &self.counters)?;
            }
            if let Some(comp) = &t.active_compaction {
                if comp.operation_id.0 >= self.counters.next_operation_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` active_compaction operation_id ({}) must be < counters.next_operation_id ({})",
                            t.thread_id, comp.operation_id, self.counters.next_operation_id
                        ),
                    });
                }
                if comp.source_leaf_id.0 >= self.counters.next_entry_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` active_compaction source_leaf_id ({}) must be < counters.next_entry_id ({})",
                            t.thread_id, comp.source_leaf_id, self.counters.next_entry_id
                        ),
                    });
                }
                if let Some(suspended) = &comp.suspended_run {
                    validate_active_run_snapshot(&t.thread_id, suspended, &self.counters)?;
                }
            }
            if let Some(wait) = &t.active_wait {
                if wait.targets.is_empty() {
                    return Err(CoreError::CorruptedSnapshot {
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
            if let Some(pc) = &t.pending_create {
                validate_thread_id(&pc.parent_thread_id)?;
                if pc.parent_run_id.0 >= self.counters.next_run_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` pending_create parent_run_id ({}) must be < counters.next_run_id ({})",
                            t.thread_id, pc.parent_run_id, self.counters.next_run_id
                        ),
                    });
                }
                if pc.parent_step_id.0 >= self.counters.next_step_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{}` pending_create parent_step_id ({}) must be < counters.next_step_id ({})",
                            t.thread_id, pc.parent_step_id, self.counters.next_step_id
                        ),
                    });
                }
            }
            parent_map.insert(&t.thread_id, t.parent_thread_id.as_ref());
        }

        // Verify all parent references exist in the thread graph and form a forest (zero cycles).
        for (&tid, &parent_opt) in &parent_map {
            if let Some(parent) = parent_opt
                && !parent_map.contains_key(parent)
            {
                return Err(CoreError::CorruptedSnapshot {
                    message: format!(
                        "thread `{tid}` references missing parent_thread_id `{parent}`"
                    ),
                });
            }

            let mut visited = BTreeSet::new();
            visited.insert(tid);
            let mut cursor = parent_opt;
            while let Some(curr) = cursor {
                if !visited.insert(curr) {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "cycle detected in thread parent graph involving `{curr}`"
                        ),
                    });
                }
                cursor = parent_map.get(curr).copied().flatten();
            }
        }

        Ok(())
    }
}

fn validate_active_run_snapshot(
    thread_id: &ThreadId,
    run: &ActiveRunSnapshot,
    counters: &IdCounters,
) -> Result<(), CoreError> {
    if run.run_id.0 >= counters.next_run_id {
        return Err(CoreError::CorruptedSnapshot {
            message: format!(
                "thread `{thread_id}` active_run run_id ({}) must be < counters.next_run_id ({})",
                run.run_id, counters.next_run_id
            ),
        });
    }
    if run.step_id.0 >= counters.next_step_id {
        return Err(CoreError::CorruptedSnapshot {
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
            return Err(CoreError::CorruptedSnapshot {
                message: format!(
                    "thread `{thread_id}` tool_batch assistant_entry_id ({assistant_entry_id}) must be < counters.next_entry_id ({})",
                    counters.next_entry_id
                ),
            });
        }
        for item in &batch.items {
            match &item.state {
                ToolCallItemStateSnapshot::AwaitingApproval { operation_id, spec } => {
                    if operation_id.0 >= counters.next_operation_id {
                        return Err(CoreError::CorruptedSnapshot {
                            message: format!(
                                "thread `{thread_id}` pending approval operation_id ({operation_id}) must be < counters.next_operation_id ({})",
                                counters.next_operation_id
                            ),
                        });
                    }
                    if spec.policy_version.trim().is_empty() {
                        return Err(CoreError::CorruptedSnapshot {
                            message: format!(
                                "thread `{thread_id}` pending approval policy_version must not be empty"
                            ),
                        });
                    }
                }
                ToolCallItemStateSnapshot::AwaitingWalForApproval {
                    operation_id,
                    required_watermark,
                    spec,
                } => {
                    if operation_id.0 >= counters.next_operation_id {
                        return Err(CoreError::CorruptedSnapshot {
                            message: format!(
                                "thread `{thread_id}` awaiting-wal approval operation_id ({operation_id}) must be < counters.next_operation_id ({})",
                                counters.next_operation_id
                            ),
                        });
                    }
                    if required_watermark.0 >= counters.next_entry_id {
                        return Err(CoreError::CorruptedSnapshot {
                            message: format!(
                                "thread `{thread_id}` awaiting-wal approval required_watermark ({required_watermark}) must be < counters.next_entry_id ({})",
                                counters.next_entry_id
                            ),
                        });
                    }
                    if spec.policy_version.trim().is_empty() {
                        return Err(CoreError::CorruptedSnapshot {
                            message: format!(
                                "thread `{thread_id}` awaiting-wal approval policy_version must not be empty"
                            ),
                        });
                    }
                }
                ToolCallItemStateSnapshot::AwaitingWalForRunTool {
                    required_watermark, ..
                }
                | ToolCallItemStateSnapshot::AwaitingWalForFork {
                    required_watermark, ..
                } if required_watermark.0 >= counters.next_entry_id => {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "thread `{thread_id}` awaiting-wal required_watermark ({required_watermark}) must be < counters.next_entry_id ({})",
                            counters.next_entry_id
                        ),
                    });
                }
                ToolCallItemStateSnapshot::Authorizing { operation_id }
                | ToolCallItemStateSnapshot::Running { operation_id, .. }
                | ToolCallItemStateSnapshot::PendingChildCreate { operation_id, .. }
                    if operation_id.0 >= counters.next_operation_id =>
                {
                    return Err(CoreError::CorruptedSnapshot {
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
