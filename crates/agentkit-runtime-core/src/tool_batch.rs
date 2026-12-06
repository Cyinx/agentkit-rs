use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::collab::{BuiltInCollabKind, classify_builtin_collab_tool};
use crate::error::SideEffectStatus;
use crate::hash::{jcs_canonicalize_value, sha256_hex};
use crate::ids::{
    EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, StepId, ThreadId,
    ToolCallId,
};
use crate::protocol::{
    ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome, AuthorizeToolOperation,
    AuthorizeToolOperationResult, Operation, OperationKind, RequestApprovalOperation,
    RunToolOperation, RuntimeEventPayload, ToolAuthorizationDecision, ToolAuthorizationOutcome,
    ToolOperationResult,
};
use crate::snapshot::{
    BatchExecutionModeSnapshot, FrozenApprovalSnapshot, RestorePolicy, ToolBatchSnapshot,
    ToolCallItemSnapshot, ToolCallItemStateSnapshot,
};
use crate::types::{
    CanonicalMessage, ContentBlock, DEFAULT_APPROVAL_TIMEOUT_MS, MessageRole, PendingApprovalView,
    RunPhase, ToolAuthorizationMode, ToolCall, ToolSpec, TranscriptEntryKind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchExecutionMode {
    /// Strict assistant call order `0, 1, ..., N-1`: each call authorizes, optionally waits
    /// for approval, and runs to completion before the next call starts.
    Sequential,
    /// Every call in the batch is a known shared tool (`!sequential && !interrupts_run`).
    /// Concurrent authorization, concurrent `Allow` execution, and parallel pending approvals
    /// are permitted; transcript commit still strictly follows assistant call order `0..N`.
    Shared,
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedToolOutcome {
    pub(crate) content: Value,
    pub(crate) is_error: bool,
    pub(crate) side_effect_status: SideEffectStatus,
    pub(crate) error_code: Option<String>,
}

impl ResolvedToolOutcome {
    fn error(
        code: impl Into<String>,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
    ) -> Self {
        let code = code.into();
        let message = message.into();
        let status_str = side_effect_status_str(side_effect_status);
        Self {
            content: json!({
                "code": code,
                "message": message,
                "side_effect_status": status_str,
            }),
            is_error: true,
            side_effect_status,
            error_code: Some(code),
        }
    }
}

/// Immutable approval payload frozen when `AuthorizeTool` returns `RequireApproval`.
/// Post-approval argument rewriting is structurally impossible because `RunTool` reads
/// strictly from this frozen record (ADR-0002, ADR-0003).
#[derive(Debug, Clone)]
pub(crate) struct FrozenApprovalSpec {
    pub(crate) canonical_arguments: Value,
    pub(crate) args_hash: String,
    pub(crate) target_scope: Option<String>,
    pub(crate) policy_version: String,
    pub(crate) approval_deadline: LogicalTime,
    pub(crate) on_reject: ApprovalRejectionAction,
    pub(crate) metadata: BTreeMap<String, Value>,
}

impl FrozenApprovalSpec {
    fn to_snapshot(&self) -> FrozenApprovalSnapshot {
        FrozenApprovalSnapshot {
            canonical_arguments: self.canonical_arguments.clone(),
            args_hash: self.args_hash.clone(),
            target_scope: self.target_scope.clone(),
            policy_version: self.policy_version.clone(),
            approval_deadline: self.approval_deadline,
            on_reject: self.on_reject,
            metadata: self.metadata.clone(),
        }
    }

    fn from_snapshot(snap: FrozenApprovalSnapshot) -> Self {
        Self {
            canonical_arguments: snap.canonical_arguments,
            args_hash: snap.args_hash,
            target_scope: snap.target_scope,
            policy_version: snap.policy_version,
            approval_deadline: snap.approval_deadline,
            on_reject: snap.on_reject,
            metadata: snap.metadata,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ToolCallItemState {
    /// Not yet started (waiting for its turn or ready to emit `AuthorizeTool`).
    Pending,
    /// `Operation::AuthorizeTool` is currently in flight.
    Authorizing { operation_id: OperationId },
    /// `AuthorizeTool` returned validated `RequireApproval`; awaiting Phase 5 emission of
    /// `Operation::RequestApproval` (or WAL barrier on Durable threads).
    PendingApprovalRequest { spec: FrozenApprovalSpec },
    /// Durable WAL barrier before emitting `Operation::RequestApproval`.
    /// `TranscriptEntryKind::ApprovalRequested` has been appended at `required_watermark`.
    AwaitingWalForApproval {
        operation_id: OperationId,
        required_watermark: EntryId,
        spec: FrozenApprovalSpec,
    },
    /// `Operation::RequestApproval` has been emitted; awaiting `RuntimeCommand::ResolveApproval`
    /// or `approval_deadline` expiration (ADR-0003).
    AwaitingApproval {
        operation_id: OperationId,
        spec: FrozenApprovalSpec,
    },
    /// Authorized (or approved with frozen canonical arguments) and ready to emit `RunTool`.
    ReadyToRun {
        canonical_arguments: Value,
        args_hash: String,
        target_scope: Option<String>,
        policy_version: Option<String>,
        metadata: BTreeMap<String, Value>,
    },
    /// Durable WAL barrier before emitting non-`read_only` `Operation::RunTool`.
    /// `TranscriptEntryKind::ToolStarted` has been appended at `required_watermark`.
    AwaitingWalForRunTool {
        required_watermark: EntryId,
        canonical_arguments: Value,
        args_hash: String,
        target_scope: Option<String>,
        policy_version: Option<String>,
        metadata: BTreeMap<String, Value>,
    },
    /// `Operation::RunTool` is currently in flight.
    Running {
        operation_id: OperationId,
        canonical_arguments: Value,
        args_hash: String,
    },
    /// Built-in collab tool (`spawn_agent` / `wait_agents`) awaiting core interception.
    PendingCollab {
        canonical_arguments: Value,
        args_hash: String,
    },
    /// Built-in `spawn_agent` approved via `ResolveApproval`, ready for core execution
    /// with its frozen canonical arguments.
    ApprovedCollab {
        canonical_arguments: Value,
        args_hash: String,
    },
    /// Durable parent waiting for WAL commit before emitting `Operation::ForkThread`.
    AwaitingWalForFork {
        required_watermark: EntryId,
        canonical_arguments: Value,
        args_hash: String,
        already_approved: bool,
    },
    /// Durable `CreateThread` or `ForkThread` is currently in flight.
    PendingChildCreate {
        operation_id: OperationId,
        child_thread_id: ThreadId,
    },
    /// Built-in `wait_agents` is currently suspended in `ThreadStatus::WaitingAgents`.
    WaitingAgents,
    /// Settled (succeeded, failed, denied, approval_denied, approval_expired, unknown, malformed,
    /// duplicate, panic, skipped, aborted).
    Completed {
        outcome: ResolvedToolOutcome,
        event_emitted: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct ToolCallItem {
    pub(crate) call_index: usize,
    pub(crate) call_id: ToolCallId,
    pub(crate) tool_name: String,
    pub(crate) raw_arguments: Value,
    pub(crate) read_only: bool,
    pub(crate) interrupts_run: bool,
    pub(crate) schema_version: Option<String>,
    pub(crate) collab_kind: Option<BuiltInCollabKind>,
    pub(crate) state: ToolCallItemState,
}

impl ToolCallItem {
    fn completion_event_payload(&self, outcome: &ResolvedToolOutcome) -> RuntimeEventPayload {
        build_completion_event_payload(self.call_index, &self.call_id, &self.tool_name, outcome)
    }

    fn emit_pending_completion_event(&mut self) -> Option<RuntimeEventPayload> {
        let call_index = self.call_index;
        let call_id = &self.call_id;
        let tool_name = &self.tool_name;
        if let ToolCallItemState::Completed {
            outcome,
            event_emitted,
        } = &mut self.state
            && !*event_emitted
        {
            *event_emitted = true;
            return Some(build_completion_event_payload(
                call_index, call_id, tool_name, outcome,
            ));
        }
        None
    }

    pub(crate) fn into_tool_message(self) -> CanonicalMessage {
        let outcome = match self.state {
            ToolCallItemState::Completed { outcome, .. } => outcome,
            _ => ResolvedToolOutcome::error(
                "internal_incomplete_tool",
                "tool call committed before completion",
                SideEffectStatus::Unknown,
            ),
        };
        let mut extra = BTreeMap::new();
        extra.insert("call_index".to_string(), json!(self.call_index));
        extra.insert("tool_name".to_string(), json!(self.tool_name));
        extra.insert(
            "side_effect_status".to_string(),
            json!(side_effect_status_str(outcome.side_effect_status)),
        );
        if let Some(code) = &outcome.error_code {
            extra.insert("error_code".to_string(), json!(code));
        }
        CanonicalMessage {
            role: MessageRole::Tool,
            content: vec![ContentBlock::ToolResult {
                call_id: self.call_id,
                content: outcome.content,
                is_error: outcome.is_error,
                extra,
            }],
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        }
    }
}

pub(crate) struct DispatchedToolOp {
    pub(crate) operation: Operation,
    pub(crate) call_id: ToolCallId,
    pub(crate) approval_deadline: Option<LogicalTime>,
}

pub(crate) struct PendingCollabAction {
    pub(crate) call_index: usize,
    pub(crate) call_id: ToolCallId,
    pub(crate) kind: BuiltInCollabKind,
    pub(crate) canonical_arguments: Value,
    pub(crate) args_hash: String,
    pub(crate) already_approved: bool,
}

pub(crate) struct BatchAdvanceResult {
    pub(crate) dispatches: Vec<DispatchedToolOp>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<(EntryId, TranscriptEntryKind)>,
    pub(crate) next_phase: Option<RunPhase>,
    /// `true` when zero active authorization/execution/WAL work remains in the runnable frontier
    /// and at least one call is paused in `AwaitingApproval` (quiescent `WaitingApproval`).
    pub(crate) waiting_approval_quiescent: bool,
    pub(crate) waiting_agents: bool,
    pub(crate) pending_collab_action: Option<PendingCollabAction>,
    pub(crate) ready_to_commit: bool,
    pub(crate) interrupted_run: bool,
    pub(crate) abort_run: Option<String>,
}

pub(crate) struct BatchCancelResult {
    pub(crate) ops_to_cancel: Vec<(OperationId, OperationKind)>,
    pub(crate) cancelled_approval_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<TranscriptEntryKind>,
    pub(crate) aggregate_side_effect_status: SideEffectStatus,
}

pub(crate) struct BatchSteerResult {
    pub(crate) ops_to_cancel: Vec<(OperationId, OperationKind)>,
    pub(crate) cancelled_approval_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<TranscriptEntryKind>,
}

pub(crate) struct ApprovalResolutionResult {
    pub(crate) resolved: bool,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<TranscriptEntryKind>,
    pub(crate) abort_run: Option<String>,
}

pub(crate) struct ApprovalExpirationResult {
    pub(crate) expired_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<TranscriptEntryKind>,
    pub(crate) abort_run: Option<String>,
}

pub(crate) enum QuiescentApprovalRecovery {
    Preserved {
        dispatches: Vec<DispatchedToolOp>,
        events: Vec<RuntimeEventPayload>,
        wal_entries: Vec<TranscriptEntryKind>,
    },
    ExpiredAndSettled {
        events: Vec<RuntimeEventPayload>,
        wal_entries: Vec<TranscriptEntryKind>,
        reason: String,
    },
}

pub(crate) struct BatchRestoreSettleResult {
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) wal_entries: Vec<TranscriptEntryKind>,
    pub(crate) aggregate_side_effect_status: SideEffectStatus,
}

#[derive(Debug, Clone)]
pub(crate) struct ToolBatch {
    pub(crate) mode: BatchExecutionMode,
    pub(crate) items: Vec<ToolCallItem>,
    pub(crate) interrupted_by_tool: Option<usize>,
    pub(crate) assistant_entry_id: Option<EntryId>,
}

impl ToolBatch {
    pub(crate) fn new(
        calls: Vec<ToolCall>,
        tools: &[ToolSpec],
        auth_mode: ToolAuthorizationMode,
        enable_collab_tools: bool,
        assistant_entry_id: Option<EntryId>,
    ) -> Self {
        let mut all_shared = true;
        for call in &calls {
            if classify_builtin_collab_tool(&call.name).is_some() {
                all_shared = false;
                break;
            }
            match tools.iter().find(|spec| spec.name == call.name) {
                Some(spec) if !spec.sequential && !spec.interrupts_run => {}
                _ => {
                    all_shared = false;
                    break;
                }
            }
        }
        let mode = if all_shared {
            BatchExecutionMode::Shared
        } else {
            BatchExecutionMode::Sequential
        };

        let mut seen_call_ids = BTreeSet::new();
        let mut items = Vec::with_capacity(calls.len());

        for (call_index, call) in calls.into_iter().enumerate() {
            let collab_kind = classify_builtin_collab_tool(&call.name);
            let spec = if collab_kind.is_some() {
                None
            } else {
                tools.iter().find(|s| s.name == call.name)
            };
            let read_only = match collab_kind {
                Some(BuiltInCollabKind::WaitAgents) => true,
                Some(BuiltInCollabKind::SpawnAgent | BuiltInCollabKind::CloseAgent) => false,
                None => spec.is_some_and(|s| s.read_only),
            };
            let interrupts_run = if collab_kind.is_some() {
                false
            } else {
                spec.is_some_and(|s| s.interrupts_run)
            };
            let schema_version = if collab_kind.is_some() {
                Some("1.0".to_string())
            } else {
                spec.and_then(|s| s.schema_version.clone())
            };

            let state = if call.call_id.as_str().trim().is_empty() {
                ToolCallItemState::Completed {
                    outcome: ResolvedToolOutcome::error(
                        "malformed_tool_call",
                        "tool call_id must not be empty",
                        SideEffectStatus::None,
                    ),
                    event_emitted: false,
                }
            } else if !seen_call_ids.insert(call.call_id.clone()) {
                ToolCallItemState::Completed {
                    outcome: ResolvedToolOutcome::error(
                        "duplicate_tool_call_id",
                        format!("duplicate tool call_id `{}` in tool batch", call.call_id),
                        SideEffectStatus::None,
                    ),
                    event_emitted: false,
                }
            } else if collab_kind.is_some() {
                if !enable_collab_tools {
                    ToolCallItemState::Completed {
                        outcome: ResolvedToolOutcome::error(
                            "collab_tools_disabled",
                            format!(
                                "built-in collaboration tool `{}` is disabled (enable_collab_tools = false)",
                                call.name
                            ),
                            SideEffectStatus::None,
                        ),
                        event_emitted: false,
                    }
                } else {
                    match canonicalize_object_arguments(&call.arguments) {
                        Err(reason) => ToolCallItemState::Completed {
                            outcome: ResolvedToolOutcome::error(
                                "malformed_arguments",
                                reason,
                                SideEffectStatus::None,
                            ),
                            event_emitted: false,
                        },
                        Ok((canonical_arguments, args_hash)) => ToolCallItemState::PendingCollab {
                            canonical_arguments,
                            args_hash,
                        },
                    }
                }
            } else if spec.is_none() {
                ToolCallItemState::Completed {
                    outcome: ResolvedToolOutcome::error(
                        "unknown_tool",
                        format!("unknown tool `{}`", call.name),
                        SideEffectStatus::None,
                    ),
                    event_emitted: false,
                }
            } else {
                match canonicalize_object_arguments(&call.arguments) {
                    Err(reason) => ToolCallItemState::Completed {
                        outcome: ResolvedToolOutcome::error(
                            "malformed_arguments",
                            reason,
                            SideEffectStatus::None,
                        ),
                        event_emitted: false,
                    },
                    Ok((canonical_arguments, args_hash)) => match auth_mode {
                        ToolAuthorizationMode::Always => ToolCallItemState::Pending,
                        ToolAuthorizationMode::SkipInTests => ToolCallItemState::ReadyToRun {
                            canonical_arguments,
                            args_hash,
                            target_scope: None,
                            policy_version: None,
                            metadata: BTreeMap::new(),
                        },
                    },
                }
            };

            items.push(ToolCallItem {
                call_index,
                call_id: call.call_id,
                tool_name: call.name,
                raw_arguments: call.arguments,
                read_only,
                interrupts_run,
                schema_version,
                collab_kind,
                state,
            });
        }

        Self {
            mode,
            items,
            interrupted_by_tool: None,
            assistant_entry_id,
        }
    }

    pub(crate) fn active_in_flight_ops(&self) -> Vec<(OperationId, OperationKind)> {
        let mut ops = Vec::new();
        for item in &self.items {
            match &item.state {
                ToolCallItemState::Running { operation_id, .. } => {
                    ops.push((*operation_id, OperationKind::RunTool));
                }
                ToolCallItemState::Authorizing { operation_id } => {
                    ops.push((*operation_id, OperationKind::AuthorizeTool));
                }
                _ => {}
            }
        }
        ops
    }

    /// Constructs a `ToolBatch` where every returned tool call is immediately settled as
    /// `skipped_by_steer` (`side_effect_status = None`) in strict assistant call order `0..N`,
    /// used when a `Steer` arrived during `Running(AwaitModel)`.
    pub(crate) fn new_skipped_by_steer(
        calls: Vec<ToolCall>,
        tools: &[ToolSpec],
        assistant_entry_id: Option<EntryId>,
    ) -> Self {
        let mut items = Vec::with_capacity(calls.len());
        for (call_index, call) in calls.into_iter().enumerate() {
            let collab_kind = classify_builtin_collab_tool(&call.name);
            let spec = tools.iter().find(|s| s.name == call.name);
            let read_only = match collab_kind {
                Some(BuiltInCollabKind::WaitAgents) => true,
                Some(BuiltInCollabKind::SpawnAgent | BuiltInCollabKind::CloseAgent) => false,
                None => spec.is_some_and(|s| s.read_only),
            };
            let interrupts_run = if collab_kind.is_some() {
                false
            } else {
                spec.is_some_and(|s| s.interrupts_run)
            };
            let schema_version = if collab_kind.is_some() {
                Some("1.0".to_string())
            } else {
                spec.and_then(|s| s.schema_version.clone())
            };
            let outcome = ResolvedToolOutcome::error(
                "skipped_by_steer",
                "tool call skipped due to user steer",
                SideEffectStatus::None,
            );
            items.push(ToolCallItem {
                call_index,
                call_id: call.call_id,
                tool_name: call.name,
                raw_arguments: call.arguments,
                read_only,
                interrupts_run,
                schema_version,
                collab_kind,
                state: ToolCallItemState::Completed {
                    outcome,
                    event_emitted: false,
                },
            });
        }
        Self {
            mode: BatchExecutionMode::Sequential,
            items,
            interrupted_by_tool: None,
            assistant_entry_id,
        }
    }

    pub(crate) fn has_pending_approval(&self) -> bool {
        self.items
            .iter()
            .any(|item| matches!(item.state, ToolCallItemState::AwaitingApproval { .. }))
    }

    pub(crate) fn find_pending_approval(
        &self,
        operation_id: OperationId,
    ) -> Option<(&ToolCallItem, &FrozenApprovalSpec)> {
        for item in &self.items {
            if let ToolCallItemState::AwaitingApproval {
                operation_id: active_op,
                spec,
            } = &item.state
                && *active_op == operation_id
            {
                return Some((item, spec));
            }
        }
        None
    }

    pub(crate) fn pending_approvals(
        &self,
        runtime_incarnation: RuntimeIncarnation,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
    ) -> Vec<PendingApprovalView> {
        let mut views = Vec::new();
        for item in &self.items {
            if let ToolCallItemState::AwaitingApproval { operation_id, spec } = &item.state {
                views.push(PendingApprovalView {
                    thread_id: thread_id.clone(),
                    runtime_incarnation,
                    operation_id: *operation_id,
                    run_id,
                    step_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    canonical_arguments: spec.canonical_arguments.clone(),
                    args_hash: spec.args_hash.clone(),
                    schema_version: item.schema_version.clone(),
                    target_scope: spec.target_scope.clone(),
                    policy_version: spec.policy_version.clone(),
                    approval_deadline: spec.approval_deadline,
                    metadata: spec.metadata.clone(),
                });
            }
        }
        views
    }

    pub(crate) fn earliest_approval_deadline(&self) -> Option<LogicalTime> {
        let mut earliest: Option<LogicalTime> = None;
        for item in &self.items {
            if let ToolCallItemState::AwaitingApproval { spec, .. } = &item.state {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(spec.approval_deadline),
                    None => spec.approval_deadline,
                });
            }
        }
        earliest
    }

    /// Returns `true` when the batch has active/runnable work to perform or is ready to commit
    /// (meaning a `WaitingApproval` thread must wake up and acquire an execution slot).
    pub(crate) fn has_runnable_work(&self) -> bool {
        if self.interrupted_by_tool.is_some() {
            return true;
        }
        match self.mode {
            BatchExecutionMode::Sequential => {
                for item in &self.items {
                    match item.state {
                        ToolCallItemState::Completed { .. } => continue,
                        ToolCallItemState::AwaitingApproval { .. }
                        | ToolCallItemState::WaitingAgents => return false,
                        ToolCallItemState::Pending
                        | ToolCallItemState::Authorizing { .. }
                        | ToolCallItemState::PendingApprovalRequest { .. }
                        | ToolCallItemState::AwaitingWalForApproval { .. }
                        | ToolCallItemState::ReadyToRun { .. }
                        | ToolCallItemState::AwaitingWalForRunTool { .. }
                        | ToolCallItemState::Running { .. }
                        | ToolCallItemState::PendingCollab { .. }
                        | ToolCallItemState::ApprovedCollab { .. }
                        | ToolCallItemState::AwaitingWalForFork { .. }
                        | ToolCallItemState::PendingChildCreate { .. } => return true,
                    }
                }
                // All items completed -> ready to commit and dispatch next model step.
                true
            }
            BatchExecutionMode::Shared => {
                let mut any_awaiting_approval = false;
                for item in &self.items {
                    match item.state {
                        ToolCallItemState::Completed { .. } => {}
                        ToolCallItemState::AwaitingApproval { .. }
                        | ToolCallItemState::WaitingAgents => {
                            any_awaiting_approval = true;
                        }
                        ToolCallItemState::Pending
                        | ToolCallItemState::Authorizing { .. }
                        | ToolCallItemState::PendingApprovalRequest { .. }
                        | ToolCallItemState::AwaitingWalForApproval { .. }
                        | ToolCallItemState::ReadyToRun { .. }
                        | ToolCallItemState::AwaitingWalForRunTool { .. }
                        | ToolCallItemState::Running { .. }
                        | ToolCallItemState::PendingCollab { .. }
                        | ToolCallItemState::ApprovedCollab { .. }
                        | ToolCallItemState::AwaitingWalForFork { .. }
                        | ToolCallItemState::PendingChildCreate { .. } => return true,
                    }
                }
                // Runnable if all completed; quiescent if still awaiting remaining approval(s).
                !any_awaiting_approval
            }
        }
    }

    pub(crate) fn apply_authorize_result(
        &mut self,
        operation_id: OperationId,
        auth_res: AuthorizeToolOperationResult,
        now: LogicalTime,
        default_approval_timeout_ms: Option<u64>,
    ) -> Vec<RuntimeEventPayload> {
        let Some(item) = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::Authorizing {
                    operation_id: active_op
                } if active_op == operation_id
            )
        }) else {
            return Vec::new();
        };

        let mut events = Vec::new();
        match auth_res.outcome {
            Ok(ToolAuthorizationDecision::Allow {
                canonical_arguments,
                args_hash,
                target_scope,
                policy_version,
                metadata,
            }) => match canonicalize_object_arguments(&canonical_arguments) {
                Err(reason) => {
                    let outcome = ResolvedToolOutcome::error(
                        "malformed_arguments",
                        format!("authorized canonical arguments invalid: {reason}"),
                        SideEffectStatus::None,
                    );
                    events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: None,
                        reason: Some(reason),
                    });
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                Ok((_, computed_hash)) if computed_hash != args_hash => {
                    let reason = format!(
                        "JCS args_hash mismatch: expected `{computed_hash}`, got `{args_hash}`"
                    );
                    let outcome = ResolvedToolOutcome::error(
                        "args_hash_mismatch",
                        reason.clone(),
                        SideEffectStatus::None,
                    );
                    events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: Some(computed_hash),
                        reason: Some(reason),
                    });
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                Ok((canonical_value, computed_hash)) => {
                    events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Allowed,
                        args_hash: Some(computed_hash.clone()),
                        reason: None,
                    });
                    item.state = ToolCallItemState::ReadyToRun {
                        canonical_arguments: canonical_value,
                        args_hash: computed_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    };
                }
            },
            Ok(ToolAuthorizationDecision::Deny { reason, code, .. }) => {
                let err_code = code.unwrap_or_else(|| "tool_denied".to_string());
                let outcome =
                    ResolvedToolOutcome::error(err_code, reason.clone(), SideEffectStatus::None);
                events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    decision: ToolAuthorizationOutcome::Denied,
                    args_hash: None,
                    reason: Some(reason),
                });
                events.push(item.completion_event_payload(&outcome));
                item.state = ToolCallItemState::Completed {
                    outcome,
                    event_emitted: true,
                };
            }
            Ok(ToolAuthorizationDecision::RequireApproval {
                canonical_arguments,
                args_hash,
                target_scope,
                policy_version,
                approval_timeout_ms,
                on_reject,
                metadata,
            }) => {
                if policy_version.trim().is_empty() {
                    let reason = "approval policy_version must not be empty".to_string();
                    let outcome = ResolvedToolOutcome::error(
                        "invalid_approval_policy",
                        reason.clone(),
                        SideEffectStatus::None,
                    );
                    events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: None,
                        reason: Some(reason),
                    });
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                } else {
                    match canonicalize_object_arguments(&canonical_arguments) {
                        Err(reason) => {
                            let outcome = ResolvedToolOutcome::error(
                                "malformed_arguments",
                                format!("approval canonical arguments invalid: {reason}"),
                                SideEffectStatus::None,
                            );
                            events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                                call_index: item.call_index,
                                call_id: item.call_id.clone(),
                                tool_name: item.tool_name.clone(),
                                decision: ToolAuthorizationOutcome::Failed,
                                args_hash: None,
                                reason: Some(reason),
                            });
                            events.push(item.completion_event_payload(&outcome));
                            item.state = ToolCallItemState::Completed {
                                outcome,
                                event_emitted: true,
                            };
                        }
                        Ok((_, computed_hash)) if computed_hash != args_hash => {
                            let reason = format!(
                                "JCS args_hash mismatch for approval: expected `{computed_hash}`, got `{args_hash}`"
                            );
                            let outcome = ResolvedToolOutcome::error(
                                "args_hash_mismatch",
                                reason.clone(),
                                SideEffectStatus::None,
                            );
                            events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                                call_index: item.call_index,
                                call_id: item.call_id.clone(),
                                tool_name: item.tool_name.clone(),
                                decision: ToolAuthorizationOutcome::Failed,
                                args_hash: Some(computed_hash),
                                reason: Some(reason),
                            });
                            events.push(item.completion_event_payload(&outcome));
                            item.state = ToolCallItemState::Completed {
                                outcome,
                                event_emitted: true,
                            };
                        }
                        Ok((canonical_value, computed_hash)) => {
                            let timeout_ms = approval_timeout_ms
                                .or(default_approval_timeout_ms)
                                .unwrap_or(DEFAULT_APPROVAL_TIMEOUT_MS);
                            let approval_deadline = now.saturating_add_millis(timeout_ms);
                            events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                                call_index: item.call_index,
                                call_id: item.call_id.clone(),
                                tool_name: item.tool_name.clone(),
                                decision: ToolAuthorizationOutcome::ApprovalRequired,
                                args_hash: Some(computed_hash.clone()),
                                reason: None,
                            });
                            item.state = ToolCallItemState::PendingApprovalRequest {
                                spec: FrozenApprovalSpec {
                                    canonical_arguments: canonical_value,
                                    args_hash: computed_hash,
                                    target_scope,
                                    policy_version,
                                    approval_deadline,
                                    on_reject: on_reject.unwrap_or_default(),
                                    metadata,
                                },
                            };
                        }
                    }
                }
            }
            Err(op_err) => {
                // Authorization happens prior to tool execution, so tool side effects are always None.
                let outcome = ResolvedToolOutcome::error(
                    op_err.code.clone(),
                    op_err.message.clone(),
                    SideEffectStatus::None,
                );
                events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    decision: ToolAuthorizationOutcome::Failed,
                    args_hash: None,
                    reason: Some(op_err.message),
                });
                events.push(item.completion_event_payload(&outcome));
                item.state = ToolCallItemState::Completed {
                    outcome,
                    event_emitted: true,
                };
            }
        }
        events
    }

    pub(crate) fn apply_resolve_approval(
        &mut self,
        operation_id: OperationId,
        decision: ApprovalDecision,
        reason: Option<String>,
    ) -> ApprovalResolutionResult {
        let Some(item) = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::AwaitingApproval {
                    operation_id: active_op,
                    ..
                } if active_op == operation_id
            )
        }) else {
            return ApprovalResolutionResult {
                resolved: false,
                events: Vec::new(),
                wal_entries: Vec::new(),
                abort_run: None,
            };
        };

        let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
        let ToolCallItemState::AwaitingApproval { spec, .. } = old_state else {
            item.state = old_state;
            return ApprovalResolutionResult {
                resolved: false,
                events: Vec::new(),
                wal_entries: Vec::new(),
                abort_run: None,
            };
        };

        let mut events = Vec::new();
        let mut wal_entries = Vec::new();
        match decision {
            ApprovalDecision::Approve => {
                events.push(RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Approved,
                    reason: reason.clone(),
                });
                wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Approved,
                    reason,
                });
                // Use the exact frozen arguments & hash without any re-authorization or rewrite.
                if item.collab_kind.is_some() {
                    item.state = ToolCallItemState::ApprovedCollab {
                        canonical_arguments: spec.canonical_arguments,
                        args_hash: spec.args_hash,
                    };
                } else {
                    item.state = ToolCallItemState::ReadyToRun {
                        canonical_arguments: spec.canonical_arguments,
                        args_hash: spec.args_hash,
                        target_scope: spec.target_scope,
                        policy_version: Some(spec.policy_version),
                        metadata: spec.metadata,
                    };
                }
                ApprovalResolutionResult {
                    resolved: true,
                    events,
                    wal_entries,
                    abort_run: None,
                }
            }
            ApprovalDecision::Deny => {
                let deny_reason = reason
                    .clone()
                    .unwrap_or_else(|| "tool approval denied".to_string());
                let outcome = ResolvedToolOutcome::error(
                    "approval_denied",
                    deny_reason.clone(),
                    SideEffectStatus::None,
                );
                events.push(RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Denied,
                    reason: reason.clone(),
                });
                wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Denied,
                    reason,
                });
                events.push(item.completion_event_payload(&outcome));
                item.state = ToolCallItemState::Completed {
                    outcome,
                    event_emitted: true,
                };
                let abort_run = if spec.on_reject == ApprovalRejectionAction::AbortRun {
                    Some(deny_reason)
                } else {
                    None
                };
                ApprovalResolutionResult {
                    resolved: true,
                    events,
                    wal_entries,
                    abort_run,
                }
            }
        }
    }

    /// Expires every `AwaitingApproval` item whose `approval_deadline` is due (`now >= deadline`).
    pub(crate) fn expire_due_approvals(&mut self, now: LogicalTime) -> ApprovalExpirationResult {
        let mut expired_op_ids = Vec::new();
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();
        let mut abort_run: Option<String> = None;

        for item in &mut self.items {
            let is_due = matches!(
                &item.state,
                ToolCallItemState::AwaitingApproval { spec, .. } if now.is_due(spec.approval_deadline)
            );
            if !is_due {
                continue;
            }
            let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
            let ToolCallItemState::AwaitingApproval { operation_id, spec } = old_state else {
                item.state = old_state;
                continue;
            };

            expired_op_ids.push(operation_id);
            let reason = "approval deadline expired".to_string();
            let outcome = ResolvedToolOutcome::error(
                "approval_expired",
                reason.clone(),
                SideEffectStatus::None,
            );
            events.push(RuntimeEventPayload::ApprovalResolved {
                operation_id,
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                outcome: ApprovalResolutionOutcome::Expired,
                reason: Some(reason.clone()),
            });
            wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                operation_id,
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                outcome: ApprovalResolutionOutcome::Expired,
                reason: Some(reason.clone()),
            });
            events.push(item.completion_event_payload(&outcome));
            item.state = ToolCallItemState::Completed {
                outcome,
                event_emitted: true,
            };
            if spec.on_reject == ApprovalRejectionAction::AbortRun && abort_run.is_none() {
                abort_run = Some(reason);
            }
        }

        ApprovalExpirationResult {
            expired_op_ids,
            events,
            wal_entries,
            abort_run,
        }
    }

    pub(crate) fn apply_tool_result(
        &mut self,
        operation_id: OperationId,
        tool_res: ToolOperationResult,
    ) -> Option<RuntimeEventPayload> {
        let item = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::Running {
                    operation_id: active_op,
                    ..
                } if active_op == operation_id
            )
        })?;

        let outcome = match tool_res.outcome {
            Ok(content) => ResolvedToolOutcome {
                content,
                is_error: false,
                side_effect_status: if item.read_only {
                    SideEffectStatus::None
                } else {
                    SideEffectStatus::Committed
                },
                error_code: None,
            },
            Err(op_err) => {
                ResolvedToolOutcome::error(op_err.code, op_err.message, op_err.side_effect_status)
            }
        };

        let event = item.completion_event_payload(&outcome);
        let interrupts = item.interrupts_run && !outcome.is_error;
        let call_index = item.call_index;
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
        };
        if interrupts && self.interrupted_by_tool.is_none() {
            self.interrupted_by_tool = Some(call_index);
        }
        Some(event)
    }

    pub(crate) fn complete_collab_ok(
        &mut self,
        call_index: usize,
        content: Value,
        side_effect_status: SideEffectStatus,
    ) -> Option<RuntimeEventPayload> {
        let item = self.items.get_mut(call_index)?;
        let outcome = ResolvedToolOutcome {
            content,
            is_error: false,
            side_effect_status,
            error_code: None,
        };
        let event = item.completion_event_payload(&outcome);
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
        };
        Some(event)
    }

    pub(crate) fn complete_collab_err(
        &mut self,
        call_index: usize,
        code: impl Into<String>,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
    ) -> Option<RuntimeEventPayload> {
        let item = self.items.get_mut(call_index)?;
        let outcome = ResolvedToolOutcome::error(code, message, side_effect_status);
        let event = item.completion_event_payload(&outcome);
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
        };
        Some(event)
    }

    pub(crate) fn complete_waiting_agents_interrupted_by_steer(
        &mut self,
        call_index: usize,
        wait_result_json: Value,
    ) -> Option<RuntimeEventPayload> {
        let item = self.items.get_mut(call_index)?;
        if !matches!(item.state, ToolCallItemState::WaitingAgents) {
            return None;
        }
        let outcome = ResolvedToolOutcome {
            content: json!({
                "code": "interrupted_by_steer",
                "message": "wait_agents interrupted by user steer",
                "side_effect_status": "none",
                "wait_result": wait_result_json,
            }),
            is_error: true,
            side_effect_status: SideEffectStatus::None,
            error_code: Some("interrupted_by_steer".to_string()),
        };
        let event = item.completion_event_payload(&outcome);
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
        };
        Some(event)
    }

    pub(crate) fn complete_pending_child_create(
        &mut self,
        operation_id: OperationId,
        outcome: Result<Value, (String, String, SideEffectStatus)>,
    ) -> Option<RuntimeEventPayload> {
        let item = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::PendingChildCreate {
                    operation_id: active_op,
                    ..
                } if active_op == operation_id
            )
        })?;
        let resolved = match outcome {
            Ok(content) => ResolvedToolOutcome {
                content,
                is_error: false,
                side_effect_status: SideEffectStatus::Committed,
                error_code: None,
            },
            Err((code, message, side_effect_status)) => {
                ResolvedToolOutcome::error(code, message, side_effect_status)
            }
        };
        let event = item.completion_event_payload(&resolved);
        item.state = ToolCallItemState::Completed {
            outcome: resolved,
            event_emitted: true,
        };
        Some(event)
    }

    pub(crate) fn request_collab_approval(&mut self, call_index: usize, spec: FrozenApprovalSpec) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::PendingApprovalRequest { spec };
        }
    }

    pub(crate) fn set_collab_awaiting_wal_for_fork(
        &mut self,
        call_index: usize,
        required_watermark: EntryId,
        canonical_arguments: Value,
        args_hash: String,
        already_approved: bool,
    ) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::AwaitingWalForFork {
                required_watermark,
                canonical_arguments,
                args_hash,
                already_approved,
            };
        }
    }

    pub(crate) fn set_collab_pending_create(
        &mut self,
        call_index: usize,
        operation_id: OperationId,
        child_thread_id: ThreadId,
    ) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::PendingChildCreate {
                operation_id,
                child_thread_id,
            };
        }
    }

    pub(crate) fn set_collab_waiting_agents(&mut self, call_index: usize) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::WaitingAgents;
        }
    }

    /// Cancels all unresolved items in the batch for `Abort`, `run_deadline` timeout,
    /// `PersistenceFailed`, or `ApprovalRejectionAction::AbortRun`, preserving any
    /// already-completed `ToolResult`s untouched.
    pub(crate) fn settle_for_cancel(&mut self, code: &str, reason: &str) -> BatchCancelResult {
        let mut ops_to_cancel = Vec::new();
        let mut cancelled_approval_op_ids = Vec::new();
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();

        for item in &mut self.items {
            if let Some(ev) = item.emit_pending_completion_event() {
                events.push(ev);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. } => {}
                ToolCallItemState::Running { operation_id, .. } => {
                    ops_to_cancel.push((*operation_id, OperationKind::RunTool));
                    let outcome =
                        ResolvedToolOutcome::error(code, reason, SideEffectStatus::Unknown);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::Authorizing { operation_id } => {
                    ops_to_cancel.push((*operation_id, OperationKind::AuthorizeTool));
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    cancelled_approval_op_ids.push(op_id);
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingWalForApproval { operation_id, .. } => {
                    // RequestApproval was never emitted, so do not emit a public ApprovalResolved
                    // event, but append an ApprovalResolved(Aborted) WAL entry to pair with the
                    // already-appended ApprovalRequested entry in case it commits.
                    let op_id = *operation_id;
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::PendingChildCreate { .. } => {
                    // Do NOT emit Operation::Cancel for durable CreateThread/ForkThread:
                    // storage creation remains tracked until completion (OrphanCleanupPending in Ticket 10).
                    let outcome =
                        ResolvedToolOutcome::error(code, reason, SideEffectStatus::Unknown);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::Pending
                | ToolCallItemState::PendingApprovalRequest { .. }
                | ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::AwaitingWalForRunTool { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. }
                | ToolCallItemState::AwaitingWalForFork { .. }
                | ToolCallItemState::WaitingAgents => {
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
            }
        }

        let aggregate_side_effect_status = self.aggregate_side_effect_status();
        BatchCancelResult {
            ops_to_cancel,
            cancelled_approval_op_ids,
            events,
            wal_entries,
            aggregate_side_effect_status,
        }
    }

    /// Applies mid-run `Steer` interruption to the current tool batch:
    /// - Preserves already-`Completed` results and already-in-flight `Running` `RunTool`s untouched.
    /// - Cancels in-flight `Authorizing` `AuthorizeTool`s and pending `AwaitingApproval` items.
    /// - Synthesizes paired `skipped_by_steer` (`side_effect_status = None`) results for every
    ///   unstarted, authorizing, or pending-approval call.
    pub(crate) fn apply_steer(&mut self) -> BatchSteerResult {
        let mut ops_to_cancel = Vec::new();
        let mut cancelled_approval_op_ids = Vec::new();
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();

        for item in &mut self.items {
            if let Some(ev) = item.emit_pending_completion_event() {
                events.push(ev);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. }
                | ToolCallItemState::Running { .. }
                | ToolCallItemState::PendingChildCreate { .. } => {}
                ToolCallItemState::Authorizing { operation_id } => {
                    ops_to_cancel.push((*operation_id, OperationKind::AuthorizeTool));
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    cancelled_approval_op_ids.push(op_id);
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Steered,
                        reason: Some("skipped_by_steer".to_string()),
                    });
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Steered,
                        reason: Some("skipped_by_steer".to_string()),
                    });
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingWalForApproval { operation_id, .. } => {
                    // RequestApproval was never emitted, so do not emit a public ApprovalResolved
                    // event, but append an ApprovalResolved(Steered) WAL entry to pair with the
                    // already-appended ApprovalRequested entry.
                    let op_id = *operation_id;
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Steered,
                        reason: Some("skipped_by_steer".to_string()),
                    });
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::WaitingAgents => {
                    let outcome = ResolvedToolOutcome::error(
                        "interrupted_by_steer",
                        "wait_agents interrupted by user steer",
                        SideEffectStatus::None,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::Pending
                | ToolCallItemState::PendingApprovalRequest { .. }
                | ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::AwaitingWalForRunTool { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. }
                | ToolCallItemState::AwaitingWalForFork { .. } => {
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
            }
        }

        BatchSteerResult {
            ops_to_cancel,
            cancelled_approval_op_ids,
            events,
            wal_entries,
        }
    }

    pub(crate) fn to_snapshot(&self) -> ToolBatchSnapshot {
        let mode = match self.mode {
            BatchExecutionMode::Sequential => BatchExecutionModeSnapshot::Sequential,
            BatchExecutionMode::Shared => BatchExecutionModeSnapshot::Shared,
        };
        let items = self
            .items
            .iter()
            .map(|item| ToolCallItemSnapshot {
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                raw_arguments: item.raw_arguments.clone(),
                read_only: item.read_only,
                interrupts_run: item.interrupts_run,
                schema_version: item.schema_version.clone(),
                state: match &item.state {
                    ToolCallItemState::Pending => ToolCallItemStateSnapshot::Pending,
                    ToolCallItemState::Authorizing { operation_id } => {
                        ToolCallItemStateSnapshot::Authorizing {
                            operation_id: *operation_id,
                        }
                    }
                    ToolCallItemState::PendingApprovalRequest { spec } => {
                        ToolCallItemStateSnapshot::PendingApprovalRequest {
                            spec: spec.to_snapshot(),
                        }
                    }
                    ToolCallItemState::AwaitingWalForApproval {
                        operation_id,
                        required_watermark,
                        spec,
                    } => ToolCallItemStateSnapshot::AwaitingWalForApproval {
                        operation_id: *operation_id,
                        required_watermark: *required_watermark,
                        spec: spec.to_snapshot(),
                    },
                    ToolCallItemState::AwaitingApproval { operation_id, spec } => {
                        ToolCallItemStateSnapshot::AwaitingApproval {
                            operation_id: *operation_id,
                            spec: spec.to_snapshot(),
                        }
                    }
                    ToolCallItemState::ReadyToRun {
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    } => ToolCallItemStateSnapshot::ReadyToRun {
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                        target_scope: target_scope.clone(),
                        policy_version: policy_version.clone(),
                        metadata: metadata.clone(),
                    },
                    ToolCallItemState::AwaitingWalForRunTool {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    } => ToolCallItemStateSnapshot::AwaitingWalForRunTool {
                        required_watermark: *required_watermark,
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                        target_scope: target_scope.clone(),
                        policy_version: policy_version.clone(),
                        metadata: metadata.clone(),
                    },
                    ToolCallItemState::Running {
                        operation_id,
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemStateSnapshot::Running {
                        operation_id: *operation_id,
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemStateSnapshot::PendingCollab {
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemStateSnapshot::ApprovedCollab {
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::AwaitingWalForFork {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        already_approved,
                    } => ToolCallItemStateSnapshot::AwaitingWalForFork {
                        required_watermark: *required_watermark,
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                        already_approved: *already_approved,
                    },
                    ToolCallItemState::PendingChildCreate {
                        operation_id,
                        child_thread_id,
                    } => ToolCallItemStateSnapshot::PendingChildCreate {
                        operation_id: *operation_id,
                        child_thread_id: child_thread_id.clone(),
                    },
                    ToolCallItemState::WaitingAgents => ToolCallItemStateSnapshot::WaitingAgents,
                    ToolCallItemState::Completed {
                        outcome,
                        event_emitted,
                    } => ToolCallItemStateSnapshot::Completed {
                        content: outcome.content.clone(),
                        is_error: outcome.is_error,
                        side_effect_status: outcome.side_effect_status,
                        error_code: outcome.error_code.clone(),
                        event_emitted: *event_emitted,
                    },
                },
            })
            .collect();
        ToolBatchSnapshot {
            mode,
            items,
            interrupted_by_tool: self.interrupted_by_tool,
            assistant_entry_id: self.assistant_entry_id,
        }
    }

    pub(crate) fn from_snapshot(snap: ToolBatchSnapshot) -> Self {
        let mode = match snap.mode {
            BatchExecutionModeSnapshot::Sequential => BatchExecutionMode::Sequential,
            BatchExecutionModeSnapshot::Shared => BatchExecutionMode::Shared,
        };
        let items = snap
            .items
            .into_iter()
            .map(|item| {
                let collab_kind = classify_builtin_collab_tool(&item.tool_name);
                let state = match item.state {
                    ToolCallItemStateSnapshot::Pending => ToolCallItemState::Pending,
                    ToolCallItemStateSnapshot::Authorizing { operation_id } => {
                        ToolCallItemState::Authorizing { operation_id }
                    }
                    ToolCallItemStateSnapshot::PendingApprovalRequest { spec } => {
                        ToolCallItemState::PendingApprovalRequest {
                            spec: FrozenApprovalSpec::from_snapshot(spec),
                        }
                    }
                    ToolCallItemStateSnapshot::AwaitingWalForApproval {
                        operation_id,
                        required_watermark,
                        spec,
                    } => ToolCallItemState::AwaitingWalForApproval {
                        operation_id,
                        required_watermark,
                        spec: FrozenApprovalSpec::from_snapshot(spec),
                    },
                    ToolCallItemStateSnapshot::AwaitingApproval { operation_id, spec } => {
                        ToolCallItemState::AwaitingApproval {
                            operation_id,
                            spec: FrozenApprovalSpec::from_snapshot(spec),
                        }
                    }
                    ToolCallItemStateSnapshot::ReadyToRun {
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    } => ToolCallItemState::ReadyToRun {
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    },
                    ToolCallItemStateSnapshot::AwaitingWalForRunTool {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    } => ToolCallItemState::AwaitingWalForRunTool {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    },
                    ToolCallItemStateSnapshot::Running {
                        operation_id,
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::Running {
                        operation_id,
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateSnapshot::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateSnapshot::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateSnapshot::AwaitingWalForFork {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        already_approved,
                    } => ToolCallItemState::AwaitingWalForFork {
                        required_watermark,
                        canonical_arguments,
                        args_hash,
                        already_approved,
                    },
                    ToolCallItemStateSnapshot::PendingChildCreate {
                        operation_id,
                        child_thread_id,
                    } => ToolCallItemState::PendingChildCreate {
                        operation_id,
                        child_thread_id,
                    },
                    ToolCallItemStateSnapshot::WaitingAgents => ToolCallItemState::WaitingAgents,
                    ToolCallItemStateSnapshot::Completed {
                        content,
                        is_error,
                        side_effect_status,
                        error_code,
                        event_emitted,
                    } => ToolCallItemState::Completed {
                        outcome: ResolvedToolOutcome {
                            content,
                            is_error,
                            side_effect_status,
                            error_code,
                        },
                        event_emitted,
                    },
                };
                ToolCallItem {
                    call_index: item.call_index,
                    call_id: item.call_id,
                    tool_name: item.tool_name,
                    raw_arguments: item.raw_arguments,
                    read_only: item.read_only,
                    interrupts_run: item.interrupts_run,
                    schema_version: item.schema_version,
                    collab_kind,
                    state,
                }
            })
            .collect();
        Self {
            mode,
            items,
            interrupted_by_tool: snap.interrupted_by_tool,
            assistant_entry_id: snap.assistant_entry_id,
        }
    }

    /// Returns `true` ONLY when this tool batch represents a purely quiescent `WaitingApproval`
    /// pause with zero sibling in-flight `RunModel`, `AuthorizeTool`, `RunTool`, `CreateThread`,
    /// `ForkThread`, or runnable work interrupted by the crash.
    pub(crate) fn is_purely_quiescent_waiting_approval(
        &self,
        persisted_watermark: Option<EntryId>,
        has_in_flight_model: bool,
    ) -> bool {
        if has_in_flight_model || self.interrupted_by_tool.is_some() {
            return false;
        }
        let mut saw_pending_approval = false;
        match self.mode {
            BatchExecutionMode::Sequential => {
                for item in &self.items {
                    match &item.state {
                        ToolCallItemState::Completed { outcome, .. } => {
                            // Preceding items may be completed; trailing items after an
                            // approval pause may also be pre-settled (e.g. unknown_tool,
                            // malformed_arguments, duplicate_tool_call_id) with zero side effects.
                            if saw_pending_approval
                                && outcome.side_effect_status != SideEffectStatus::None
                            {
                                return false;
                            }
                        }
                        ToolCallItemState::AwaitingApproval { .. } => {
                            if saw_pending_approval {
                                return false;
                            }
                            saw_pending_approval = true;
                        }
                        ToolCallItemState::AwaitingWalForApproval {
                            required_watermark, ..
                        } if persisted_watermark.is_some_and(|wm| wm >= *required_watermark) => {
                            if saw_pending_approval {
                                return false;
                            }
                            saw_pending_approval = true;
                        }
                        ToolCallItemState::Pending
                        | ToolCallItemState::PendingCollab { .. }
                        | ToolCallItemState::ReadyToRun { .. } => {
                            if !saw_pending_approval {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                saw_pending_approval
            }
            BatchExecutionMode::Shared => {
                for item in &self.items {
                    match &item.state {
                        ToolCallItemState::Completed { .. } => {}
                        ToolCallItemState::AwaitingApproval { .. } => {
                            saw_pending_approval = true;
                        }
                        ToolCallItemState::AwaitingWalForApproval {
                            required_watermark, ..
                        } if persisted_watermark.is_some_and(|wm| wm >= *required_watermark) => {
                            saw_pending_approval = true;
                        }
                        _ => return false,
                    }
                }
                saw_pending_approval
            }
        }
    }

    /// Recovers a purely quiescent `WaitingApproval` batch during `Runtime::restore`:
    /// - Under `RestorePolicy::PreserveValidApprovals` with `now < approval_deadline`: preserves
    ///   valid frozen approvals, re-emitting `Operation::RequestApproval` + `ApprovalRequested`
    ///   with a fresh monotonic `OperationId` under the new `RuntimeIncarnation`.
    /// - Under `RestorePolicy::ExpireApprovals` or `now >= approval_deadline`: settles expired
    ///   approvals as `approval_expired` (`side_effect_status = None`) without auto-replaying work.
    pub(crate) fn recover_quiescent_approvals(
        &mut self,
        ctx: BatchExecContext<'_>,
        now: LogicalTime,
        restore_policy: RestorePolicy,
        counters: &mut IdCounters,
    ) -> QuiescentApprovalRecovery {
        let mut any_valid = false;
        let mut abort_triggered_by_expiry = false;

        for item in &self.items {
            let spec = match &item.state {
                ToolCallItemState::AwaitingApproval { spec, .. }
                | ToolCallItemState::AwaitingWalForApproval { spec, .. } => spec,
                _ => continue,
            };
            let is_expired = restore_policy == RestorePolicy::ExpireApprovals
                || now.is_due(spec.approval_deadline);
            if is_expired {
                if spec.on_reject == ApprovalRejectionAction::AbortRun {
                    abort_triggered_by_expiry = true;
                }
            } else {
                any_valid = true;
            }
        }

        let mut dispatches = Vec::new();
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();

        if any_valid && !abort_triggered_by_expiry {
            for item in &mut self.items {
                let (old_op_id, spec) =
                    match std::mem::replace(&mut item.state, ToolCallItemState::Pending) {
                        ToolCallItemState::AwaitingApproval { operation_id, spec }
                        | ToolCallItemState::AwaitingWalForApproval {
                            operation_id, spec, ..
                        } => (operation_id, spec),
                        other => {
                            item.state = other;
                            continue;
                        }
                    };
                if now.is_due(spec.approval_deadline) {
                    let reason = "approval deadline expired during restore".to_string();
                    let outcome = ResolvedToolOutcome::error(
                        "approval_expired",
                        reason.clone(),
                        SideEffectStatus::None,
                    );
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: old_op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Expired,
                        reason: Some(reason.clone()),
                    });
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: old_op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Expired,
                        reason: Some(reason),
                    });
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                } else {
                    let new_op_id = counters.alloc_operation_id();
                    emit_approval_request(
                        item,
                        ctx,
                        new_op_id,
                        &spec,
                        &mut dispatches,
                        &mut events,
                    );
                    item.state = ToolCallItemState::AwaitingApproval {
                        operation_id: new_op_id,
                        spec,
                    };
                }
            }
            QuiescentApprovalRecovery::Preserved {
                dispatches,
                events,
                wal_entries,
            }
        } else {
            let expire_reason = if restore_policy == RestorePolicy::ExpireApprovals {
                "approval expired by restore policy".to_string()
            } else {
                "approval deadline expired during restore".to_string()
            };
            for item in &mut self.items {
                if let Some(ev) = item.emit_pending_completion_event() {
                    events.push(ev);
                    continue;
                }
                match std::mem::replace(&mut item.state, ToolCallItemState::Pending) {
                    ToolCallItemState::Completed {
                        outcome,
                        event_emitted,
                    } => {
                        item.state = ToolCallItemState::Completed {
                            outcome,
                            event_emitted,
                        };
                    }
                    ToolCallItemState::AwaitingApproval { operation_id, spec }
                    | ToolCallItemState::AwaitingWalForApproval {
                        operation_id, spec, ..
                    } => {
                        let is_expired = restore_policy == RestorePolicy::ExpireApprovals
                            || now.is_due(spec.approval_deadline);
                        let (resolution_outcome, code, reason) = if is_expired {
                            (
                                ApprovalResolutionOutcome::Expired,
                                "approval_expired",
                                expire_reason.clone(),
                            )
                        } else {
                            (
                                ApprovalResolutionOutcome::Aborted,
                                "interrupted",
                                expire_reason.clone(),
                            )
                        };
                        events.push(RuntimeEventPayload::ApprovalResolved {
                            operation_id,
                            call_index: item.call_index,
                            call_id: item.call_id.clone(),
                            tool_name: item.tool_name.clone(),
                            outcome: resolution_outcome,
                            reason: Some(reason.clone()),
                        });
                        wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                            operation_id,
                            call_index: item.call_index,
                            call_id: item.call_id.clone(),
                            tool_name: item.tool_name.clone(),
                            outcome: resolution_outcome,
                            reason: Some(reason.clone()),
                        });
                        let outcome =
                            ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                        events.push(item.completion_event_payload(&outcome));
                        item.state = ToolCallItemState::Completed {
                            outcome,
                            event_emitted: true,
                        };
                    }
                    _ => {
                        let outcome = ResolvedToolOutcome::error(
                            "interrupted",
                            expire_reason.clone(),
                            SideEffectStatus::None,
                        );
                        events.push(item.completion_event_payload(&outcome));
                        item.state = ToolCallItemState::Completed {
                            outcome,
                            event_emitted: true,
                        };
                    }
                }
            }
            QuiescentApprovalRecovery::ExpiredAndSettled {
                events,
                wal_entries,
                reason: expire_reason,
            }
        }
    }

    /// Settles all unfinished items in a crashed / non-quiescent tool batch during `Runtime::restore`:
    /// - Preserves already-`Completed` results untouched.
    /// - Marks unclosed `RunTool` (and committed WAL `ToolStarted` / `PendingChildCreate` /
    ///   committed WAL `ForkThread`) as `interrupted` with `side_effect_status = Unknown`.
    /// - Marks unclosed `AuthorizeTool`, pending approvals in half-crashed mixed batches, and
    ///   unstarted calls as `interrupted` with `side_effect_status = None`.
    pub(crate) fn settle_for_restore(
        &mut self,
        persisted_watermark: Option<EntryId>,
        reason: &str,
    ) -> BatchRestoreSettleResult {
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();

        for item in &mut self.items {
            if let Some(ev) = item.emit_pending_completion_event() {
                events.push(ev);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. } => {}
                ToolCallItemState::Running { .. }
                | ToolCallItemState::PendingChildCreate { .. } => {
                    let outcome = ResolvedToolOutcome::error(
                        "interrupted",
                        reason,
                        SideEffectStatus::Unknown,
                    );
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingWalForRunTool {
                    required_watermark, ..
                }
                | ToolCallItemState::AwaitingWalForFork {
                    required_watermark, ..
                } => {
                    let se = if persisted_watermark.is_some_and(|wm| wm >= *required_watermark) {
                        SideEffectStatus::Unknown
                    } else {
                        SideEffectStatus::None
                    };
                    let outcome = ResolvedToolOutcome::error("interrupted", reason, se);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome =
                        ResolvedToolOutcome::error("interrupted", reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::AwaitingWalForApproval {
                    operation_id,
                    required_watermark,
                    ..
                } => {
                    let op_id = *operation_id;
                    if persisted_watermark.is_some_and(|wm| wm >= *required_watermark) {
                        events.push(RuntimeEventPayload::ApprovalResolved {
                            operation_id: op_id,
                            call_index: item.call_index,
                            call_id: item.call_id.clone(),
                            tool_name: item.tool_name.clone(),
                            outcome: ApprovalResolutionOutcome::Aborted,
                            reason: Some(reason.to_string()),
                        });
                    }
                    wal_entries.push(TranscriptEntryKind::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome =
                        ResolvedToolOutcome::error("interrupted", reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
                ToolCallItemState::Authorizing { .. }
                | ToolCallItemState::Pending
                | ToolCallItemState::PendingApprovalRequest { .. }
                | ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. }
                | ToolCallItemState::WaitingAgents => {
                    let outcome =
                        ResolvedToolOutcome::error("interrupted", reason, SideEffectStatus::None);
                    events.push(item.completion_event_payload(&outcome));
                    item.state = ToolCallItemState::Completed {
                        outcome,
                        event_emitted: true,
                    };
                }
            }
        }

        let aggregate_side_effect_status = self.aggregate_side_effect_status();
        BatchRestoreSettleResult {
            events,
            wal_entries,
            aggregate_side_effect_status,
        }
    }

    pub(crate) fn advance(
        &mut self,
        ctx: BatchExecContext<'_>,
        now: LogicalTime,
        is_durable: bool,
        persisted_watermark: Option<EntryId>,
        counters: &mut IdCounters,
    ) -> BatchAdvanceResult {
        let mut dispatches = Vec::new();
        let mut events = Vec::new();
        let mut wal_entries = Vec::new();
        let mut abort_run: Option<String> = None;

        // If a RunInterruptingTool has already succeeded cleanly, skip all trailing calls
        // without dispatching them so the batch can commit paired results and settle into WaitingInput.
        if let Some(interrupt_idx) = self.interrupted_by_tool {
            for item in &mut self.items {
                if item.call_index > interrupt_idx {
                    let already_emitted = matches!(
                        item.state,
                        ToolCallItemState::Completed {
                            event_emitted: true,
                            ..
                        }
                    );
                    if !already_emitted {
                        let outcome = ResolvedToolOutcome::error(
                            "skipped_by_run_interrupting_tool",
                            "skipped because a preceding RunInterruptingTool settled the run into WaitingInput",
                            SideEffectStatus::None,
                        );
                        events.push(item.completion_event_payload(&outcome));
                        item.state = ToolCallItemState::Completed {
                            outcome,
                            event_emitted: true,
                        };
                    }
                } else if let Some(ev) = item.emit_pending_completion_event() {
                    events.push(ev);
                }
            }
            return BatchAdvanceResult {
                dispatches,
                events,
                wal_entries,
                next_phase: None,
                waiting_approval_quiescent: false,
                waiting_agents: false,
                pending_collab_action: None,
                ready_to_commit: true,
                interrupted_run: true,
                abort_run: None,
            };
        }

        match self.mode {
            BatchExecutionMode::Sequential => {
                let mut next_phase = None;
                let mut waiting_approval_quiescent = false;
                let mut waiting_agents = false;
                let mut pending_collab_action = None;

                let mut state = AdvanceState {
                    now,
                    is_durable,
                    persisted_watermark,
                    counters,
                    dispatches: &mut dispatches,
                    events: &mut events,
                    wal_entries: &mut wal_entries,
                };

                for item in &mut self.items {
                    if let Some(ev) = item.emit_pending_completion_event() {
                        state.events.push(ev);
                        continue;
                    }
                    match advance_item(item, ctx, &mut state) {
                        ItemAdvanceOutcome::Completed => {}
                        ItemAdvanceOutcome::AbortRun(reason) => {
                            abort_run = Some(reason);
                            break;
                        }
                        ItemAdvanceOutcome::Authorizing => {
                            next_phase = Some(RunPhase::AwaitAuthorize);
                            break;
                        }
                        ItemAdvanceOutcome::AwaitingWal => {
                            next_phase = Some(RunPhase::AwaitingWal);
                            break;
                        }
                        ItemAdvanceOutcome::AwaitingApproval => {
                            waiting_approval_quiescent = true;
                            break;
                        }
                        ItemAdvanceOutcome::Running => {
                            next_phase = Some(RunPhase::AwaitTools);
                            break;
                        }
                        ItemAdvanceOutcome::WaitingAgents => {
                            waiting_agents = true;
                            break;
                        }
                        ItemAdvanceOutcome::NeedsCollabAction(action) => {
                            pending_collab_action = Some(action);
                            break;
                        }
                    }
                }

                let ready_to_commit = abort_run.is_none()
                    && next_phase.is_none()
                    && !waiting_approval_quiescent
                    && !waiting_agents
                    && pending_collab_action.is_none()
                    && self
                        .items
                        .iter()
                        .all(|i| matches!(i.state, ToolCallItemState::Completed { .. }));

                BatchAdvanceResult {
                    dispatches,
                    events,
                    wal_entries,
                    next_phase,
                    waiting_approval_quiescent,
                    waiting_agents,
                    pending_collab_action,
                    ready_to_commit,
                    interrupted_run: false,
                    abort_run,
                }
            }
            BatchExecutionMode::Shared => {
                let mut any_running = false;
                let mut any_authorizing = false;
                let mut any_awaiting_wal = false;
                let mut any_awaiting_approval = false;

                let mut state = AdvanceState {
                    now,
                    is_durable,
                    persisted_watermark,
                    counters,
                    dispatches: &mut dispatches,
                    events: &mut events,
                    wal_entries: &mut wal_entries,
                };

                for item in &mut self.items {
                    if let Some(ev) = item.emit_pending_completion_event() {
                        state.events.push(ev);
                        continue;
                    }
                    match advance_item(item, ctx, &mut state) {
                        ItemAdvanceOutcome::Completed => {}
                        ItemAdvanceOutcome::AbortRun(reason) => {
                            if abort_run.is_none() {
                                abort_run = Some(reason);
                            }
                        }
                        ItemAdvanceOutcome::Authorizing => {
                            any_authorizing = true;
                        }
                        ItemAdvanceOutcome::AwaitingWal => {
                            any_awaiting_wal = true;
                        }
                        ItemAdvanceOutcome::AwaitingApproval => {
                            any_awaiting_approval = true;
                        }
                        ItemAdvanceOutcome::Running => {
                            any_running = true;
                        }
                        ItemAdvanceOutcome::WaitingAgents
                        | ItemAdvanceOutcome::NeedsCollabAction(_) => {
                            // Collab tools are implicitly sequential, so Shared batches never contain them.
                        }
                    }
                }

                let next_phase = if any_awaiting_wal && !any_running && !any_authorizing {
                    Some(RunPhase::AwaitingWal)
                } else if any_running {
                    Some(RunPhase::AwaitTools)
                } else if any_authorizing {
                    Some(RunPhase::AwaitAuthorize)
                } else if any_awaiting_wal {
                    Some(RunPhase::AwaitingWal)
                } else {
                    None
                };

                let waiting_approval_quiescent =
                    abort_run.is_none() && next_phase.is_none() && any_awaiting_approval;
                let ready_to_commit = abort_run.is_none()
                    && next_phase.is_none()
                    && !waiting_approval_quiescent
                    && self
                        .items
                        .iter()
                        .all(|i| matches!(i.state, ToolCallItemState::Completed { .. }));

                BatchAdvanceResult {
                    dispatches,
                    events,
                    wal_entries,
                    next_phase,
                    waiting_approval_quiescent,
                    waiting_agents: false,
                    pending_collab_action: None,
                    ready_to_commit,
                    interrupted_run: false,
                    abort_run,
                }
            }
        }
    }

    fn aggregate_side_effect_status(&self) -> SideEffectStatus {
        let mut saw_committed = false;
        for item in &self.items {
            if let ToolCallItemState::Completed { outcome, .. } = &item.state {
                match outcome.side_effect_status {
                    SideEffectStatus::Unknown => return SideEffectStatus::Unknown,
                    SideEffectStatus::Committed => saw_committed = true,
                    SideEffectStatus::None => {}
                }
            }
        }
        if saw_committed {
            SideEffectStatus::Committed
        } else {
            SideEffectStatus::None
        }
    }
}

enum ItemAdvanceOutcome {
    Completed,
    Authorizing,
    AwaitingWal,
    AwaitingApproval,
    Running,
    WaitingAgents,
    NeedsCollabAction(PendingCollabAction),
    AbortRun(String),
}

#[derive(Clone, Copy)]
pub(crate) struct BatchExecContext<'a> {
    pub(crate) runtime_incarnation: RuntimeIncarnation,
    pub(crate) thread_id: &'a ThreadId,
    pub(crate) run_id: RunId,
    pub(crate) step_id: StepId,
}

struct AdvanceState<'a> {
    now: LogicalTime,
    is_durable: bool,
    persisted_watermark: Option<EntryId>,
    counters: &'a mut IdCounters,
    dispatches: &'a mut Vec<DispatchedToolOp>,
    events: &'a mut Vec<RuntimeEventPayload>,
    wal_entries: &'a mut Vec<(EntryId, TranscriptEntryKind)>,
}

fn advance_item(
    item: &mut ToolCallItem,
    ctx: BatchExecContext<'_>,
    state: &mut AdvanceState<'_>,
) -> ItemAdvanceOutcome {
    match &item.state {
        ToolCallItemState::Completed { .. } => ItemAdvanceOutcome::Completed,
        ToolCallItemState::Pending => {
            let op_id = state.counters.alloc_operation_id();
            let op = Operation::AuthorizeTool(AuthorizeToolOperation {
                runtime_incarnation: ctx.runtime_incarnation,
                operation_id: op_id,
                thread_id: ctx.thread_id.clone(),
                run_id: ctx.run_id,
                step_id: ctx.step_id,
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                raw_arguments: item.raw_arguments.clone(),
            });
            state.dispatches.push(DispatchedToolOp {
                operation: op,
                call_id: item.call_id.clone(),
                approval_deadline: None,
            });
            item.state = ToolCallItemState::Authorizing {
                operation_id: op_id,
            };
            ItemAdvanceOutcome::Authorizing
        }
        ToolCallItemState::Authorizing { .. } => ItemAdvanceOutcome::Authorizing,
        ToolCallItemState::PendingApprovalRequest { .. } => {
            let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
            let ToolCallItemState::PendingApprovalRequest { spec } = old_state else {
                item.state = old_state;
                return ItemAdvanceOutcome::Completed;
            };
            let op_id = state.counters.alloc_operation_id();
            if state.is_durable {
                let entry_id = state.counters.alloc_entry_id();
                state.wal_entries.push((
                    entry_id,
                    TranscriptEntryKind::ApprovalRequested {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        canonical_arguments: spec.canonical_arguments.clone(),
                        args_hash: spec.args_hash.clone(),
                        schema_version: item.schema_version.clone(),
                        target_scope: spec.target_scope.clone(),
                        policy_version: spec.policy_version.clone(),
                        approval_deadline: spec.approval_deadline,
                        on_reject: spec.on_reject,
                        metadata: spec.metadata.clone(),
                    },
                ));
                item.state = ToolCallItemState::AwaitingWalForApproval {
                    operation_id: op_id,
                    required_watermark: entry_id,
                    spec,
                };
                ItemAdvanceOutcome::AwaitingWal
            } else {
                emit_approval_request(item, ctx, op_id, &spec, state.dispatches, state.events);
                item.state = ToolCallItemState::AwaitingApproval {
                    operation_id: op_id,
                    spec,
                };
                ItemAdvanceOutcome::AwaitingApproval
            }
        }
        ToolCallItemState::AwaitingWalForApproval {
            required_watermark, ..
        } => {
            if !state
                .persisted_watermark
                .is_some_and(|wm| wm >= *required_watermark)
            {
                return ItemAdvanceOutcome::AwaitingWal;
            }
            let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
            let ToolCallItemState::AwaitingWalForApproval {
                operation_id, spec, ..
            } = old_state
            else {
                item.state = old_state;
                return ItemAdvanceOutcome::AwaitingWal;
            };
            if state.now.is_due(spec.approval_deadline) {
                let reason = "approval deadline expired".to_string();
                let outcome = ResolvedToolOutcome::error(
                    "approval_expired",
                    reason.clone(),
                    SideEffectStatus::None,
                );
                state.events.push(RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Expired,
                    reason: Some(reason.clone()),
                });
                if state.is_durable {
                    let entry_id = state.counters.alloc_entry_id();
                    state.wal_entries.push((
                        entry_id,
                        TranscriptEntryKind::ApprovalResolved {
                            operation_id,
                            call_index: item.call_index,
                            call_id: item.call_id.clone(),
                            tool_name: item.tool_name.clone(),
                            outcome: ApprovalResolutionOutcome::Expired,
                            reason: Some(reason.clone()),
                        },
                    ));
                }
                state.events.push(item.completion_event_payload(&outcome));
                item.state = ToolCallItemState::Completed {
                    outcome,
                    event_emitted: true,
                };
                if spec.on_reject == ApprovalRejectionAction::AbortRun {
                    ItemAdvanceOutcome::AbortRun(reason)
                } else {
                    ItemAdvanceOutcome::Completed
                }
            } else {
                emit_approval_request(
                    item,
                    ctx,
                    operation_id,
                    &spec,
                    state.dispatches,
                    state.events,
                );
                item.state = ToolCallItemState::AwaitingApproval { operation_id, spec };
                ItemAdvanceOutcome::AwaitingApproval
            }
        }
        ToolCallItemState::AwaitingApproval { .. } => ItemAdvanceOutcome::AwaitingApproval,
        ToolCallItemState::ReadyToRun { .. } => {
            let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
            let ToolCallItemState::ReadyToRun {
                canonical_arguments,
                args_hash,
                target_scope,
                policy_version,
                metadata,
            } = old_state
            else {
                item.state = old_state;
                return ItemAdvanceOutcome::Completed;
            };
            if state.is_durable && !item.read_only {
                let entry_id = state.counters.alloc_entry_id();
                state.wal_entries.push((
                    entry_id,
                    TranscriptEntryKind::ToolStarted {
                        call_index: item.call_index,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                        read_only: false,
                    },
                ));
                item.state = ToolCallItemState::AwaitingWalForRunTool {
                    required_watermark: entry_id,
                    canonical_arguments,
                    args_hash,
                    target_scope,
                    policy_version,
                    metadata,
                };
                ItemAdvanceOutcome::AwaitingWal
            } else {
                emit_run_tool(
                    item,
                    ctx,
                    AuthorizedToolExecSpec {
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    },
                    state.counters,
                    state.dispatches,
                );
                ItemAdvanceOutcome::Running
            }
        }
        ToolCallItemState::AwaitingWalForRunTool {
            required_watermark, ..
        } => {
            if !state
                .persisted_watermark
                .is_some_and(|wm| wm >= *required_watermark)
            {
                return ItemAdvanceOutcome::AwaitingWal;
            }
            let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
            let ToolCallItemState::AwaitingWalForRunTool {
                canonical_arguments,
                args_hash,
                target_scope,
                policy_version,
                metadata,
                ..
            } = old_state
            else {
                item.state = old_state;
                return ItemAdvanceOutcome::AwaitingWal;
            };
            emit_run_tool(
                item,
                ctx,
                AuthorizedToolExecSpec {
                    canonical_arguments,
                    args_hash,
                    target_scope,
                    policy_version,
                    metadata,
                },
                state.counters,
                state.dispatches,
            );
            ItemAdvanceOutcome::Running
        }
        ToolCallItemState::Running { .. } | ToolCallItemState::PendingChildCreate { .. } => {
            ItemAdvanceOutcome::Running
        }
        ToolCallItemState::WaitingAgents => ItemAdvanceOutcome::WaitingAgents,
        ToolCallItemState::PendingCollab {
            canonical_arguments,
            args_hash,
        } => {
            let Some(kind) = item.collab_kind else {
                return ItemAdvanceOutcome::Completed;
            };
            ItemAdvanceOutcome::NeedsCollabAction(PendingCollabAction {
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                kind,
                canonical_arguments: canonical_arguments.clone(),
                args_hash: args_hash.clone(),
                already_approved: false,
            })
        }
        ToolCallItemState::ApprovedCollab {
            canonical_arguments,
            args_hash,
        } => {
            let Some(kind) = item.collab_kind else {
                return ItemAdvanceOutcome::Completed;
            };
            ItemAdvanceOutcome::NeedsCollabAction(PendingCollabAction {
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                kind,
                canonical_arguments: canonical_arguments.clone(),
                args_hash: args_hash.clone(),
                already_approved: true,
            })
        }
        ToolCallItemState::AwaitingWalForFork {
            required_watermark,
            canonical_arguments,
            args_hash,
            already_approved,
        } => {
            if !state
                .persisted_watermark
                .is_some_and(|wm| wm >= *required_watermark)
            {
                return ItemAdvanceOutcome::AwaitingWal;
            }
            let Some(kind) = item.collab_kind else {
                return ItemAdvanceOutcome::Completed;
            };
            ItemAdvanceOutcome::NeedsCollabAction(PendingCollabAction {
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                kind,
                canonical_arguments: canonical_arguments.clone(),
                args_hash: args_hash.clone(),
                already_approved: *already_approved,
            })
        }
    }
}

struct AuthorizedToolExecSpec {
    canonical_arguments: Value,
    args_hash: String,
    target_scope: Option<String>,
    policy_version: Option<String>,
    metadata: BTreeMap<String, Value>,
}

fn emit_run_tool(
    item: &mut ToolCallItem,
    ctx: BatchExecContext<'_>,
    exec: AuthorizedToolExecSpec,
    counters: &mut IdCounters,
    dispatches: &mut Vec<DispatchedToolOp>,
) {
    let op_id = counters.alloc_operation_id();
    let op = Operation::RunTool(RunToolOperation {
        runtime_incarnation: ctx.runtime_incarnation,
        operation_id: op_id,
        thread_id: ctx.thread_id.clone(),
        run_id: ctx.run_id,
        step_id: ctx.step_id,
        call_id: item.call_id.clone(),
        tool_name: item.tool_name.clone(),
        canonical_arguments: exec.canonical_arguments.clone(),
        args_hash: exec.args_hash.clone(),
        read_only: item.read_only,
        target_scope: exec.target_scope,
        policy_version: exec.policy_version,
        metadata: exec.metadata,
    });
    dispatches.push(DispatchedToolOp {
        operation: op,
        call_id: item.call_id.clone(),
        approval_deadline: None,
    });
    item.state = ToolCallItemState::Running {
        operation_id: op_id,
        canonical_arguments: exec.canonical_arguments,
        args_hash: exec.args_hash,
    };
}

fn emit_approval_request(
    item: &ToolCallItem,
    ctx: BatchExecContext<'_>,
    operation_id: OperationId,
    spec: &FrozenApprovalSpec,
    dispatches: &mut Vec<DispatchedToolOp>,
    events: &mut Vec<RuntimeEventPayload>,
) {
    let op = Operation::RequestApproval(RequestApprovalOperation {
        runtime_incarnation: ctx.runtime_incarnation,
        operation_id,
        thread_id: ctx.thread_id.clone(),
        run_id: ctx.run_id,
        step_id: ctx.step_id,
        call_id: item.call_id.clone(),
        tool_name: item.tool_name.clone(),
        canonical_arguments: spec.canonical_arguments.clone(),
        args_hash: spec.args_hash.clone(),
        schema_version: item.schema_version.clone(),
        target_scope: spec.target_scope.clone(),
        policy_version: spec.policy_version.clone(),
        approval_deadline: spec.approval_deadline,
        metadata: spec.metadata.clone(),
    });
    dispatches.push(DispatchedToolOp {
        operation: op,
        call_id: item.call_id.clone(),
        approval_deadline: Some(spec.approval_deadline),
    });
    events.push(RuntimeEventPayload::ApprovalRequested {
        operation_id,
        call_index: item.call_index,
        call_id: item.call_id.clone(),
        tool_name: item.tool_name.clone(),
        canonical_arguments: spec.canonical_arguments.clone(),
        args_hash: spec.args_hash.clone(),
        schema_version: item.schema_version.clone(),
        target_scope: spec.target_scope.clone(),
        policy_version: spec.policy_version.clone(),
        approval_deadline: spec.approval_deadline,
        metadata: spec.metadata.clone(),
    });
}

fn build_completion_event_payload(
    call_index: usize,
    call_id: &ToolCallId,
    tool_name: &str,
    outcome: &ResolvedToolOutcome,
) -> RuntimeEventPayload {
    RuntimeEventPayload::ToolCallCompleted {
        call_index,
        call_id: call_id.clone(),
        tool_name: tool_name.to_string(),
        is_error: outcome.is_error,
        side_effect_status: outcome.side_effect_status,
        error_code: outcome.error_code.clone(),
    }
}

fn canonicalize_object_arguments(arguments: &Value) -> Result<(Value, String), String> {
    if !arguments.is_object() {
        return Err("tool arguments must be a JSON object".to_string());
    }
    let canonical_json = jcs_canonicalize_value(arguments).map_err(|err| err.to_string())?;
    let hash = sha256_hex(canonical_json.as_bytes());
    let canonical_value: Value = serde_json::from_str(&canonical_json)
        .map_err(|err| format!("failed to parse canonical JSON object: {err}"))?;
    Ok((canonical_value, hash))
}

fn side_effect_status_str(status: SideEffectStatus) -> &'static str {
    match status {
        SideEffectStatus::None => "none",
        SideEffectStatus::Unknown => "unknown",
        SideEffectStatus::Committed => "committed",
    }
}
