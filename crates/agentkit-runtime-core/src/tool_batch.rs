use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::checkpoint::{
    BatchExecutionModeCheckpoint, CheckpointExecutionFact, FrozenApprovalCheckpoint,
    RecoveryPolicy, ToolBatchCheckpoint, ToolCallItemCheckpoint, ToolCallItemStateCheckpoint,
};
use crate::collab::{BuiltInCollabKind, classify_builtin_collab_tool};
use crate::error::{SideEffectStatus, ToolFailureKind};
use crate::hash::{jcs_canonicalize_value, sha256_hex};
use crate::identity::{CallRef, CallScope, OpRef};
use crate::ids::{
    EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, StepId, ThreadId,
    ToolCallId,
};
use crate::protocol::{
    ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome, AuthorizeToolOperation,
    AuthorizeToolOperationResult, CallDisposition, CallFact, Operation, OperationKind,
    RemainingEffect, RequestApprovalOperation, RunToolOperation, RuntimeEventPayload,
    ToolAuthorizationDecision, ToolAuthorizationOutcome, ToolEvidence, ToolOperationResult,
};
use crate::types::{
    CanonicalMessage, ContentBlock, DEFAULT_APPROVAL_TIMEOUT_MS, MessageRole, PendingApprovalView,
    RunPhase, ToolAuthorizationMode, ToolCall, ToolSpec,
};

/// Exact, one-step never-started proofs supplied by the Host. Valid only for the current
/// RuntimeIncarnation and only when the proof equals the registered execution `OpRef`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NeverStartedProofs<'a> {
    runtime_incarnation: RuntimeIncarnation,
    never_started: &'a [OpRef],
}

impl<'a> NeverStartedProofs<'a> {
    pub(crate) fn new(runtime_incarnation: RuntimeIncarnation, never_started: &'a [OpRef]) -> Self {
        Self {
            runtime_incarnation,
            never_started,
        }
    }

    pub(crate) fn covers(&self, execution: &OpRef) -> bool {
        self.never_started.iter().any(|proof| {
            proof == execution
                && proof.runtime_incarnation == self.runtime_incarnation.0.to_string()
        })
    }
}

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
    fn to_checkpoint(&self) -> FrozenApprovalCheckpoint {
        FrozenApprovalCheckpoint {
            canonical_arguments: self.canonical_arguments.clone(),
            args_hash: self.args_hash.clone(),
            target_scope: self.target_scope.clone(),
            policy_version: self.policy_version.clone(),
            approval_deadline: self.approval_deadline,
            on_reject: self.on_reject,
            metadata: self.metadata.clone(),
        }
    }

    fn from_checkpoint(cp: FrozenApprovalCheckpoint) -> Self {
        Self {
            canonical_arguments: cp.canonical_arguments,
            args_hash: cp.args_hash,
            target_scope: cp.target_scope,
            policy_version: cp.policy_version,
            approval_deadline: cp.approval_deadline,
            on_reject: cp.on_reject,
            metadata: cp.metadata,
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
    /// `Operation::RequestApproval`.
    PendingApprovalRequest { spec: FrozenApprovalSpec },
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
    /// Built-in `wait_agents` is currently suspended in `ThreadStatus::WaitingAgents`.
    WaitingAgents,
    /// Settled (succeeded, failed, denied, approval_denied, approval_expired, unknown, malformed,
    /// duplicate, panic, skipped, aborted).
    Completed {
        outcome: ResolvedToolOutcome,
        event_emitted: bool,
        disposition: CallDisposition,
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
    pub(crate) call_ref: Option<CallRef>,
    pub(crate) runtime_incarnation: Option<RuntimeIncarnation>,
    /// Actual `RunTool` execution operation identity, once that intent was issued.
    pub(crate) execution: Option<OpRef>,
}

impl ToolCallItem {
    fn op_ref_with(
        &self,
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
    ) -> Option<OpRef> {
        let call_ref = self.call_ref.as_ref()?;
        Some(OpRef::new(
            call_ref.session_id.clone(),
            runtime_incarnation.0.to_string(),
            operation_id.0.to_string(),
        ))
    }

    fn op_ref(&self, operation_id: OperationId) -> Option<OpRef> {
        self.op_ref_with(self.runtime_incarnation?, operation_id)
    }

    fn completion_event_payload_with_op(
        &self,
        outcome: &ResolvedToolOutcome,
        op_ref: Option<OpRef>,
    ) -> RuntimeEventPayload {
        build_completion_event_payload(
            self.call_index,
            &self.call_id,
            &self.tool_name,
            outcome,
            self.call_ref.clone(),
            op_ref,
        )
    }

    /// Builds the paired completion event and first-settlement fact for one terminal item.
    fn settlement(
        &self,
        outcome: &ResolvedToolOutcome,
        disposition: CallDisposition,
        execution: Option<OpRef>,
        evidence: Option<&ToolEvidence>,
        synthetic_reason: Option<String>,
        event_op_ref: Option<OpRef>,
    ) -> ToolCallSettlement {
        ToolCallSettlement {
            event: self.completion_event_payload_with_op(outcome, event_op_ref),
            fact: call_fact_for_item(
                self,
                disposition,
                execution,
                evidence,
                Some(outcome),
                synthetic_reason,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_with_fact(
        &mut self,
        outcome: ResolvedToolOutcome,
        disposition: CallDisposition,
        execution: Option<OpRef>,
        evidence: Option<&ToolEvidence>,
        synthetic_reason: Option<String>,
        event_op_ref: Option<OpRef>,
        events: &mut Vec<RuntimeEventPayload>,
        call_facts: &mut Vec<CallFact>,
    ) {
        let settlement = self.settlement(
            &outcome,
            disposition,
            execution,
            evidence,
            synthetic_reason,
            event_op_ref,
        );
        events.push(settlement.event);
        call_facts.push(settlement.fact);
        self.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
            disposition,
        };
    }

    fn emit_pending_completion_event(&mut self) -> Option<ToolCallSettlement> {
        let (call_ref, execution, disposition) = (
            self.call_ref.clone(),
            self.execution.clone(),
            match &self.state {
                ToolCallItemState::Completed { disposition, .. } => *disposition,
                _ => return None,
            },
        );
        if let ToolCallItemState::Completed {
            outcome,
            event_emitted,
            disposition: stored_disposition,
        } = &mut self.state
            && !*event_emitted
        {
            *event_emitted = true;
            let outcome = outcome.clone();
            let settlement = ToolCallSettlement {
                event: build_completion_event_payload(
                    self.call_index,
                    &self.call_id,
                    &self.tool_name,
                    &outcome,
                    call_ref.clone(),
                    None,
                ),
                fact: call_fact_for_item_raw(
                    call_ref,
                    execution,
                    disposition,
                    None,
                    Some(&outcome),
                    self.read_only,
                    self.collab_kind.is_some(),
                    None,
                ),
            };
            *stored_disposition = disposition;
            return Some(settlement);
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
        if let Some(call_ref) = &self.call_ref {
            extra.insert("call_ref".to_string(), json!(call_ref));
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

#[derive(Debug, Clone)]
pub(crate) struct ToolCallSettlement {
    pub(crate) event: RuntimeEventPayload,
    pub(crate) fact: CallFact,
}

#[derive(Debug, Default)]
pub(crate) struct ToolBatchOutput {
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
}

pub(crate) struct BatchAdvanceResult {
    pub(crate) dispatches: Vec<DispatchedToolOp>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
    pub(crate) next_phase: Option<RunPhase>,
    /// `true` when zero active authorization/execution work remains in the runnable frontier
    /// and at least one call is paused in `AwaitingApproval` (quiescent `WaitingApproval`).
    pub(crate) waiting_approval_quiescent: bool,
    pub(crate) waiting_agents: bool,
    pub(crate) pending_collab_action: Option<PendingCollabAction>,
    pub(crate) ready_to_commit: bool,
    pub(crate) interrupted_run: bool,
    /// First write-pause interception reason remembered by this batch, when present.
    pub(crate) write_paused_reason: Option<String>,
    /// Aggregate side-effect status of the batch's completed items.
    pub(crate) aggregate_side_effect_status: SideEffectStatus,
}

pub(crate) struct BatchCancelResult {
    pub(crate) ops_to_cancel: Vec<(OperationId, OperationKind)>,
    pub(crate) cancelled_approval_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
    pub(crate) aggregate_side_effect_status: SideEffectStatus,
}

pub(crate) struct BatchSteerResult {
    pub(crate) ops_to_cancel: Vec<(OperationId, OperationKind)>,
    pub(crate) cancelled_approval_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
}

pub(crate) struct ApprovalResolutionResult {
    pub(crate) resolved: bool,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
    pub(crate) abort_run: Option<String>,
}

pub(crate) struct ApprovalExpirationResult {
    pub(crate) expired_op_ids: Vec<OperationId>,
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
    pub(crate) abort_run: Option<String>,
}

pub(crate) enum QuiescentApprovalRecovery {
    Preserved {
        dispatches: Vec<DispatchedToolOp>,
        events: Vec<RuntimeEventPayload>,
        call_facts: Vec<CallFact>,
    },
    ExpiredAndSettled {
        events: Vec<RuntimeEventPayload>,
        call_facts: Vec<CallFact>,
        reason: String,
    },
}

pub(crate) struct BatchRecoverSettleResult {
    pub(crate) events: Vec<RuntimeEventPayload>,
    pub(crate) call_facts: Vec<CallFact>,
    pub(crate) aggregate_side_effect_status: SideEffectStatus,
}

#[derive(Debug, Clone)]
pub(crate) struct ToolBatch {
    pub(crate) mode: BatchExecutionMode,
    pub(crate) items: Vec<ToolCallItem>,
    pub(crate) interrupted_by_tool: Option<usize>,
    pub(crate) assistant_entry_id: Option<EntryId>,
    /// Reason recorded when a proven pre-start write interception showed the task paused writes.
    /// Recovery reconstructs it from a completed item's structured `tool_write_paused` error
    /// code, so no checkpoint layout field is added.
    pub(crate) write_pause_reason: Option<String>,
}

impl ToolBatch {
    pub(crate) fn new(
        calls: Vec<ToolCall>,
        tools: &[ToolSpec],
        auth_mode: ToolAuthorizationMode,
        enable_collab_tools: bool,
        assistant_entry_id: Option<EntryId>,
        scope: &CallScope,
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
                    disposition: CallDisposition::NotStarted,
                }
            } else if !seen_call_ids.insert(call.call_id.clone()) {
                ToolCallItemState::Completed {
                    outcome: ResolvedToolOutcome::error(
                        "duplicate_tool_call_id",
                        format!("duplicate tool call_id `{}` in tool batch", call.call_id),
                        SideEffectStatus::None,
                    ),
                    event_emitted: false,
                    disposition: CallDisposition::NotStarted,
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
                        disposition: CallDisposition::NotStarted,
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
                            disposition: CallDisposition::NotStarted,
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
                    disposition: CallDisposition::NotStarted,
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
                        disposition: CallDisposition::NotStarted,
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
                call_ref: Some(scope.call_ref(call_index)),
                runtime_incarnation: Some(scope.runtime_incarnation),
                execution: None,
            });
        }

        Self {
            mode,
            items,
            interrupted_by_tool: None,
            assistant_entry_id,
            write_pause_reason: None,
        }
    }

    /// Constructs a `ToolBatch` where every returned tool call is immediately settled as
    /// `skipped_by_steer` (`side_effect_status = None`) in strict assistant call order `0..N`,
    /// used when a `Steer` arrived during `Running(AwaitModel)`.
    pub(crate) fn new_skipped_by_steer(
        calls: Vec<ToolCall>,
        tools: &[ToolSpec],
        assistant_entry_id: Option<EntryId>,
        scope: &CallScope,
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
                    disposition: CallDisposition::NotStarted,
                },
                call_ref: Some(scope.call_ref(call_index)),
                runtime_incarnation: Some(scope.runtime_incarnation),
                execution: None,
            });
        }
        Self {
            mode: BatchExecutionMode::Sequential,
            items,
            interrupted_by_tool: None,
            assistant_entry_id,
            write_pause_reason: None,
        }
    }

    /// Re-attaches the runtime identity to a batch loaded from a checkpoint. Old operations keep
    /// the incarnation they were issued under; new operations record the current one explicitly.
    pub(crate) fn bind_call_scope(&mut self, scope: &CallScope) {
        for item in &mut self.items {
            if item.call_ref.is_none() {
                item.call_ref = Some(scope.call_ref(item.call_index));
            }
            item.runtime_incarnation = Some(scope.runtime_incarnation);
        }
    }

    /// Restores retained execution operation identities for completed active-batch items
    /// represented as v3 `CheckpointExecutionFact`s. Missing facts stay missing; they are
    /// never borrowed from authorization or approval operations.
    pub(crate) fn apply_execution_facts(
        &mut self,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
        facts: &[CheckpointExecutionFact],
    ) {
        for item in &mut self.items {
            if item.execution.is_some()
                || !matches!(item.state, ToolCallItemState::Completed { .. })
            {
                continue;
            }
            if let Some(fact) = facts.iter().find(|fact| {
                fact.thread_id == *thread_id
                    && fact.run_id == run_id
                    && fact.step_id == step_id
                    && fact.call_index == item.call_index
            }) {
                item.execution = item.op_ref(fact.execution_id);
            }
        }
    }

    /// Execution operation ids of completed active-batch items, for v3 checkpoint writing.
    pub(crate) fn completed_execution_ids(&self) -> Vec<(usize, OperationId)> {
        self.items
            .iter()
            .filter_map(|item| {
                if !matches!(item.state, ToolCallItemState::Completed { .. }) {
                    return None;
                }
                let execution = item.execution.as_ref()?;
                let operation_id = execution.operation_id.parse::<u64>().ok()?;
                Some((item.call_index, OperationId(operation_id)))
            })
            .collect()
    }

    /// `CallRef` of the batch item currently bound to `operation_id`, when it has one.
    pub(crate) fn call_ref_for_operation(&self, operation_id: OperationId) -> Option<CallRef> {
        self.items.iter().find_map(|item| {
            let active = match &item.state {
                ToolCallItemState::Authorizing { operation_id: id }
                | ToolCallItemState::AwaitingApproval {
                    operation_id: id, ..
                }
                | ToolCallItemState::Running {
                    operation_id: id, ..
                } => *id == operation_id,
                _ => false,
            };
            if active { item.call_ref.clone() } else { None }
        })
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
                    call_ref: item.call_ref.clone(),
                    op_ref: item.op_ref_with(runtime_incarnation, *operation_id),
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
                        | ToolCallItemState::ReadyToRun { .. }
                        | ToolCallItemState::Running { .. }
                        | ToolCallItemState::PendingCollab { .. }
                        | ToolCallItemState::ApprovedCollab { .. } => return true,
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
                        | ToolCallItemState::ReadyToRun { .. }
                        | ToolCallItemState::Running { .. }
                        | ToolCallItemState::PendingCollab { .. }
                        | ToolCallItemState::ApprovedCollab { .. } => return true,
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
    ) -> ToolBatchOutput {
        let Some(item) = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::Authorizing {
                    operation_id: active_op
                } if active_op == operation_id
            )
        }) else {
            return ToolBatchOutput::default();
        };

        let call_ref = item.call_ref.clone();
        let op_ref = item.op_ref(operation_id);
        let mut events = Vec::new();
        let mut call_facts = Vec::new();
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
                        call_ref: call_ref.clone(),
                        op_ref: op_ref.clone(),
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: None,
                        reason: Some(reason),
                    });
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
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
                        call_ref: call_ref.clone(),
                        op_ref: op_ref.clone(),
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: Some(computed_hash),
                        reason: Some(reason),
                    });
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                Ok((canonical_value, computed_hash)) => {
                    events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                        call_index: item.call_index,
                        call_ref: call_ref.clone(),
                        op_ref: op_ref.clone(),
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
                    call_ref: call_ref.clone(),
                    op_ref: op_ref.clone(),
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    decision: ToolAuthorizationOutcome::Denied,
                    args_hash: None,
                    reason: Some(reason),
                });
                item.complete_with_fact(
                    outcome,
                    CallDisposition::NotStarted,
                    None,
                    None,
                    None,
                    None,
                    &mut events,
                    &mut call_facts,
                );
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
                        call_ref: call_ref.clone(),
                        op_ref: op_ref.clone(),
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        decision: ToolAuthorizationOutcome::Failed,
                        args_hash: None,
                        reason: Some(reason),
                    });
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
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
                                call_ref: call_ref.clone(),
                                op_ref: op_ref.clone(),
                                call_id: item.call_id.clone(),
                                tool_name: item.tool_name.clone(),
                                decision: ToolAuthorizationOutcome::Failed,
                                args_hash: None,
                                reason: Some(reason),
                            });
                            item.complete_with_fact(
                                outcome,
                                CallDisposition::NotStarted,
                                None,
                                None,
                                None,
                                None,
                                &mut events,
                                &mut call_facts,
                            );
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
                                call_ref: call_ref.clone(),
                                op_ref: op_ref.clone(),
                                call_id: item.call_id.clone(),
                                tool_name: item.tool_name.clone(),
                                decision: ToolAuthorizationOutcome::Failed,
                                args_hash: Some(computed_hash),
                                reason: Some(reason),
                            });
                            item.complete_with_fact(
                                outcome,
                                CallDisposition::NotStarted,
                                None,
                                None,
                                None,
                                None,
                                &mut events,
                                &mut call_facts,
                            );
                        }
                        Ok((canonical_value, computed_hash)) => {
                            let timeout_ms = approval_timeout_ms
                                .or(default_approval_timeout_ms)
                                .unwrap_or(DEFAULT_APPROVAL_TIMEOUT_MS);
                            let approval_deadline = now.saturating_add_millis(timeout_ms);
                            events.push(RuntimeEventPayload::ToolAuthorizationResolved {
                                call_index: item.call_index,
                                call_ref: call_ref.clone(),
                                op_ref: op_ref.clone(),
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
                    call_ref: call_ref.clone(),
                    op_ref: op_ref.clone(),
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    decision: ToolAuthorizationOutcome::Failed,
                    args_hash: None,
                    reason: Some(op_err.message),
                });
                item.complete_with_fact(
                    outcome,
                    CallDisposition::NotStarted,
                    None,
                    None,
                    None,
                    None,
                    &mut events,
                    &mut call_facts,
                );
            }
        }
        ToolBatchOutput { events, call_facts }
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
                call_facts: Vec::new(),
                abort_run: None,
            };
        };

        let call_ref = item.call_ref.clone();
        let op_ref = item.op_ref(operation_id);
        let old_state = std::mem::replace(&mut item.state, ToolCallItemState::Pending);
        let ToolCallItemState::AwaitingApproval { spec, .. } = old_state else {
            item.state = old_state;
            return ApprovalResolutionResult {
                resolved: false,
                events: Vec::new(),
                call_facts: Vec::new(),
                abort_run: None,
            };
        };

        let mut events = Vec::new();
        let mut call_facts = Vec::new();
        match decision {
            ApprovalDecision::Approve => {
                events.push(RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: item.call_index,
                    call_ref: call_ref.clone(),
                    op_ref: op_ref.clone(),
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Approved,
                    reason: reason.clone(),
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
                    call_facts,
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
                    call_ref: call_ref.clone(),
                    op_ref: op_ref.clone(),
                    call_id: item.call_id.clone(),
                    tool_name: item.tool_name.clone(),
                    outcome: ApprovalResolutionOutcome::Denied,
                    reason: reason.clone(),
                });
                item.complete_with_fact(
                    outcome,
                    CallDisposition::NotStarted,
                    None,
                    None,
                    None,
                    None,
                    &mut events,
                    &mut call_facts,
                );
                let abort_run = if spec.on_reject == ApprovalRejectionAction::AbortRun {
                    Some(deny_reason)
                } else {
                    None
                };
                ApprovalResolutionResult {
                    resolved: true,
                    events,
                    call_facts,
                    abort_run,
                }
            }
        }
    }

    /// Expires every `AwaitingApproval` item whose `approval_deadline` is due (`now >= deadline`).
    pub(crate) fn expire_due_approvals(&mut self, now: LogicalTime) -> ApprovalExpirationResult {
        let mut expired_op_ids = Vec::new();
        let mut events = Vec::new();
        let mut call_facts = Vec::new();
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
            let call_ref = item.call_ref.clone();
            let op_ref = item.op_ref(operation_id);
            let reason = "approval deadline expired".to_string();
            let outcome = ResolvedToolOutcome::error(
                "approval_expired",
                reason.clone(),
                SideEffectStatus::None,
            );
            events.push(RuntimeEventPayload::ApprovalResolved {
                operation_id,
                call_index: item.call_index,
                call_ref: call_ref.clone(),
                op_ref: op_ref.clone(),
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                outcome: ApprovalResolutionOutcome::Expired,
                reason: Some(reason.clone()),
            });
            item.complete_with_fact(
                outcome,
                CallDisposition::NotStarted,
                None,
                None,
                None,
                None,
                &mut events,
                &mut call_facts,
            );
            if spec.on_reject == ApprovalRejectionAction::AbortRun && abort_run.is_none() {
                abort_run = Some(reason);
            }
        }

        ApprovalExpirationResult {
            expired_op_ids,
            events,
            call_facts,
            abort_run,
        }
    }

    pub(crate) fn apply_tool_result(
        &mut self,
        operation_id: OperationId,
        tool_res: ToolOperationResult,
        proofs: NeverStartedProofs<'_>,
    ) -> Option<ToolCallSettlement> {
        let item = self.items.iter_mut().find(|item| {
            matches!(
                item.state,
                ToolCallItemState::Running {
                    operation_id: active_op,
                    ..
                } if active_op == operation_id
            )
        })?;

        let ToolOperationResult {
            outcome,
            evidence,
            background: _background,
        } = tool_res;
        let write_pause_message = match &outcome {
            Err(error) if !item.read_only && error.is_write_paused_not_started() => {
                Some(error.message.clone())
            }
            _ => None,
        };
        let explicit_not_started = matches!(
            &outcome,
            Err(error) if error.is_tool_not_started() || error.is_write_paused_not_started()
        );
        let event_op_ref = item.op_ref(operation_id);
        let execution = item.execution.clone().or_else(|| event_op_ref.clone());
        item.execution = execution.clone();
        let proven_not_started = explicit_not_started
            && execution
                .as_ref()
                .is_some_and(|execution| proofs.covers(execution));
        let outcome = match outcome {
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

        let disposition = if proven_not_started {
            CallDisposition::NotStarted
        } else if outcome.is_error {
            CallDisposition::ReturnedError
        } else {
            CallDisposition::ReturnedOk
        };
        let settlement = item.settlement(
            &outcome,
            disposition,
            execution,
            if proven_not_started {
                None
            } else {
                evidence.as_ref()
            },
            None,
            event_op_ref,
        );
        let interrupts = item.interrupts_run && !outcome.is_error;
        let call_index = item.call_index;
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
            disposition,
        };
        if interrupts && self.interrupted_by_tool.is_none() {
            self.interrupted_by_tool = Some(call_index);
        }
        if proven_not_started
            && let Some(reason) = write_pause_message
            && self.write_pause_reason.is_none()
        {
            self.write_pause_reason = Some(reason);
        }
        Some(settlement)
    }

    pub(crate) fn write_pause_reason(&self) -> Option<String> {
        self.write_pause_reason.clone()
    }

    pub(crate) fn complete_collab_ok(
        &mut self,
        call_index: usize,
        content: Value,
        side_effect_status: SideEffectStatus,
    ) -> Option<ToolCallSettlement> {
        let item = self.items.get_mut(call_index)?;
        let outcome = ResolvedToolOutcome {
            content,
            is_error: false,
            side_effect_status,
            error_code: None,
        };
        let settlement = item.settlement(
            &outcome,
            CallDisposition::ReturnedOk,
            None,
            None,
            None,
            None,
        );
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
            disposition: CallDisposition::ReturnedOk,
        };
        Some(settlement)
    }

    pub(crate) fn complete_collab_err(
        &mut self,
        call_index: usize,
        code: impl Into<String>,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
    ) -> Option<ToolCallSettlement> {
        let item = self.items.get_mut(call_index)?;
        let outcome = ResolvedToolOutcome::error(code, message, side_effect_status);
        let settlement = item.settlement(
            &outcome,
            CallDisposition::ReturnedError,
            None,
            None,
            None,
            None,
        );
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
            disposition: CallDisposition::ReturnedError,
        };
        Some(settlement)
    }

    pub(crate) fn complete_waiting_agents_interrupted_by_steer(
        &mut self,
        call_index: usize,
        wait_result_json: Value,
    ) -> Option<ToolCallSettlement> {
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
        let settlement = item.settlement(
            &outcome,
            CallDisposition::Interrupted,
            None,
            None,
            Some("wait_agents interrupted by user steer".to_string()),
            None,
        );
        item.state = ToolCallItemState::Completed {
            outcome,
            event_emitted: true,
            disposition: CallDisposition::Interrupted,
        };
        Some(settlement)
    }

    pub(crate) fn request_collab_approval(&mut self, call_index: usize, spec: FrozenApprovalSpec) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::PendingApprovalRequest { spec };
        }
    }

    pub(crate) fn set_collab_waiting_agents(&mut self, call_index: usize) {
        if let Some(item) = self.items.get_mut(call_index) {
            item.state = ToolCallItemState::WaitingAgents;
        }
    }

    /// Cancels all unresolved items in the batch for `Abort`, `Steer`, `CloseThread`, a
    /// run timeout, or `ApprovalRejectionAction::AbortRun`, preserving any
    /// already-completed `ToolResult`s untouched.
    pub(crate) fn settle_for_cancel(
        &mut self,
        code: &str,
        reason: &str,
        proofs: NeverStartedProofs<'_>,
    ) -> BatchCancelResult {
        let mut ops_to_cancel = Vec::new();
        let mut cancelled_approval_op_ids = Vec::new();
        let mut events = Vec::new();
        let mut call_facts = Vec::new();

        for item in &mut self.items {
            if let Some(settlement) = item.emit_pending_completion_event() {
                events.push(settlement.event);
                call_facts.push(settlement.fact);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. } => {}
                ToolCallItemState::Running { operation_id, .. } => {
                    let operation_id = *operation_id;
                    ops_to_cancel.push((operation_id, OperationKind::RunTool));
                    let event_op_ref = item.op_ref(operation_id);
                    let execution = item.execution.clone().or_else(|| event_op_ref.clone());
                    item.execution = execution.clone();
                    let proven_not_started = execution
                        .as_ref()
                        .is_some_and(|execution| proofs.covers(execution));
                    if proven_not_started {
                        let outcome =
                            ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                        item.complete_with_fact(
                            outcome,
                            CallDisposition::NotStarted,
                            execution,
                            None,
                            None,
                            event_op_ref,
                            &mut events,
                            &mut call_facts,
                        );
                    } else {
                        let outcome =
                            ResolvedToolOutcome::error(code, reason, SideEffectStatus::Unknown);
                        item.complete_with_fact(
                            outcome,
                            CallDisposition::Interrupted,
                            execution,
                            None,
                            Some(reason.to_string()),
                            event_op_ref,
                            &mut events,
                            &mut call_facts,
                        );
                    }
                }
                ToolCallItemState::Authorizing { operation_id } => {
                    ops_to_cancel.push((*operation_id, OperationKind::AuthorizeTool));
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    let call_ref = item.call_ref.clone();
                    let op_ref = item.op_ref(op_id);
                    cancelled_approval_op_ids.push(op_id);
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_ref,
                        op_ref,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::Pending
                | ToolCallItemState::PendingApprovalRequest { .. }
                | ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. }
                | ToolCallItemState::WaitingAgents => {
                    let outcome = ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
            }
        }

        let aggregate_side_effect_status = self.aggregate_side_effect_status();
        BatchCancelResult {
            ops_to_cancel,
            cancelled_approval_op_ids,
            events,
            call_facts,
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
        let mut call_facts = Vec::new();

        for item in &mut self.items {
            if let Some(settlement) = item.emit_pending_completion_event() {
                events.push(settlement.event);
                call_facts.push(settlement.fact);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. } | ToolCallItemState::Running { .. } => {}
                ToolCallItemState::Authorizing { operation_id } => {
                    ops_to_cancel.push((*operation_id, OperationKind::AuthorizeTool));
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    let call_ref = item.call_ref.clone();
                    let op_ref = item.op_ref(op_id);
                    cancelled_approval_op_ids.push(op_id);
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_ref,
                        op_ref,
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
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::WaitingAgents => {
                    let outcome = ResolvedToolOutcome::error(
                        "interrupted_by_steer",
                        "wait_agents interrupted by user steer",
                        SideEffectStatus::None,
                    );
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::Interrupted,
                        None,
                        None,
                        Some("wait_agents interrupted by user steer".to_string()),
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::Pending
                | ToolCallItemState::PendingApprovalRequest { .. }
                | ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. } => {
                    let outcome = ResolvedToolOutcome::error(
                        "skipped_by_steer",
                        "tool call skipped due to user steer",
                        SideEffectStatus::None,
                    );
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
            }
        }

        BatchSteerResult {
            ops_to_cancel,
            cancelled_approval_op_ids,
            events,
            call_facts,
        }
    }

    pub(crate) fn to_checkpoint(&self) -> ToolBatchCheckpoint {
        let mode = match self.mode {
            BatchExecutionMode::Sequential => BatchExecutionModeCheckpoint::Sequential,
            BatchExecutionMode::Shared => BatchExecutionModeCheckpoint::Shared,
        };
        let items = self
            .items
            .iter()
            .map(|item| ToolCallItemCheckpoint {
                call_index: item.call_index,
                call_id: item.call_id.clone(),
                tool_name: item.tool_name.clone(),
                raw_arguments: item.raw_arguments.clone(),
                read_only: item.read_only,
                interrupts_run: item.interrupts_run,
                schema_version: item.schema_version.clone(),
                state: match &item.state {
                    ToolCallItemState::Pending => ToolCallItemStateCheckpoint::Pending,
                    ToolCallItemState::Authorizing { operation_id } => {
                        ToolCallItemStateCheckpoint::Authorizing {
                            operation_id: *operation_id,
                        }
                    }
                    ToolCallItemState::PendingApprovalRequest { spec } => {
                        ToolCallItemStateCheckpoint::PendingApprovalRequest {
                            spec: spec.to_checkpoint(),
                        }
                    }
                    ToolCallItemState::AwaitingApproval { operation_id, spec } => {
                        ToolCallItemStateCheckpoint::AwaitingApproval {
                            operation_id: *operation_id,
                            spec: spec.to_checkpoint(),
                        }
                    }
                    ToolCallItemState::ReadyToRun {
                        canonical_arguments,
                        args_hash,
                        target_scope,
                        policy_version,
                        metadata,
                    } => ToolCallItemStateCheckpoint::ReadyToRun {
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
                    } => ToolCallItemStateCheckpoint::Running {
                        operation_id: *operation_id,
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemStateCheckpoint::PendingCollab {
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemStateCheckpoint::ApprovedCollab {
                        canonical_arguments: canonical_arguments.clone(),
                        args_hash: args_hash.clone(),
                    },
                    ToolCallItemState::WaitingAgents => ToolCallItemStateCheckpoint::WaitingAgents,
                    ToolCallItemState::Completed {
                        outcome,
                        event_emitted,
                        ..
                    } => ToolCallItemStateCheckpoint::Completed {
                        content: outcome.content.clone(),
                        is_error: outcome.is_error,
                        side_effect_status: outcome.side_effect_status,
                        error_code: outcome.error_code.clone(),
                        event_emitted: *event_emitted,
                    },
                },
            })
            .collect();
        ToolBatchCheckpoint {
            mode,
            items,
            interrupted_by_tool: self.interrupted_by_tool,
            assistant_entry_id: self.assistant_entry_id,
        }
    }

    pub(crate) fn from_checkpoint(cp: ToolBatchCheckpoint) -> Self {
        let mode = match cp.mode {
            BatchExecutionModeCheckpoint::Sequential => BatchExecutionMode::Sequential,
            BatchExecutionModeCheckpoint::Shared => BatchExecutionMode::Shared,
        };
        let items: Vec<ToolCallItem> = cp
            .items
            .into_iter()
            .map(|item| {
                let collab_kind = classify_builtin_collab_tool(&item.tool_name);
                let state = match item.state {
                    ToolCallItemStateCheckpoint::Pending => ToolCallItemState::Pending,
                    ToolCallItemStateCheckpoint::Authorizing { operation_id } => {
                        ToolCallItemState::Authorizing { operation_id }
                    }
                    ToolCallItemStateCheckpoint::PendingApprovalRequest { spec } => {
                        ToolCallItemState::PendingApprovalRequest {
                            spec: FrozenApprovalSpec::from_checkpoint(spec),
                        }
                    }
                    ToolCallItemStateCheckpoint::AwaitingApproval { operation_id, spec } => {
                        ToolCallItemState::AwaitingApproval {
                            operation_id,
                            spec: FrozenApprovalSpec::from_checkpoint(spec),
                        }
                    }
                    ToolCallItemStateCheckpoint::ReadyToRun {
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
                    ToolCallItemStateCheckpoint::Running {
                        operation_id,
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::Running {
                        operation_id,
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateCheckpoint::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::PendingCollab {
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateCheckpoint::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    } => ToolCallItemState::ApprovedCollab {
                        canonical_arguments,
                        args_hash,
                    },
                    ToolCallItemStateCheckpoint::WaitingAgents => ToolCallItemState::WaitingAgents,
                    ToolCallItemStateCheckpoint::Completed {
                        content,
                        is_error,
                        side_effect_status,
                        error_code,
                        event_emitted,
                    } => {
                        let outcome = ResolvedToolOutcome {
                            content,
                            is_error,
                            side_effect_status,
                            error_code,
                        };
                        let disposition = legacy_completed_disposition(&outcome, event_emitted);
                        ToolCallItemState::Completed {
                            outcome,
                            event_emitted,
                            disposition,
                        }
                    }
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
                    call_ref: None,
                    runtime_incarnation: None,
                    execution: None,
                }
            })
            .collect();
        let write_pause_reason = items.iter().find_map(|item| match &item.state {
            ToolCallItemState::Completed { outcome, .. }
                if outcome.error_code.as_deref() == Some(ToolFailureKind::WritePaused.code()) =>
            {
                Some(
                    outcome
                        .content
                        .get("message")
                        .and_then(Value::as_str)
                        .filter(|message| !message.trim().is_empty())
                        .unwrap_or("task writes paused")
                        .to_string(),
                )
            }
            _ => None,
        });
        Self {
            mode,
            items,
            interrupted_by_tool: cp.interrupted_by_tool,
            assistant_entry_id: cp.assistant_entry_id,
            write_pause_reason,
        }
    }

    /// Returns `true` ONLY when this tool batch represents a purely quiescent `WaitingApproval`
    /// pause with zero sibling in-flight `RunModel`, `AuthorizeTool`, or `RunTool` work and zero
    /// runnable work interrupted by the crash.
    pub(crate) fn is_purely_quiescent_waiting_approval(&self, has_in_flight_model: bool) -> bool {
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
                        _ => return false,
                    }
                }
                saw_pending_approval
            }
        }
    }

    /// Recovers a purely quiescent `WaitingApproval` batch during `Runtime::recover`:
    /// - Under `RecoveryPolicy::PreserveValidApprovals` with `now < approval_deadline`: preserves
    ///   valid frozen approvals, re-emitting `Operation::RequestApproval` + `ApprovalRequested`
    ///   with a fresh monotonic `OperationId` under the new `RuntimeIncarnation`.
    /// - Under `RecoveryPolicy::ExpireApprovals` or `now >= approval_deadline`: settles expired
    ///   approvals as `approval_expired` (`side_effect_status = None`) without auto-replaying work.
    pub(crate) fn recover_quiescent_approvals(
        &mut self,
        ctx: BatchExecContext<'_>,
        now: LogicalTime,
        recovery_policy: RecoveryPolicy,
        counters: &mut IdCounters,
    ) -> QuiescentApprovalRecovery {
        let mut any_valid = false;
        let mut abort_triggered_by_expiry = false;

        for item in &self.items {
            let spec = match &item.state {
                ToolCallItemState::AwaitingApproval { spec, .. } => spec,
                _ => continue,
            };
            let is_expired = recovery_policy == RecoveryPolicy::ExpireApprovals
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
        let mut call_facts = Vec::new();

        if any_valid && !abort_triggered_by_expiry {
            for item in &mut self.items {
                let (old_op_id, spec) =
                    match std::mem::replace(&mut item.state, ToolCallItemState::Pending) {
                        ToolCallItemState::AwaitingApproval { operation_id, spec } => {
                            (operation_id, spec)
                        }
                        other => {
                            item.state = other;
                            continue;
                        }
                    };
                if now.is_due(spec.approval_deadline) {
                    let call_ref = item.call_ref.clone();
                    let op_ref = item.op_ref(old_op_id);
                    let reason = "approval deadline expired during recover".to_string();
                    let outcome = ResolvedToolOutcome::error(
                        "approval_expired",
                        reason.clone(),
                        SideEffectStatus::None,
                    );
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: old_op_id,
                        call_index: item.call_index,
                        call_ref: call_ref.clone(),
                        op_ref: op_ref.clone(),
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Expired,
                        reason: Some(reason.clone()),
                    });
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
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
                    item.runtime_incarnation = Some(ctx.runtime_incarnation);
                    item.state = ToolCallItemState::AwaitingApproval {
                        operation_id: new_op_id,
                        spec,
                    };
                }
            }
            QuiescentApprovalRecovery::Preserved {
                dispatches,
                events,
                call_facts,
            }
        } else {
            let expire_reason = if recovery_policy == RecoveryPolicy::ExpireApprovals {
                "approval expired by recovery policy".to_string()
            } else {
                "approval deadline expired during recover".to_string()
            };
            for item in &mut self.items {
                if let Some(settlement) = item.emit_pending_completion_event() {
                    events.push(settlement.event);
                    call_facts.push(settlement.fact);
                    continue;
                }
                match std::mem::replace(&mut item.state, ToolCallItemState::Pending) {
                    ToolCallItemState::Completed {
                        outcome,
                        event_emitted,
                        disposition,
                    } => {
                        item.state = ToolCallItemState::Completed {
                            outcome,
                            event_emitted,
                            disposition,
                        };
                    }
                    ToolCallItemState::AwaitingApproval { operation_id, spec } => {
                        let call_ref = item.call_ref.clone();
                        let op_ref = item.op_ref(operation_id);
                        let is_expired = recovery_policy == RecoveryPolicy::ExpireApprovals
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
                            call_ref: call_ref.clone(),
                            op_ref: op_ref.clone(),
                            call_id: item.call_id.clone(),
                            tool_name: item.tool_name.clone(),
                            outcome: resolution_outcome,
                            reason: Some(reason.clone()),
                        });
                        let outcome =
                            ResolvedToolOutcome::error(code, reason, SideEffectStatus::None);
                        item.complete_with_fact(
                            outcome,
                            CallDisposition::NotStarted,
                            None,
                            None,
                            None,
                            None,
                            &mut events,
                            &mut call_facts,
                        );
                    }
                    _ => {
                        let outcome = ResolvedToolOutcome::error(
                            "interrupted",
                            expire_reason.clone(),
                            SideEffectStatus::None,
                        );
                        item.complete_with_fact(
                            outcome,
                            CallDisposition::NotStarted,
                            None,
                            None,
                            None,
                            None,
                            &mut events,
                            &mut call_facts,
                        );
                    }
                }
            }
            QuiescentApprovalRecovery::ExpiredAndSettled {
                events,
                call_facts,
                reason: expire_reason,
            }
        }
    }

    /// Settles all unfinished items in a crashed / non-quiescent tool batch during `Runtime::recover`:
    /// - Preserves already-`Completed` results untouched.
    /// - Marks unclosed `RunTool` as `interrupted` with `side_effect_status = Unknown` (the tool
    ///   may have produced external side effects before the crash).
    /// - Marks unclosed `AuthorizeTool`, pending approvals in half-crashed mixed batches, and
    ///   unstarted calls as `interrupted` with `side_effect_status = None`.
    pub(crate) fn settle_for_recover(&mut self, reason: &str) -> BatchRecoverSettleResult {
        let mut events = Vec::new();
        let mut call_facts = Vec::new();

        for item in &mut self.items {
            if let Some(settlement) = item.emit_pending_completion_event() {
                events.push(settlement.event);
                call_facts.push(settlement.fact);
                continue;
            }
            match &item.state {
                ToolCallItemState::Completed { .. } => {}
                ToolCallItemState::Running { operation_id, .. } => {
                    let operation_id = *operation_id;
                    let outcome = ResolvedToolOutcome::error(
                        "interrupted",
                        reason,
                        SideEffectStatus::Unknown,
                    );
                    let event_op_ref = item.op_ref(operation_id);
                    let execution = item.execution.clone().or_else(|| event_op_ref.clone());
                    item.execution = execution.clone();
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::Interrupted,
                        execution,
                        None,
                        Some(reason.to_string()),
                        event_op_ref,
                        &mut events,
                        &mut call_facts,
                    );
                }
                ToolCallItemState::AwaitingApproval { operation_id, .. } => {
                    let op_id = *operation_id;
                    let call_ref = item.call_ref.clone();
                    let op_ref = item.op_ref(op_id);
                    events.push(RuntimeEventPayload::ApprovalResolved {
                        operation_id: op_id,
                        call_index: item.call_index,
                        call_ref,
                        op_ref,
                        call_id: item.call_id.clone(),
                        tool_name: item.tool_name.clone(),
                        outcome: ApprovalResolutionOutcome::Aborted,
                        reason: Some(reason.to_string()),
                    });
                    let outcome =
                        ResolvedToolOutcome::error("interrupted", reason, SideEffectStatus::None);
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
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
                    item.complete_with_fact(
                        outcome,
                        CallDisposition::NotStarted,
                        None,
                        None,
                        None,
                        None,
                        &mut events,
                        &mut call_facts,
                    );
                }
            }
        }

        let aggregate_side_effect_status = self.aggregate_side_effect_status();
        BatchRecoverSettleResult {
            events,
            call_facts,
            aggregate_side_effect_status,
        }
    }

    pub(crate) fn advance(
        &mut self,
        ctx: BatchExecContext<'_>,
        counters: &mut IdCounters,
    ) -> BatchAdvanceResult {
        let mut dispatches = Vec::new();
        let mut events = Vec::new();
        let mut call_facts = Vec::new();
        let pause_reason = self.write_pause_reason.clone();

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
                        item.complete_with_fact(
                            outcome,
                            CallDisposition::NotStarted,
                            None,
                            None,
                            None,
                            None,
                            &mut events,
                            &mut call_facts,
                        );
                    }
                } else if let Some(settlement) = item.emit_pending_completion_event() {
                    events.push(settlement.event);
                    call_facts.push(settlement.fact);
                }
            }
            return BatchAdvanceResult {
                dispatches,
                events,
                call_facts,
                next_phase: None,
                waiting_approval_quiescent: false,
                waiting_agents: false,
                pending_collab_action: None,
                ready_to_commit: true,
                interrupted_run: true,
                write_paused_reason: pause_reason,
                aggregate_side_effect_status: self.aggregate_side_effect_status(),
            };
        }

        match self.mode {
            BatchExecutionMode::Sequential => {
                let mut next_phase = None;
                let mut waiting_approval_quiescent = false;
                let mut waiting_agents = false;
                let mut pending_collab_action = None;

                let mut state = AdvanceState {
                    counters,
                    dispatches: &mut dispatches,
                    events: &mut events,
                };

                for item in &mut self.items {
                    if let Some(settlement) = item.emit_pending_completion_event() {
                        state.events.push(settlement.event);
                        call_facts.push(settlement.fact);
                        continue;
                    }
                    if let Some(reason) = pause_reason.as_deref()
                        && block_unstarted_write_for_pause(
                            item,
                            reason,
                            &mut *state.events,
                            &mut call_facts,
                        )
                    {
                        continue;
                    }
                    match advance_item(item, ctx, &mut state) {
                        ItemAdvanceOutcome::Completed => {}
                        ItemAdvanceOutcome::Authorizing => {
                            next_phase = Some(RunPhase::AwaitAuthorize);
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

                let ready_to_commit = next_phase.is_none()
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
                    call_facts,
                    next_phase,
                    waiting_approval_quiescent,
                    waiting_agents,
                    pending_collab_action,
                    ready_to_commit,
                    interrupted_run: false,
                    write_paused_reason: pause_reason,
                    aggregate_side_effect_status: self.aggregate_side_effect_status(),
                }
            }
            BatchExecutionMode::Shared => {
                let mut any_running = false;
                let mut any_authorizing = false;
                let mut any_awaiting_approval = false;

                let mut state = AdvanceState {
                    counters,
                    dispatches: &mut dispatches,
                    events: &mut events,
                };

                for item in &mut self.items {
                    if let Some(settlement) = item.emit_pending_completion_event() {
                        state.events.push(settlement.event);
                        call_facts.push(settlement.fact);
                        continue;
                    }
                    if let Some(reason) = pause_reason.as_deref()
                        && block_unstarted_write_for_pause(
                            item,
                            reason,
                            &mut *state.events,
                            &mut call_facts,
                        )
                    {
                        continue;
                    }
                    match advance_item(item, ctx, &mut state) {
                        ItemAdvanceOutcome::Completed => {}
                        ItemAdvanceOutcome::Authorizing => {
                            any_authorizing = true;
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

                let next_phase = if any_running {
                    Some(RunPhase::AwaitTools)
                } else if any_authorizing {
                    Some(RunPhase::AwaitAuthorize)
                } else {
                    None
                };

                let waiting_approval_quiescent = next_phase.is_none() && any_awaiting_approval;
                let ready_to_commit = next_phase.is_none()
                    && !waiting_approval_quiescent
                    && self
                        .items
                        .iter()
                        .all(|i| matches!(i.state, ToolCallItemState::Completed { .. }));

                BatchAdvanceResult {
                    dispatches,
                    events,
                    call_facts,
                    next_phase,
                    waiting_approval_quiescent,
                    waiting_agents: false,
                    pending_collab_action: None,
                    ready_to_commit,
                    interrupted_run: false,
                    write_paused_reason: pause_reason,
                    aggregate_side_effect_status: self.aggregate_side_effect_status(),
                }
            }
        }
    }

    pub(crate) fn aggregate_side_effect_status(&self) -> SideEffectStatus {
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
    AwaitingApproval,
    Running,
    WaitingAgents,
    NeedsCollabAction(PendingCollabAction),
}

#[derive(Clone, Copy)]
pub(crate) struct BatchExecContext<'a> {
    pub(crate) runtime_incarnation: RuntimeIncarnation,
    pub(crate) thread_id: &'a ThreadId,
    pub(crate) run_id: RunId,
    pub(crate) step_id: StepId,
}

struct AdvanceState<'a> {
    counters: &'a mut IdCounters,
    dispatches: &'a mut Vec<DispatchedToolOp>,
    events: &'a mut Vec<RuntimeEventPayload>,
}

fn block_unstarted_write_for_pause(
    item: &mut ToolCallItem,
    pause_reason: &str,
    events: &mut Vec<RuntimeEventPayload>,
    call_facts: &mut Vec<CallFact>,
) -> bool {
    if item.read_only
        || !matches!(
            item.state,
            ToolCallItemState::ReadyToRun { .. }
                | ToolCallItemState::PendingCollab { .. }
                | ToolCallItemState::ApprovedCollab { .. }
        )
    {
        return false;
    }
    let outcome = ResolvedToolOutcome::error(
        ToolFailureKind::WritePaused.code(),
        pause_reason,
        SideEffectStatus::None,
    );
    item.complete_with_fact(
        outcome,
        CallDisposition::NotStarted,
        None,
        None,
        None,
        None,
        events,
        call_facts,
    );
    true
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
            item.runtime_incarnation = Some(ctx.runtime_incarnation);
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
            emit_approval_request(item, ctx, op_id, &spec, state.dispatches, state.events);
            item.runtime_incarnation = Some(ctx.runtime_incarnation);
            item.state = ToolCallItemState::AwaitingApproval {
                operation_id: op_id,
                spec,
            };
            ItemAdvanceOutcome::AwaitingApproval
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
        ToolCallItemState::Running { .. } => ItemAdvanceOutcome::Running,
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
    let execution = item.op_ref_with(ctx.runtime_incarnation, op_id);
    dispatches.push(DispatchedToolOp {
        operation: op,
        call_id: item.call_id.clone(),
        approval_deadline: None,
    });
    item.runtime_incarnation = Some(ctx.runtime_incarnation);
    item.execution = execution;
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
        call_ref: item.call_ref.clone(),
        op_ref: item.op_ref_with(ctx.runtime_incarnation, operation_id),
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
    call_ref: Option<CallRef>,
    op_ref: Option<OpRef>,
) -> RuntimeEventPayload {
    RuntimeEventPayload::ToolCallCompleted {
        call_index,
        call_id: call_id.clone(),
        tool_name: tool_name.to_string(),
        is_error: outcome.is_error,
        side_effect_status: outcome.side_effect_status,
        error_code: outcome.error_code.clone(),
        call_ref,
        op_ref,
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

fn call_fact_for_item(
    item: &ToolCallItem,
    disposition: CallDisposition,
    execution: Option<OpRef>,
    evidence: Option<&ToolEvidence>,
    outcome: Option<&ResolvedToolOutcome>,
    synthetic_reason: Option<String>,
) -> CallFact {
    call_fact_for_item_raw(
        item.call_ref.clone(),
        execution,
        disposition,
        evidence,
        outcome,
        item.read_only,
        item.collab_kind.is_some(),
        synthetic_reason,
    )
}

#[allow(clippy::too_many_arguments)]
fn call_fact_for_item_raw(
    call: Option<CallRef>,
    execution: Option<OpRef>,
    disposition: CallDisposition,
    evidence: Option<&ToolEvidence>,
    outcome: Option<&ResolvedToolOutcome>,
    read_only: bool,
    is_collab: bool,
    synthetic_reason: Option<String>,
) -> CallFact {
    let call = call.expect("settled tool call must carry a CallRef");
    let (
        source,
        remote_id,
        consumed_background_job_id,
        verified_refs,
        remaining_effect,
        unknown_scope,
        uncertainty_reason,
    ) = if let Some(evidence) = evidence {
        // A Host may describe an unknown remaining scope without also spelling out the
        // enum; an explicit unknown_scope still means Unknown rather than proven None.
        let remaining_effect = if evidence.remaining_effect == RemainingEffect::None
            && evidence.unknown_scope.is_some()
        {
            RemainingEffect::Unknown
        } else {
            evidence.remaining_effect
        };
        let reason = evidence.uncertainty_reason.clone().or_else(|| {
            if remaining_effect == RemainingEffect::Unknown {
                synthetic_reason.clone()
            } else {
                None
            }
        });
        (
            evidence.source.clone(),
            evidence.remote_id.clone(),
            evidence.consumed_background_job_id.clone(),
            evidence.verified_refs.clone(),
            remaining_effect,
            evidence.unknown_scope.clone(),
            reason,
        )
    } else {
        let side_effect_status = outcome
            .map(|outcome| outcome.side_effect_status)
            .unwrap_or(SideEffectStatus::None);
        let error_code = outcome.and_then(|outcome| outcome.error_code.clone());
        match disposition {
            CallDisposition::NotStarted => (
                None,
                None,
                None,
                Vec::new(),
                RemainingEffect::None,
                None,
                None,
            ),
            CallDisposition::ReturnedOk => {
                let remaining = if read_only || is_collab {
                    RemainingEffect::None
                } else {
                    RemainingEffect::Unverified
                };
                (None, None, None, Vec::new(), remaining, None, None)
            }
            CallDisposition::ReturnedError => {
                if read_only || is_collab {
                    (
                        None,
                        None,
                        None,
                        Vec::new(),
                        RemainingEffect::None,
                        None,
                        None,
                    )
                } else if side_effect_status == SideEffectStatus::Unknown {
                    let reason = synthetic_reason.or(error_code);
                    (
                        None,
                        None,
                        None,
                        Vec::new(),
                        RemainingEffect::Unknown,
                        None,
                        reason,
                    )
                } else {
                    (
                        None,
                        None,
                        None,
                        Vec::new(),
                        RemainingEffect::Unverified,
                        None,
                        None,
                    )
                }
            }
            CallDisposition::Interrupted => {
                if read_only || is_collab {
                    (
                        None,
                        None,
                        None,
                        Vec::new(),
                        RemainingEffect::None,
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        None,
                        None,
                        Vec::new(),
                        RemainingEffect::Unknown,
                        None,
                        synthetic_reason,
                    )
                }
            }
        }
    };
    CallFact {
        call,
        execution,
        disposition,
        source,
        remote_id,
        consumed_background_job_id,
        verified_refs,
        remaining_effect,
        unknown_scope,
        uncertainty_reason,
    }
}

fn legacy_completed_disposition(
    outcome: &ResolvedToolOutcome,
    event_emitted: bool,
) -> CallDisposition {
    if !event_emitted
        && matches!(
            outcome.error_code.as_deref(),
            Some(
                "malformed_tool_call"
                    | "duplicate_tool_call_id"
                    | "collab_tools_disabled"
                    | "malformed_arguments"
                    | "unknown_tool"
                    | "skipped_by_steer"
            )
        )
    {
        return CallDisposition::NotStarted;
    }
    if outcome.is_error {
        if outcome.side_effect_status == SideEffectStatus::Unknown
            && matches!(
                outcome.error_code.as_deref(),
                Some("interrupted" | "interrupted_by_steer" | "aborted" | "timeout")
            )
        {
            CallDisposition::Interrupted
        } else if matches!(
            outcome.error_code.as_deref(),
            Some(
                "tool_denied"
                    | "approval_denied"
                    | "approval_expired"
                    | "skipped_by_steer"
                    | "skipped_by_run_interrupting_tool"
                    | "malformed_arguments"
                    | "unknown_tool"
                    | "duplicate_tool_call_id"
            )
        ) {
            CallDisposition::NotStarted
        } else {
            CallDisposition::ReturnedError
        }
    } else {
        CallDisposition::ReturnedOk
    }
}

fn side_effect_status_str(status: SideEffectStatus) -> &'static str {
    match status {
        SideEffectStatus::None => "none",
        SideEffectStatus::Unknown => "unknown",
        SideEffectStatus::Committed => "committed",
    }
}
