use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{Value, json};

use crate::collab::{
    ActiveWait, BuiltInCollabKind, ChildNotice, CloseAgentArgs, OrphanCleanupPhase,
    PendingCreateState, SPAWN_APPROVAL_POLICY_VERSION, SpawnAgentArgs, SpawnMode, WaitAgentsArgs,
    WaitMode, WaitOutcomeStatus, WaitResult, WaitSource, WaitTargetSnapshot, effective_model_tools,
    extract_final_assistant_text, extract_safe_fork_seed, is_wakeable_for_wait,
};
use crate::compaction::{
    CompactionReason, plan_compaction, project_model_messages as project_compacted_messages,
};
use crate::error::{
    CoreError, ModelFailureKind, OperationError, OperationErrorKind, SideEffectStatus,
    StorageFailureKind,
};
use crate::ids::{
    CheckpointId, CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId,
    RuntimeIncarnation, StepId, ThreadId, ToolCallId,
};
use crate::protocol::{
    AbortCommand, ApprovalRejectionAction, AuthorizeToolOperationResult, CancelOperation,
    CloseThreadCommand, CommandAck, CompactCommand, CompactContextOperation,
    CompactionOperationResult, ConvergeClosingThreadsCommand, CreateThreadOperation,
    DeleteThreadOperation, FollowUpCommand, ForkThreadOperation, IgnoredResultReason,
    LoadThreadOperation, LoadThreadOperationResult, ModelOperationResult, Operation, OperationKind,
    OperationResult, OperationResultPayload, PersistCommitBatchOperation, PromptCommand,
    ResolveApprovalCommand, RunModelOperation, RunOutcome, RuntimeCommand, RuntimeEvent,
    RuntimeEventPayload, SetSystemPromptCommand, SteerCommand, StepOutput, ToolOperationResult,
    WaitCommand,
};
use crate::snapshot::{
    ActiveCompactionSnapshot, ActiveRunSnapshot, ActiveWaitSnapshot, PendingCreateSnapshot,
    QueuedUserInputSnapshot, RestorePolicy, RuntimeSnapshot, SCHEMA_VERSION, ThreadSnapshot,
    WaitSourceSnapshot,
};
use crate::tool_batch::{
    FrozenApprovalSpec, PendingCollabAction, QuiescentApprovalRecovery, ToolBatch,
};
use crate::types::{
    AttachThreadSpec, CanonicalMessage, ColdThreadSpec, CommitBatch, ContentBlock,
    DEFAULT_APPROVAL_TIMEOUT_MS, DirtyCut, DurabilityClass, GraphView, MessageRole,
    PendingApprovalView, PersistenceMode, RunPhase, RuntimeConfig, SystemPrompt, ThreadStatus,
    ThreadSummary, ThreadView, TranscriptEntry, TranscriptEntryKind, validate_thread_id,
};

mod admission;
mod approval;
mod close;
mod collab;
mod compaction;
mod deadlines;
mod persist;
mod restore;
mod tools;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IssuedOpStatus {
    Active,
    Completed,
    Cancelled,
    TimedOut,
}

#[derive(Debug, Clone)]
struct IssuedOperationRecord {
    kind: OperationKind,
    thread_id: ThreadId,
    run_id: Option<RunId>,
    step_id: Option<StepId>,
    call_id: Option<ToolCallId>,
    attempt: Option<u32>,
    approval_deadline: Option<LogicalTime>,
    source_leaf_id: Option<EntryId>,
    context_hash: Option<String>,
    status: IssuedOpStatus,
}

impl IssuedOperationRecord {
    fn active(kind: OperationKind, thread_id: ThreadId) -> Self {
        Self {
            kind,
            thread_id,
            run_id: None,
            step_id: None,
            call_id: None,
            attempt: None,
            approval_deadline: None,
            source_leaf_id: None,
            context_hash: None,
            status: IssuedOpStatus::Active,
        }
    }

    fn with_run_step(mut self, run_id: Option<RunId>, step_id: Option<StepId>) -> Self {
        self.run_id = run_id;
        self.step_id = step_id;
        self
    }

    fn with_call_id(mut self, call_id: Option<ToolCallId>) -> Self {
        self.call_id = call_id;
        self
    }

    fn with_attempt(mut self, attempt: Option<u32>) -> Self {
        self.attempt = attempt;
        self
    }

    fn with_approval_deadline(mut self, approval_deadline: Option<LogicalTime>) -> Self {
        self.approval_deadline = approval_deadline;
        self
    }
}

struct CancelOpRequest<'a> {
    thread_id: &'a ThreadId,
    run_id: Option<RunId>,
    step_id: Option<StepId>,
    target_operation_id: OperationId,
    target_operation_kind: OperationKind,
    target_status: IssuedOpStatus,
    reason: Option<String>,
}

#[derive(Clone, Copy)]
struct RunStepContext<'a> {
    thread_id: &'a ThreadId,
    run_id: RunId,
    step_id: StepId,
    trigger_cmd: &'a CommandId,
    now: LogicalTime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunTimeoutState {
    None,
    Active { deadline: LogicalTime },
    Paused { remaining_ms: u64 },
}

impl RunTimeoutState {
    fn new_paused(run_timeout_ms: Option<u64>) -> Self {
        match run_timeout_ms {
            Some(ms) => Self::Paused { remaining_ms: ms },
            None => Self::None,
        }
    }

    fn active_deadline(self) -> Option<LogicalTime> {
        match self {
            Self::Active { deadline } => Some(deadline),
            Self::None | Self::Paused { .. } => None,
        }
    }

    fn pause(&mut self, now: LogicalTime) {
        if let Self::Active { deadline } = *self {
            let remaining_ms = deadline.as_millis().saturating_sub(now.as_millis());
            *self = Self::Paused { remaining_ms };
        }
    }

    fn remaining_ms_at(self, now: LogicalTime) -> Option<u64> {
        match self {
            Self::None => None,
            Self::Paused { remaining_ms } => Some(remaining_ms),
            Self::Active { deadline } => Some(deadline.as_millis().saturating_sub(now.as_millis())),
        }
    }

    fn resume(&mut self, now: LogicalTime) {
        if let Self::Paused { remaining_ms } = *self {
            *self = Self::Active {
                deadline: now.saturating_add_millis(remaining_ms),
            };
        }
    }
}

#[derive(Debug, Clone)]
struct InFlightPersist {
    operation_id: OperationId,
    checkpoint_id: CheckpointId,
    primary_tid: ThreadId,
    watermarks: Vec<(ThreadId, Option<EntryId>)>,
    had_snapshot_dirty: bool,
}

#[derive(Debug, Clone)]
struct PersistRetryState {
    failed_attempts: u32,
    retry_at: Option<LogicalTime>,
    affected_threads: BTreeSet<ThreadId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollabActionProgress {
    ReAdvance { spawned_run: bool },
    Suspended { released_slot: bool },
}

#[derive(Debug, Clone)]
struct QueuedUserInput {
    command_id: CommandId,
    content: Vec<ContentBlock>,
}

#[derive(Debug, Clone)]
struct ActiveRun {
    run_id: RunId,
    step_id: StepId,
    trigger_command_id: CommandId,
    phase: RunPhase,
    holds_slot: bool,
    attempt: u32,
    overflow_compactions: u32,
    active_model_op_id: Option<OperationId>,
    model_deadline: Option<LogicalTime>,
    run_timeout: RunTimeoutState,
    retry_at: Option<LogicalTime>,
    needs_model_dispatch: bool,
    tool_batch: Option<ToolBatch>,
    pending_steers: VecDeque<QueuedUserInput>,
    pending_follow_ups: VecDeque<QueuedUserInput>,
}

impl ActiveRun {
    fn to_snapshot(&self, now: LogicalTime) -> ActiveRunSnapshot {
        ActiveRunSnapshot {
            run_id: self.run_id,
            step_id: self.step_id,
            trigger_command_id: self.trigger_command_id.clone(),
            phase: self.phase,
            attempt: self.attempt,
            overflow_compactions: self.overflow_compactions,
            has_in_flight_model: self.active_model_op_id.is_some(),
            run_timeout_remaining_ms: self.run_timeout.remaining_ms_at(now),
            tool_batch: self.tool_batch.as_ref().map(ToolBatch::to_snapshot),
            pending_steers: self
                .pending_steers
                .iter()
                .map(|q| QueuedUserInputSnapshot {
                    command_id: q.command_id.clone(),
                    content: q.content.clone(),
                })
                .collect(),
            pending_follow_ups: self
                .pending_follow_ups
                .iter()
                .map(|q| QueuedUserInputSnapshot {
                    command_id: q.command_id.clone(),
                    content: q.content.clone(),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveCompaction {
    operation_id: OperationId,
    source_leaf_id: EntryId,
    context_hash: String,
    reason: CompactionReason,
    first_kept_entry_id: Option<EntryId>,
    pinned_system_prompt: Option<SystemPrompt>,
    trigger_command_id: Option<CommandId>,
    deadline: Option<LogicalTime>,
    suspended_run: Option<ActiveRun>,
    queued_prompts: VecDeque<PromptCommand>,
    return_status_on_idle: ThreadStatus,
}

#[derive(Debug, Clone)]
struct ThreadState {
    thread_id: ThreadId,
    parent_thread_id: Option<ThreadId>,
    persistence_mode: PersistenceMode,
    status: ThreadStatus,
    system_prompt: Option<SystemPrompt>,
    transcript: Vec<TranscriptEntry>,
    leaf_id: Option<EntryId>,
    persisted_watermark: Option<EntryId>,
    loaded: bool,
    active_load_op_id: Option<OperationId>,
    pending_load_prompt: Option<PromptCommand>,
    pending_create: Option<PendingCreateState>,
    orphan_cleanup: Option<OrphanCleanupPhase>,
    closing_deadline: Option<LogicalTime>,
    create_failure_error: Option<OperationError>,
    active_wait: Option<ActiveWait>,
    pending_child_notices: VecDeque<ChildNotice>,
    suppress_parent_notify: bool,
    last_run_id: Option<RunId>,
    last_run_outcome: Option<RunOutcome>,
    active_run: Option<ActiveRun>,
    active_compaction: Option<ActiveCompaction>,
    queued_prompts: VecDeque<PromptCommand>,
}

impl ThreadState {
    fn dirty_cut(&self) -> Option<DirtyCut> {
        if self.persistence_mode != PersistenceMode::Durable
            || !self.loaded
            || matches!(
                self.status,
                ThreadStatus::PendingCreate | ThreadStatus::OrphanCleanupPending
            )
        {
            return None;
        }
        if self.leaf_id == self.persisted_watermark {
            return None;
        }
        let entries: Vec<TranscriptEntry> = match self.persisted_watermark {
            None => self.transcript.clone(),
            Some(wm) => self
                .transcript
                .iter()
                .filter(|entry| entry.entry_id > wm)
                .cloned()
                .collect(),
        };
        if entries.is_empty() {
            return None;
        }
        Some(DirtyCut {
            thread_id: self.thread_id.clone(),
            previous_watermark: self.persisted_watermark,
            new_watermark: self.leaf_id,
            leaf_id: self.leaf_id,
            entries,
        })
    }

    fn project_model_messages(&self) -> Vec<CanonicalMessage> {
        project_compacted_messages(&self.transcript, self.system_prompt.as_ref())
    }

    fn has_pending_approval(&self) -> bool {
        self.active_run
            .as_ref()
            .and_then(|r| r.tool_batch.as_ref())
            .is_some_and(ToolBatch::has_pending_approval)
    }

    fn pending_approvals(
        &self,
        runtime_incarnation: RuntimeIncarnation,
    ) -> Vec<PendingApprovalView> {
        let Some(run) = &self.active_run else {
            return Vec::new();
        };
        let Some(batch) = &run.tool_batch else {
            return Vec::new();
        };
        batch.pending_approvals(
            runtime_incarnation,
            &self.thread_id,
            run.run_id,
            run.step_id,
        )
    }

    fn to_view(&self, runtime_incarnation: RuntimeIncarnation) -> ThreadView {
        ThreadView {
            thread_id: self.thread_id.clone(),
            parent_thread_id: self.parent_thread_id.clone(),
            persistence_mode: self.persistence_mode,
            status: self.status,
            run_phase: if self.status == ThreadStatus::Running {
                self.active_run.as_ref().map(|r| r.phase)
            } else {
                None
            },
            active_run_id: self.active_run.as_ref().map(|r| r.run_id),
            active_step_id: self.active_run.as_ref().map(|r| r.step_id),
            system_prompt: self.system_prompt.clone(),
            leaf_id: self.leaf_id,
            persisted_watermark: self.persisted_watermark,
            entry_count: self.transcript.len(),
            transcript: self.transcript.clone(),
            loaded: self.loaded,
            pending_approvals: self.pending_approvals(runtime_incarnation),
            active_wait: self.active_wait.as_ref().map(ActiveWait::to_view),
            pending_child_notices: self.pending_child_notices.iter().cloned().collect(),
            last_run_outcome: self.last_run_outcome.clone(),
        }
    }

    fn to_snapshot(&self, now: LogicalTime) -> ThreadSnapshot {
        let active_wait = self.active_wait.as_ref().map(|w| ActiveWaitSnapshot {
            source: match &w.source {
                WaitSource::ToolCall {
                    call_index,
                    call_id,
                    run_id,
                    step_id,
                    trigger_command_id,
                } => WaitSourceSnapshot::ToolCall {
                    call_index: *call_index,
                    call_id: call_id.clone(),
                    run_id: *run_id,
                    step_id: *step_id,
                    trigger_command_id: trigger_command_id.clone(),
                },
                WaitSource::Command { command_id } => WaitSourceSnapshot::Command {
                    command_id: command_id.clone(),
                },
            },
            targets: w.targets.clone(),
            mode: w.mode,
            deadline: w.deadline,
        });
        let active_compaction = self
            .active_compaction
            .as_ref()
            .map(|c| ActiveCompactionSnapshot {
                operation_id: c.operation_id,
                source_leaf_id: c.source_leaf_id,
                context_hash: c.context_hash.clone(),
                reason: c.reason,
                trigger_command_id: c.trigger_command_id.clone(),
                suspended_run: c.suspended_run.as_ref().map(|r| r.to_snapshot(now)),
                queued_prompts: c.queued_prompts.iter().cloned().collect(),
                return_status_on_idle: c.return_status_on_idle,
            });
        let pending_create = self
            .pending_create
            .as_ref()
            .map(|pc| PendingCreateSnapshot {
                parent_thread_id: pc.parent_thread_id.clone(),
                parent_run_id: pc.parent_run_id,
                parent_step_id: pc.parent_step_id,
                parent_call_id: pc.parent_call_id.clone(),
                spawn_mode: pc.spawn_mode,
                queued_prompt: pc.queued_prompt.clone(),
            });

        ThreadSnapshot {
            thread_id: self.thread_id.clone(),
            parent_thread_id: self.parent_thread_id.clone(),
            persistence_mode: self.persistence_mode,
            status: self.status,
            system_prompt: self.system_prompt.clone(),
            leaf_id: self.leaf_id,
            persisted_watermark: self.persisted_watermark,
            loaded: self.loaded,
            suppress_parent_notify: self.suppress_parent_notify,
            last_run_id: self.last_run_id,
            last_run_outcome: self.last_run_outcome.clone(),
            pending_child_notices: self.pending_child_notices.iter().cloned().collect(),
            queued_prompts: self.queued_prompts.iter().cloned().collect(),
            active_run: self.active_run.as_ref().map(|r| r.to_snapshot(now)),
            active_wait,
            active_compaction,
            pending_create,
            pending_load_prompt: self.pending_load_prompt.clone(),
        }
    }
}

/// Deterministic, single-writer Sans-I/O state machine governing thread lifecycles, runs,
/// retries, and recovery without performing external I/O or invoking user callbacks.
#[derive(Debug, Clone)]
pub struct Runtime {
    config: RuntimeConfig,
    runtime_incarnation: RuntimeIncarnation,
    last_logical_time: LogicalTime,
    counters: IdCounters,
    known_thread_ids: BTreeSet<ThreadId>,
    threads: BTreeMap<ThreadId, ThreadState>,
    disk_orphan_cleanups: BTreeMap<ThreadId, OrphanCleanupPhase>,
    issued_ops: BTreeMap<OperationId, IssuedOperationRecord>,
    in_flight_persist: Option<InFlightPersist>,
    persist_retry: Option<PersistRetryState>,
    persist_exhausted_leaves: BTreeMap<ThreadId, Option<EntryId>>,
    snapshot_dirty: bool,
    snapshot_persist_exhausted: bool,
    main_slot_queue: VecDeque<ThreadId>,
    sub_slot_queue: VecDeque<ThreadId>,
    pending_commands: VecDeque<RuntimeCommand>,
    pending_results: VecDeque<OperationResult>,
    compaction_terminal_this_tick: BTreeMap<ThreadId, RunOutcome>,
    owner_fenced: bool,
}

impl Runtime {
    pub fn new(config: RuntimeConfig, initial_time: LogicalTime) -> Result<Self, CoreError> {
        validate_config(&config)?;
        Ok(Self {
            config,
            runtime_incarnation: RuntimeIncarnation::INITIAL,
            last_logical_time: initial_time,
            counters: IdCounters::default(),
            known_thread_ids: BTreeSet::new(),
            threads: BTreeMap::new(),
            disk_orphan_cleanups: BTreeMap::new(),
            issued_ops: BTreeMap::new(),
            in_flight_persist: None,
            persist_retry: None,
            persist_exhausted_leaves: BTreeMap::new(),
            snapshot_dirty: false,
            snapshot_persist_exhausted: false,
            main_slot_queue: VecDeque::new(),
            sub_slot_queue: VecDeque::new(),
            pending_commands: VecDeque::new(),
            pending_results: VecDeque::new(),
            compaction_terminal_this_tick: BTreeMap::new(),
            owner_fenced: false,
        })
    }

    pub fn attach_thread(&mut self, spec: AttachThreadSpec) -> Result<ThreadView, CoreError> {
        if self.owner_fenced {
            return Err(CoreError::OwnerFenced);
        }
        validate_thread_id(&spec.thread_id)?;
        if self.known_thread_ids.contains(&spec.thread_id) {
            return Err(CoreError::DuplicateThreadId {
                thread_id: spec.thread_id,
            });
        }
        if let Some(parent) = &spec.parent_thread_id {
            validate_thread_id(parent)?;
            if parent == &spec.thread_id {
                return Err(CoreError::InvalidThreadId {
                    reason: "parent_thread_id must not equal thread_id".to_string(),
                });
            }
            if !self.threads.contains_key(parent) {
                return Err(CoreError::ThreadNotFound {
                    thread_id: parent.clone(),
                });
            }
        }

        let system_prompt = spec
            .system_prompt
            .or_else(|| self.config.default_system_prompt.clone());
        let leaf_id = spec.initial_entries.last().map(|e| e.entry_id);
        if let Some(last_entry) = leaf_id
            && self.counters.next_entry_id <= last_entry.0
        {
            self.counters.next_entry_id = last_entry.0 + 1;
        }
        if let Some(wm) = spec.persisted_watermark
            && self.counters.next_entry_id <= wm.0
        {
            self.counters.next_entry_id = wm.0 + 1;
        }

        let state = ThreadState {
            thread_id: spec.thread_id.clone(),
            parent_thread_id: spec.parent_thread_id,
            persistence_mode: spec.persistence_mode,
            status: ThreadStatus::Idle,
            system_prompt,
            transcript: spec.initial_entries,
            leaf_id,
            persisted_watermark: spec.persisted_watermark,
            loaded: true,
            active_load_op_id: None,
            pending_load_prompt: None,
            pending_create: None,
            orphan_cleanup: None,
            closing_deadline: None,
            create_failure_error: None,
            active_wait: None,
            pending_child_notices: VecDeque::new(),
            suppress_parent_notify: spec
                .suppress_parent_notify
                .unwrap_or(self.config.suppress_parent_notify),
            last_run_id: None,
            last_run_outcome: None,
            active_run: None,
            active_compaction: None,
            queued_prompts: VecDeque::new(),
        };
        let view = state.to_view(self.runtime_incarnation);
        self.known_thread_ids.insert(spec.thread_id.clone());
        self.threads.insert(spec.thread_id, state);
        Ok(view)
    }

    pub fn register_cold_thread(&mut self, spec: ColdThreadSpec) -> Result<ThreadView, CoreError> {
        if self.owner_fenced {
            return Err(CoreError::OwnerFenced);
        }
        validate_thread_id(&spec.thread_id)?;
        if self.known_thread_ids.contains(&spec.thread_id) {
            return Err(CoreError::DuplicateThreadId {
                thread_id: spec.thread_id,
            });
        }
        if let Some(parent) = &spec.parent_thread_id {
            validate_thread_id(parent)?;
            if parent == &spec.thread_id {
                return Err(CoreError::InvalidThreadId {
                    reason: "parent_thread_id must not equal thread_id".to_string(),
                });
            }
            if !self.threads.contains_key(parent) {
                return Err(CoreError::ThreadNotFound {
                    thread_id: parent.clone(),
                });
            }
        }

        if let Some(leaf) = spec.leaf_id
            && self.counters.next_entry_id <= leaf.0
        {
            self.counters.next_entry_id = leaf.0 + 1;
        }
        if let Some(wm) = spec.persisted_watermark
            && self.counters.next_entry_id <= wm.0
        {
            self.counters.next_entry_id = wm.0 + 1;
        }

        let state = ThreadState {
            thread_id: spec.thread_id.clone(),
            parent_thread_id: spec.parent_thread_id,
            persistence_mode: PersistenceMode::Durable,
            status: ThreadStatus::Idle,
            system_prompt: self.config.default_system_prompt.clone(),
            transcript: Vec::new(),
            leaf_id: spec.leaf_id,
            persisted_watermark: spec.persisted_watermark,
            loaded: false,
            active_load_op_id: None,
            pending_load_prompt: None,
            pending_create: None,
            orphan_cleanup: None,
            closing_deadline: None,
            create_failure_error: None,
            active_wait: None,
            pending_child_notices: VecDeque::new(),
            suppress_parent_notify: self.config.suppress_parent_notify,
            last_run_id: None,
            last_run_outcome: None,
            active_run: None,
            active_compaction: None,
            queued_prompts: VecDeque::new(),
        };
        let view = state.to_view(self.runtime_incarnation);
        self.known_thread_ids.insert(spec.thread_id.clone());
        self.threads.insert(spec.thread_id, state);
        Ok(view)
    }

    /// Validates protocol and state admission, then buffers the command without advancing state.
    pub fn ingest_command(&mut self, command: RuntimeCommand) -> Result<CommandAck, CoreError> {
        if self.owner_fenced {
            return Err(CoreError::OwnerFenced);
        }

        let ack_thread_id = match command.thread_id() {
            Some(thread_id) => {
                let thread =
                    self.threads
                        .get(thread_id)
                        .ok_or_else(|| CoreError::ThreadNotFound {
                            thread_id: thread_id.clone(),
                        })?;
                self.validate_command_admission(thread, &command)?;
                thread_id.clone()
            }
            None => ThreadId::new("runtime"),
        };

        let ack = CommandAck {
            command_id: command.command_id().clone(),
            thread_id: ack_thread_id,
        };
        self.pending_commands.push_back(command);
        Ok(ack)
    }

    /// Validates protocol integrity of an `OperationResult` and buffers it without advancing state.
    /// Protocol violations return `Err(CoreError)`; normal async races (`stale_incarnation`,
    /// `late`, `duplicate`) return `Ok(())` and emit diagnostic events during `step()`.
    pub fn ingest_result(&mut self, result: OperationResult) -> Result<(), CoreError> {
        if result.operation_kind != result.payload.kind() {
            return Err(CoreError::WrongOperationKind {
                operation_id: result.operation_id,
                expected: result.operation_kind,
                actual: result.payload.kind(),
            });
        }

        if result.runtime_incarnation > self.runtime_incarnation {
            return Err(CoreError::FutureRuntimeIncarnation {
                current: self.runtime_incarnation,
                provided: result.runtime_incarnation,
            });
        }

        // Prior runtime incarnation is an expected async race across restarts.
        if result.runtime_incarnation < self.runtime_incarnation {
            self.pending_results.push_back(result);
            return Ok(());
        }

        let record =
            self.issued_ops
                .get(&result.operation_id)
                .ok_or(CoreError::UnknownOperationId {
                    operation_id: result.operation_id,
                })?;

        if record.kind != result.operation_kind {
            return Err(CoreError::WrongOperationKind {
                operation_id: result.operation_id,
                expected: record.kind,
                actual: result.operation_kind,
            });
        }

        if record.thread_id != result.thread_id {
            return Err(CoreError::MismatchedThreadId {
                operation_id: result.operation_id,
                expected: record.thread_id.clone(),
                actual: result.thread_id,
            });
        }

        if record.run_id != result.run_id {
            return Err(CoreError::MismatchedRunId {
                operation_id: result.operation_id,
                expected: record.run_id,
                actual: result.run_id,
            });
        }

        if record.step_id != result.step_id {
            return Err(CoreError::MismatchedStepId {
                operation_id: result.operation_id,
                expected: record.step_id,
                actual: result.step_id,
            });
        }

        if record.call_id != result.call_id {
            return Err(CoreError::MismatchedCallId {
                operation_id: result.operation_id,
                expected: record.call_id.clone(),
                actual: result.call_id,
            });
        }

        if record.attempt != result.attempt {
            return Err(CoreError::MismatchedAttempt {
                operation_id: result.operation_id,
                expected: record.attempt,
                actual: result.attempt,
            });
        }

        if let OperationResultPayload::Compaction(ref comp_res) = result.payload {
            if let Some(expected_leaf) = record.source_leaf_id
                && comp_res.source_leaf_id != expected_leaf
            {
                return Err(CoreError::MismatchedSourceLeafId {
                    operation_id: result.operation_id,
                    expected: expected_leaf,
                    actual: comp_res.source_leaf_id,
                });
            }
            if let Some(ref expected_hash) = record.context_hash
                && &comp_res.context_hash != expected_hash
            {
                return Err(CoreError::MismatchedContextHash {
                    operation_id: result.operation_id,
                    expected: expected_hash.clone(),
                    actual: comp_res.context_hash.clone(),
                });
            }
        }

        self.pending_results.push_back(result);
        Ok(())
    }

    /// Sole deterministic state-machine step entry executing the canonical 6 phases:
    /// 1. Monotonic `LogicalTime` validation (`now >= last_logical_time`)
    /// 2. Deadline expiration (`now == deadline` is due)
    /// 3. Same-tick `ToolResult` settlement (prioritized over same-tick `Abort`)
    /// 4. Priority commands (`Abort` / `CloseThread` / `ResolveApproval`) + remaining results & commands
    /// 5. Deterministic per-thread progression & `Operation` emission
    /// 6. Coalesced `PersistCommitBatch` assembly & earliest `next_wakeup` computation
    pub fn step(&mut self, logical_time: LogicalTime) -> Result<StepOutput, CoreError> {
        // Phase 1: Monotonic time validation with zero state change on failure.
        if logical_time < self.last_logical_time {
            return Err(CoreError::NonMonotonicTime {
                previous: self.last_logical_time,
                provided: logical_time,
            });
        }
        self.last_logical_time = logical_time;
        self.compaction_terminal_this_tick.clear();

        let mut output = StepOutput::default();

        // Phase 2: Expire deadlines (now >= deadline).
        self.phase_expire_deadlines(logical_time, &mut output);

        // Drain buffered inputs for Phases 3 & 4.
        let buffered_results: Vec<OperationResult> = self.pending_results.drain(..).collect();
        let buffered_commands: Vec<RuntimeCommand> = self.pending_commands.drain(..).collect();

        // Phase 3: Apply ToolResults first (priority over same-tick Abort).
        let mut remaining_results = Vec::new();
        for res in buffered_results {
            if res.operation_kind == OperationKind::RunTool {
                self.apply_operation_result(res, logical_time, &mut output);
            } else {
                remaining_results.push(res);
            }
        }

        // Phase 4: Apply Abort/CloseThread first, then ResolveApproval, then non-model results
        // (AuthorizeTool / PersistCommitBatch), then mid-run Steer/FollowUp commands (so same-tick
        // Steer/FollowUp is queued before ModelResult decides whether to settle or dispatch tools),
        // then ModelResult, then remaining commands (Prompt / SetSystemPrompt / Compact).
        let mut abort_close_commands = Vec::new();
        let mut resolve_approval_commands = Vec::new();
        let mut mid_run_commands = Vec::new();
        let mut normal_commands = Vec::new();
        for cmd in buffered_commands {
            match cmd {
                RuntimeCommand::Abort(_)
                | RuntimeCommand::CloseThread(_)
                | RuntimeCommand::ConvergeClosingThreads(_) => {
                    abort_close_commands.push(cmd);
                }
                RuntimeCommand::ResolveApproval(_) => {
                    resolve_approval_commands.push(cmd);
                }
                RuntimeCommand::Steer(_) | RuntimeCommand::FollowUp(_) => {
                    mid_run_commands.push(cmd);
                }
                other => normal_commands.push(other),
            }
        }

        let mut non_model_results = Vec::new();
        let mut model_results = Vec::new();
        for res in remaining_results {
            if res.operation_kind == OperationKind::RunModel {
                model_results.push(res);
            } else {
                non_model_results.push(res);
            }
        }

        for cmd in abort_close_commands {
            self.apply_command(cmd, logical_time, &mut output);
        }
        for cmd in resolve_approval_commands {
            self.apply_command(cmd, logical_time, &mut output);
        }
        for res in non_model_results {
            self.apply_operation_result(res, logical_time, &mut output);
        }
        if !self.owner_fenced {
            for cmd in mid_run_commands {
                self.apply_command(cmd, logical_time, &mut output);
            }
        }
        for res in model_results {
            self.apply_operation_result(res, logical_time, &mut output);
        }
        if !self.owner_fenced {
            for cmd in normal_commands {
                self.apply_command(cmd, logical_time, &mut output);
            }
        }

        // Phase 5: Grant available concurrency slots (FIFO) and advance threads deterministically.
        self.phase_advance_threads(logical_time, &mut output);

        // Phase 6: Assemble coalesced PersistCommitBatch and compute earliest next_wakeup.
        self.phase_assemble_persist_and_wakeup(&mut output);

        Ok(output)
    }

    pub fn inspect_thread(&self, thread_id: &ThreadId) -> Option<ThreadView> {
        self.threads
            .get(thread_id)
            .map(|t| t.to_view(self.runtime_incarnation))
    }

    /// Read-only projection of all currently pending human approvals across all threads,
    /// in deterministic `(ThreadId, call_index)` order.
    pub fn pending_approvals(&self) -> Vec<PendingApprovalView> {
        let mut approvals = Vec::new();
        for thread in self.threads.values() {
            approvals.extend(thread.pending_approvals(self.runtime_incarnation));
        }
        approvals
    }

    /// Read-only projection of all Durable threads' currently uncommitted `DirtyCut`s,
    /// reusing the exact same cut calculation used by `PersistCommitBatch` assembly.
    pub fn uncommitted_dirty_cuts(&self) -> Vec<DirtyCut> {
        self.threads
            .values()
            .filter_map(ThreadState::dirty_cut)
            .collect()
    }

    /// Returns `true` when `Runtime` has unexhausted Durable transcript cuts, unpersisted Durable
    /// snapshot changes, or an in-flight `PersistCommitBatch` still needing completion.
    pub fn has_pending_persist(&self) -> bool {
        if self.owner_fenced {
            return false;
        }
        if self.in_flight_persist.is_some() {
            return true;
        }
        let wants_snapshot = self.snapshot_dirty
            && (self.has_durable_threads() || !self.disk_orphan_cleanups.is_empty());
        if wants_snapshot {
            return true;
        }
        self.uncommitted_dirty_cuts()
            .iter()
            .any(|cut| self.persist_exhausted_leaves.get(&cut.thread_id) != Some(&cut.leaf_id))
    }

    /// Returns `true` when ANY Durable `DirtyCut`, snapshot state update, exhausted snapshot
    /// persist, or in-flight `PersistCommitBatch` has not yet been acknowledged committed.
    pub fn has_uncommitted_durable_state(&self) -> bool {
        !self.uncommitted_dirty_cuts().is_empty()
            || self.in_flight_persist.is_some()
            || self.snapshot_dirty
            || self.snapshot_persist_exhausted
    }

    fn has_durable_threads(&self) -> bool {
        self.threads
            .values()
            .any(|t| t.persistence_mode == PersistenceMode::Durable)
    }

    fn mark_durable_snapshot_dirty(&mut self) {
        if self.has_durable_threads() || !self.disk_orphan_cleanups.is_empty() {
            self.snapshot_dirty = true;
            self.snapshot_persist_exhausted = false;
        }
    }

    fn mark_thread_snapshot_dirty(&mut self, tid: &ThreadId) {
        if self
            .threads
            .get(tid)
            .is_some_and(|t| t.persistence_mode == PersistenceMode::Durable)
        {
            self.snapshot_dirty = true;
            self.snapshot_persist_exhausted = false;
        }
    }

    pub fn inspect_graph(&self) -> GraphView {
        let mut children_map: BTreeMap<ThreadId, Vec<ThreadId>> = BTreeMap::new();
        for thread in self.threads.values() {
            if let Some(parent) = &thread.parent_thread_id {
                children_map
                    .entry(parent.clone())
                    .or_default()
                    .push(thread.thread_id.clone());
            }
        }

        let mut active_main_runs = 0usize;
        let mut active_sub_runs = 0usize;
        let mut summaries = Vec::with_capacity(self.threads.len());

        for thread in self.threads.values() {
            if thread.status == ThreadStatus::Running
                && thread.active_run.as_ref().is_some_and(|r| r.holds_slot)
            {
                if thread.parent_thread_id.is_none() {
                    active_main_runs += 1;
                } else {
                    active_sub_runs += 1;
                }
            }
            summaries.push(ThreadSummary {
                thread_id: thread.thread_id.clone(),
                parent_thread_id: thread.parent_thread_id.clone(),
                child_thread_ids: children_map.remove(&thread.thread_id).unwrap_or_default(),
                persistence_mode: thread.persistence_mode,
                status: thread.status,
                active_run_id: thread.active_run.as_ref().map(|r| r.run_id),
                leaf_id: thread.leaf_id,
                persisted_watermark: thread.persisted_watermark,
                system_prompt_version: thread.system_prompt.as_ref().map(|s| s.version),
            });
        }

        GraphView {
            session_id: self.config.session_id.clone(),
            runtime_incarnation: self.runtime_incarnation,
            last_logical_time: self.last_logical_time,
            owner_fenced: self.owner_fenced,
            threads: summaries,
            active_main_runs,
            active_sub_runs,
        }
    }

    pub fn snapshot(&self) -> RuntimeSnapshot {
        let now = self.last_logical_time;
        RuntimeSnapshot {
            schema_version: SCHEMA_VERSION,
            session_id: self.config.session_id.clone(),
            runtime_incarnation: self.runtime_incarnation,
            last_logical_time: self.last_logical_time,
            counters: self.counters.clone(),
            known_thread_ids: self.known_thread_ids.clone(),
            threads: self.threads.values().map(|t| t.to_snapshot(now)).collect(),
            owner_fenced: self.owner_fenced,
            pending_orphan_deletions: self.disk_orphan_cleanups.keys().cloned().collect(),
        }
    }

    fn record_issued_op(&mut self, operation_id: OperationId, record: IssuedOperationRecord) {
        self.issued_ops.insert(operation_id, record);
    }

    fn emit_cancel_operation(&mut self, req: CancelOpRequest<'_>, output: &mut StepOutput) {
        if let Some(rec) = self.issued_ops.get_mut(&req.target_operation_id) {
            rec.status = req.target_status;
        }
        let cancel_op_id = self.counters.alloc_operation_id();
        self.record_issued_op(
            cancel_op_id,
            IssuedOperationRecord::active(OperationKind::Cancel, req.thread_id.clone())
                .with_run_step(req.run_id, req.step_id),
        );
        output.operations.push(Operation::Cancel(CancelOperation {
            runtime_incarnation: self.runtime_incarnation,
            operation_id: cancel_op_id,
            thread_id: req.thread_id.clone(),
            target_operation_id: req.target_operation_id,
            target_operation_kind: req.target_operation_kind,
            reason: req.reason,
        }));
    }

    fn record_issued_compaction_op(
        &mut self,
        operation_id: OperationId,
        thread_id: ThreadId,
        source_leaf_id: EntryId,
        context_hash: String,
    ) {
        self.issued_ops.insert(
            operation_id,
            IssuedOperationRecord {
                kind: OperationKind::CompactContext,
                thread_id,
                run_id: None,
                step_id: None,
                call_id: None,
                attempt: None,
                approval_deadline: None,
                source_leaf_id: Some(source_leaf_id),
                context_hash: Some(context_hash),
                status: IssuedOpStatus::Active,
            },
        );
    }

    fn emit_ignored_result(
        &self,
        result: &OperationResult,
        reason: IgnoredResultReason,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Diagnostic,
            thread_id: result.thread_id.clone(),
            command_id: None,
            run_id: result.run_id,
            step_id: result.step_id,
            payload: RuntimeEventPayload::IgnoredOperationResult {
                operation_id: result.operation_id,
                operation_kind: result.operation_kind,
                result_incarnation: result.runtime_incarnation,
                reason,
            },
        });
    }
}

fn validate_config(config: &RuntimeConfig) -> Result<(), CoreError> {
    if config.session_id.as_str().trim().is_empty() {
        return Err(CoreError::InvalidConfig {
            message: "session_id must not be empty".to_string(),
        });
    }
    if config.max_active_main_runs == 0 {
        return Err(CoreError::InvalidConfig {
            message: "max_active_main_runs must be >= 1".to_string(),
        });
    }
    if config.max_active_sub_runs == 0 {
        return Err(CoreError::InvalidConfig {
            message: "max_active_sub_runs must be >= 1".to_string(),
        });
    }
    Ok(())
}
