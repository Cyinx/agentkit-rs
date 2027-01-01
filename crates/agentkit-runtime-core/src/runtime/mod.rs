use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{Value, json};

use crate::checkpoint::{
    CheckpointCoverage, CheckpointExecutionFact, CoreCheckpoint, CoreCheckpointV3, SCHEMA_VERSION,
    SCHEMA_VERSION_V3,
};
use crate::collab::{
    ActiveWait, BuiltInCollabKind, ChildNotice, CloseAgentArgs, SPAWN_APPROVAL_POLICY_VERSION,
    SpawnAgentArgs, SpawnMode, WaitAgentsArgs, WaitMode, WaitOutcomeStatus, WaitResult, WaitSource,
    WaitTargetSnapshot, effective_model_tools, extract_final_assistant_text,
    extract_safe_fork_seed, is_wakeable_for_wait,
};
use crate::compaction::{
    CompactionPolicy, CompactionReason, estimate_input_parts_tokens, estimate_input_tokens,
    has_new_entries_since_last_compaction, plan_compaction,
    project_model_messages as project_compacted_messages,
};
use crate::error::{
    CoreError, ModelFailureKind, OperationError, OperationErrorKind, SideEffectStatus,
};
use crate::identity::{ControlTarget, OpRef};
use crate::ids::{
    CommandId, EntryId, IdCounters, LogicalTime, OperationId, RunId, RuntimeIncarnation, SessionId,
    StepId, ThreadId, ToolCallId,
};
use crate::protocol::{
    AbortCommand, ApprovalRejectionAction, AuthorizeToolOperationResult, BackgroundNoticeCommand,
    CancelOperation, CloseThreadCommand, CommandAck, CommandOutcome, CompactCommand,
    CompactContextOperation, CompactionOperationResult, FollowUpCommand, IgnoredResultReason,
    ModelOperationResult, Operation, OperationKind, OperationResult, OperationResultPayload,
    PromptCommand, ResolveApprovalCommand, RunAbortOrigin, RunFactUpdate, RunFacts,
    RunModelOperation, RunOutcome, RuntimeCommand, RuntimeEvent, RuntimeEventPayload,
    SetSystemPromptCommand, SteerCommand, StepOutput, ThreadEntryDelta, ThreadHeader,
    ToolOperationResult, UpdateSessionSurfaceCommand, WaitCommand,
};
use crate::tool_batch::{FrozenApprovalSpec, NeverStartedProofs, PendingCollabAction, ToolBatch};
use crate::types::{
    AttachThreadSpec, CanonicalMessage, ContentBlock, DEFAULT_APPROVAL_TIMEOUT_MS, DurabilityClass,
    GraphView, MessageRole, PendingApprovalView, RunPhase, RuntimeConfig, SystemPrompt,
    ThreadStatus, ThreadSummary, ThreadView, TokenUsage, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, thread_has_pending_work, validate_thread_id,
};

mod admission;
mod advance;
mod approval;
mod close;
mod collab;
mod collab_tools;
mod commands;
mod compaction;
mod deadlines;
mod finalize;
mod recover;
mod results;
mod run_facts;
mod settle;
mod slots;
mod state;

/// How [`Runtime::step_with_mode`] treats work that would need a new external operation.
///
/// [`StepMode::Normal`] is the ordinary step semantics preserved by [`Runtime::step`].
/// [`StepMode::Finalize`] admits and settles already-received inputs in this step, preserving
/// runs that can finish naturally, but refuses to allocate new external work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepMode {
    Normal,
    Finalize { reason: String },
}

use self::state::{
    ActiveCompaction, ActiveRun, CollabActionProgress, QueuedUserInput, RunStepContext,
    RunTimeoutState, ThreadState,
};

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

/// Deterministic, single-writer Sans-I/O state machine governing thread lifecycles, runs,
/// retries, and recovery without performing external I/O or invoking user callbacks.
///
/// The `Runtime` owns no persistence: every mutating [`Runtime::step`] returns its full delta
/// in [`StepOutput`] (`new_threads`, `new_entries`, `events`, `operations`,
/// `command_outcomes`), and the outer caller decides when and how to commit it.
#[derive(Debug, Clone)]
pub struct Runtime {
    config: RuntimeConfig,
    runtime_incarnation: RuntimeIncarnation,
    last_logical_time: LogicalTime,
    counters: IdCounters,
    known_thread_ids: BTreeSet<ThreadId>,
    threads: BTreeMap<ThreadId, ThreadState>,
    issued_ops: BTreeMap<OperationId, IssuedOperationRecord>,
    main_slot_queue: VecDeque<ThreadId>,
    sub_slot_queue: VecDeque<ThreadId>,
    pending_commands: VecDeque<RuntimeCommand>,
    /// Prompts accepted while their thread was `Compacting` and not yet applied. Finalization
    /// settles these by command id if a same-step compaction completion makes the thread idle
    /// again, instead of inventing a new Run.
    compaction_accepted_prompts: BTreeSet<CommandId>,
    pending_results: VecDeque<OperationResult>,
    compaction_terminal_this_tick: BTreeMap<ThreadId, RunOutcome>,
    /// Bounded facts for active, compaction-suspended, and last-settled Runs, pruned at the
    /// end of every step so checkpoint size never grows with finished call history.
    run_facts: BTreeMap<(ThreadId, RunId), RunFacts>,
    /// Set once recovery starts from legacy/incomplete execution coverage so later v3 writes
    /// never upgrade that coverage to `complete`.
    coverage_legacy: bool,
    /// Set when durable state moved without leaving a trace in the step output (for example a
    /// concurrency slot grant), so `state_changed` never under-reports.
    unobserved_mutation: bool,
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
            issued_ops: BTreeMap::new(),
            main_slot_queue: VecDeque::new(),
            sub_slot_queue: VecDeque::new(),
            pending_commands: VecDeque::new(),
            compaction_accepted_prompts: BTreeSet::new(),
            pending_results: VecDeque::new(),
            compaction_terminal_this_tick: BTreeMap::new(),
            run_facts: BTreeMap::new(),
            coverage_legacy: false,
            unobserved_mutation: false,
        })
    }

    /// Registers a new root (or explicitly parented) `Thread` outside of `step()`. Root
    /// `Thread`s never appear in [`StepOutput::new_threads`]; the caller builds their
    /// [`ThreadHeader`] from the returned view and persists `spec.initial_entries` itself.
    pub fn attach_thread(&mut self, spec: AttachThreadSpec) -> Result<ThreadView, CoreError> {
        validate_thread_id(&spec.thread_id)?;
        if self.known_thread_ids.contains(&spec.thread_id) {
            return Err(CoreError::DuplicateThreadId {
                thread_id: spec.thread_id,
            });
        }
        let (depth, parent_thread_id) = match spec.parent_thread_id {
            Some(parent) => {
                validate_thread_id(&parent)?;
                if parent == spec.thread_id {
                    return Err(CoreError::InvalidThreadId {
                        reason: "parent_thread_id must not equal thread_id".to_string(),
                    });
                }
                let parent_thread = self.threads.get(&parent).ok_or(CoreError::ThreadNotFound {
                    thread_id: parent.clone(),
                })?;
                (parent_thread.depth.saturating_add(1), Some(parent))
            }
            None => (0, None),
        };

        let system_prompt = spec
            .system_prompt
            .or_else(|| self.config.default_system_prompt.clone());
        if let Some(last_entry) = spec.initial_entries.last()
            && self.counters.next_entry_id <= last_entry.entry_id.0
        {
            self.counters.next_entry_id = last_entry.entry_id.0 + 1;
        }

        let state = ThreadState::new(
            spec.thread_id.clone(),
            parent_thread_id,
            None,
            depth,
            self.last_logical_time,
            system_prompt,
            spec.initial_entries,
            spec.suppress_parent_notify
                .unwrap_or(self.config.suppress_parent_notify),
        );
        let view = state.to_view(self.runtime_incarnation);
        self.known_thread_ids.insert(spec.thread_id);
        self.threads.insert(view.thread_id.clone(), state);
        Ok(view)
    }

    /// Validates protocol and state admission, then buffers the command without advancing state.
    ///
    /// An `Err` here is an eager rejection: the command was never buffered. Commands that are
    /// accepted are re-validated when `step()` evaluates them and always produce exactly one
    /// [`CommandOutcome`] there, even when an earlier same-step command or deadline preempted
    /// them.
    pub fn ingest_command(&mut self, command: RuntimeCommand) -> Result<CommandAck, CoreError> {
        let thread_id = command.thread_id().clone();
        let thread = self
            .threads
            .get(&thread_id)
            .ok_or_else(|| CoreError::ThreadNotFound {
                thread_id: thread_id.clone(),
            })?;
        self.validate_command_admission(thread, &command)?;
        let ack = CommandAck {
            command_id: command.command_id().clone(),
            thread_id,
        };
        if matches!(&command, RuntimeCommand::Prompt(_))
            && self.threads[&ack.thread_id].status == ThreadStatus::Compacting
        {
            self.compaction_accepted_prompts
                .insert(ack.command_id.clone());
        }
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

    /// Sole deterministic state-machine step entry executing the canonical 5 phases:
    /// 1. Monotonic `LogicalTime` validation (`now >= last_logical_time`)
    /// 2. Deadline expiration (`now == deadline` is due)
    /// 3. Same-tick `ToolResult` settlement (prioritized over same-tick `Abort`)
    /// 4. Priority commands (`Abort` / `CloseThread` / `ResolveApproval`) + remaining results & commands
    /// 5. Deterministic per-thread progression & `Operation` emission, then earliest `next_wakeup`
    ///
    /// On failure nothing changes. On success every buffered command has exactly one
    /// [`CommandOutcome`], every appended transcript entry appears in
    /// [`StepOutput::new_entries`], and `state_changed` is `true` whenever any durable field
    /// other than the logical clock moved: a tick that only advances time and ignores stale
    /// receipts reports `false`.
    pub fn step(&mut self, logical_time: LogicalTime) -> Result<StepOutput, CoreError> {
        self.step_with_proofs(logical_time, StepMode::Normal, &[])
    }

    /// Runs the deterministic state machine in `mode`.
    ///
    /// `Normal` preserves [`Runtime::step`] semantics. `Finalize` processes deadlines, already
    /// arrived results, and already ingested commands with the same admission and revalidation
    /// rules, but applies finalization before allocating new external work: it keeps runs that
    /// complete naturally, preserves quiescent valid approvals, and aborts or settles everything
    /// else without emitting model, authorization, tool, collaboration, compaction, or retry
    /// operations (cancellations of existing work are allowed).
    pub fn step_with_mode(
        &mut self,
        logical_time: LogicalTime,
        mode: StepMode,
    ) -> Result<StepOutput, CoreError> {
        self.step_with_proofs(logical_time, mode, &[])
    }

    /// Runs one deterministic step with pure-data Host `never_started` proofs.
    ///
    /// A proof is consumed only when it exactly matches the registered `RunTool` `OpRef` of an
    /// item that is settled during this call (deadline, `Abort`, `CloseThread`, finalization,
    /// etc.), or an explicit `tool_not_started` interception receipt arriving in the same call.
    /// Proofs are not stored and never rewrite an already-arrived normal receipt.
    pub fn step_with_proofs(
        &mut self,
        logical_time: LogicalTime,
        mode: StepMode,
        never_started: &[OpRef],
    ) -> Result<StepOutput, CoreError> {
        let proofs = NeverStartedProofs::new(self.runtime_incarnation, never_started);
        let finalize_reason = match &mode {
            StepMode::Normal => None,
            StepMode::Finalize { reason } => Some(reason.as_str()),
        };
        // Phase 1: Monotonic time validation with zero state change on failure.
        if logical_time < self.last_logical_time {
            return Err(CoreError::NonMonotonicTime {
                previous: self.last_logical_time,
                provided: logical_time,
            });
        }
        #[cfg(debug_assertions)]
        let checkpoint_before = self.checkpoint();
        self.last_logical_time = logical_time;
        self.compaction_terminal_this_tick.clear();
        self.unobserved_mutation = false;

        let mut output = StepOutput::default();

        // Phase 2: Expire deadlines (now >= deadline).
        self.phase_expire_deadlines(logical_time, proofs, &mut output);

        // Drain buffered inputs for Phases 3 & 4.
        let buffered_results: Vec<OperationResult> = self.pending_results.drain(..).collect();
        let buffered_commands: Vec<RuntimeCommand> = self.pending_commands.drain(..).collect();

        // Phase 3: Apply ToolResults first (priority over same-tick Abort).
        let mut remaining_results = Vec::new();
        for res in buffered_results {
            if res.operation_kind == OperationKind::RunTool {
                self.apply_operation_result(
                    res,
                    logical_time,
                    finalize_reason,
                    proofs,
                    &mut output,
                );
            } else {
                remaining_results.push(res);
            }
        }

        // Phase 4: Apply Abort/CloseThread first, then ResolveApproval, then non-model results
        // (AuthorizeTool / Compaction), then mid-run Steer/FollowUp commands (so same-tick
        // Steer/FollowUp is queued before ModelResult decides whether to settle or dispatch tools),
        // then ModelResult, then remaining commands (Prompt / ContinueRun / SetSystemPrompt /
        // UpdateSessionSurface / Compact / Wait) in arrival order.
        let mut abort_close_commands = Vec::new();
        let mut resolve_approval_commands = Vec::new();
        let mut mid_run_commands = Vec::new();
        let mut normal_commands = Vec::new();
        for cmd in buffered_commands {
            match cmd {
                RuntimeCommand::Abort(_) | RuntimeCommand::CloseThread(_) => {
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
            self.apply_command(cmd, logical_time, finalize_reason, proofs, &mut output);
        }
        for cmd in resolve_approval_commands {
            self.apply_command(cmd, logical_time, finalize_reason, proofs, &mut output);
        }
        for res in non_model_results {
            self.apply_operation_result(res, logical_time, finalize_reason, proofs, &mut output);
        }
        for cmd in mid_run_commands {
            self.apply_command(cmd, logical_time, finalize_reason, proofs, &mut output);
        }
        for res in model_results {
            self.apply_operation_result(res, logical_time, finalize_reason, proofs, &mut output);
        }
        for cmd in normal_commands {
            self.apply_command(cmd, logical_time, finalize_reason, proofs, &mut output);
        }

        // Phase 5: Grant available concurrency slots (FIFO) and advance threads
        // deterministically, or settle all remaining work without starting new external work.
        // Then compute the earliest pending wakeup.
        match finalize_reason {
            Some(reason) => self.phase_finalize(reason, logical_time, proofs, &mut output),
            None => self.phase_advance_threads(logical_time, proofs, &mut output),
        }
        self.phase_compute_wakeup(&mut output);
        self.finalize_run_facts(&mut output);

        output.state_changed = self.step_changed_durable_state(&output);
        #[cfg(debug_assertions)]
        self.debug_assert_no_unreported_mutation(&checkpoint_before, &output);

        Ok(output)
    }

    /// Replaces the in-memory `CompactionPolicy` on this `Runtime` without emitting events,
    /// advancing logical steps or mutating checkpoint state. Pure loop rule: `RuntimeConfig`
    /// is not part of the checkpoint; the embedding `Host` persists the config change in its
    /// own durable summary first and calls this after the commit succeeds (and after
    /// `recover` loads the persisted config).
    pub fn set_compaction_policy(&mut self, policy: CompactionPolicy) {
        self.config.compaction_policy = policy;
    }

    pub fn inspect_thread(&self, thread_id: &ThreadId) -> Option<ThreadView> {
        let mut view = self
            .threads
            .get(thread_id)?
            .to_view(self.runtime_incarnation);
        let (last, active, suspended) = self.thread_run_facts(thread_id);
        view.last_run_facts = last;
        view.active_run_facts = active;
        view.suspended_run_facts = suspended;
        Some(view)
    }

    /// Pure, read-only estimate of the input tokens the next `RunModel` operation for
    /// `thread_id` would carry: the same system prompt, projected active transcript messages,
    /// and effective tool list as Stage 5b dispatch, measured by the same deterministic
    /// [`estimate_input_tokens`] rule. Returns `None` when the thread does not exist. Calling
    /// this never mutates state, allocates identities, emits events, or advances a step.
    pub fn context_estimate_tokens(&self, thread_id: &ThreadId) -> Option<u64> {
        let thread = self.threads.get(thread_id)?;
        let (system_prompt, messages, tools) = self.model_input_parts(thread);
        Some(estimate_input_parts_tokens(
            system_prompt.as_ref(),
            &messages,
            &tools,
        ))
    }

    /// Builds the exact request parts Stage 5b will place into `RunModelOperation` for this
    /// thread. Shared with the read-only context estimate so both can never drift.
    fn model_input_parts(
        &self,
        thread: &ThreadState,
    ) -> (Option<SystemPrompt>, Vec<CanonicalMessage>, Vec<ToolSpec>) {
        (
            thread.system_prompt.clone(),
            thread.project_model_messages(),
            effective_model_tools(&self.config.tools, self.config.enable_collab_tools),
        )
    }

    /// Borrows [`ThreadView::last_run_outcome`] without cloning the transcript. A standalone
    /// Compaction failure can replace this value without starting a Run. Use the actual
    /// [`RuntimeEventPayload::RunSettled`] for Run identity and abort provenance.
    pub fn last_run_outcome(&self, thread_id: &ThreadId) -> Option<&RunOutcome> {
        self.threads.get(thread_id)?.last_run_outcome.as_ref()
    }

    /// Returns the exact control target currently exposed for `thread_id` without cloning the
    /// thread graph or transcript. Hosts must recheck this before installing cancellation guards.
    pub fn control_target(&self, thread_id: &ThreadId) -> Option<ControlTarget> {
        let thread = self.threads.get(thread_id)?;
        thread.control_target(&self.config.session_id, self.runtime_incarnation)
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
            let (last_run_facts, active_run_facts, suspended_run_facts) =
                self.thread_run_facts(&thread.thread_id);
            summaries.push(ThreadSummary {
                thread_id: thread.thread_id.clone(),
                parent_thread_id: thread.parent_thread_id.clone(),
                forked_from: thread.forked_from.clone(),
                depth: thread.depth,
                child_thread_ids: children_map.remove(&thread.thread_id).unwrap_or_default(),
                status: thread.status,
                active_run_id: thread.active_run.as_ref().map(|r| r.run_id),
                latest_run_id: thread.last_run_id,
                has_pending_work: thread.has_pending_work(),
                control_target: thread
                    .control_target(&self.config.session_id, self.runtime_incarnation),
                leaf_id: thread.leaf_id,
                system_prompt_version: thread.system_prompt.as_ref().map(|s| s.version),
                last_run_facts,
                active_run_facts,
                suspended_run_facts,
            });
        }

        GraphView {
            session_id: self.config.session_id.clone(),
            runtime_incarnation: self.runtime_incarnation,
            last_logical_time: self.last_logical_time,
            threads: summaries,
            active_main_runs,
            active_sub_runs,
        }
    }

    /// `O(1)`-in-transcript-length checkpoint of every durable `Runtime` field. Transcript
    /// bodies are omitted; each [`crate::checkpoint::ThreadCheckpoint`] records the active
    /// window bounds instead.
    pub fn checkpoint(&self) -> CoreCheckpoint {
        CoreCheckpoint {
            schema_version: SCHEMA_VERSION,
            session_id: self.config.session_id.clone(),
            runtime_incarnation: self.runtime_incarnation,
            last_logical_time: self.last_logical_time,
            counters: self.counters.clone(),
            known_thread_ids: self.known_thread_ids.clone(),
            main_slot_queue: self.main_slot_queue.iter().cloned().collect(),
            sub_slot_queue: self.sub_slot_queue.iter().cloned().collect(),
            threads: self
                .threads
                .values()
                .map(ThreadState::to_checkpoint)
                .collect(),
        }
    }

    /// Writes the current checkpoint with its execution coverage and retained execution
    /// operation identities for completed items of active/suspended batches. v2 checkpoints
    /// remain readable through [`crate::checkpoint::decode_checkpoint_value`] and
    /// [`Runtime::recover`].
    pub fn checkpoint_v3(&self) -> CoreCheckpointV3 {
        let mut body = self.checkpoint();
        body.schema_version = SCHEMA_VERSION_V3;
        let mut execution_facts = Vec::new();
        for thread in self.threads.values() {
            let mut runs = Vec::new();
            if let Some(run) = &thread.active_run {
                runs.push(run);
            }
            if let Some(run) = thread
                .active_compaction
                .as_ref()
                .and_then(|compaction| compaction.suspended_run.as_ref())
            {
                runs.push(run);
            }
            for run in runs {
                let Some(batch) = &run.tool_batch else {
                    continue;
                };
                for (call_index, execution_id) in batch.completed_execution_ids() {
                    execution_facts.push(CheckpointExecutionFact {
                        thread_id: thread.thread_id.clone(),
                        run_id: run.run_id,
                        step_id: run.step_id,
                        call_index,
                        execution_id,
                    });
                }
            }
        }
        let run_facts = self.collect_checkpoint_run_facts();
        let coverage = if self.coverage_legacy
            || run_facts
                .iter()
                .any(|entry| entry.facts.coverage == CheckpointCoverage::LegacyPartial)
        {
            CheckpointCoverage::LegacyPartial
        } else {
            CheckpointCoverage::Complete
        };
        CoreCheckpointV3 {
            body,
            coverage,
            execution_facts,
            run_facts,
        }
    }

    /// Derives `state_changed` so that it never under-reports: an admitted command, a new
    /// thread or entry, any operation, any non-`Diagnostic` event, or an unobserved mutation
    /// (for example a slot grant) all count. The logical clock is excluded on purpose, so a
    /// pure no-op tick can report `false`.
    fn step_changed_durable_state(&self, output: &StepOutput) -> bool {
        self.unobserved_mutation
            || output
                .command_outcomes
                .iter()
                .any(|o| matches!(o, CommandOutcome::Admitted { .. }))
            || !output.new_threads.is_empty()
            || !output.new_entries.is_empty()
            || !output.operations.is_empty()
            || !output.call_facts.is_empty()
            || !output.run_fact_updates.is_empty()
            || output
                .events
                .iter()
                .any(|ev| ev.durability != DurabilityClass::Diagnostic)
    }

    /// Debug-only guard against the most expensive class of bug in this design: a durable
    /// mutation that no step output reveals, which would make the caller skip its commit.
    #[cfg(debug_assertions)]
    fn debug_assert_no_unreported_mutation(&self, before: &CoreCheckpoint, output: &StepOutput) {
        if output.state_changed {
            return;
        }
        let after = self.checkpoint();
        let mut differences = Vec::new();
        if before.counters != after.counters {
            differences.push(format!(
                "counters {:?} -> {:?}",
                before.counters, after.counters
            ));
        }
        if before.known_thread_ids != after.known_thread_ids {
            differences.push("known_thread_ids".to_string());
        }
        if before.main_slot_queue != after.main_slot_queue {
            differences.push(format!(
                "main_slot_queue {:?} -> {:?}",
                before.main_slot_queue, after.main_slot_queue
            ));
        }
        if before.sub_slot_queue != after.sub_slot_queue {
            differences.push(format!(
                "sub_slot_queue {:?} -> {:?}",
                before.sub_slot_queue, after.sub_slot_queue
            ));
        }
        for new_thread in &after.threads {
            let old_thread = before
                .threads
                .iter()
                .find(|t| t.thread_id == new_thread.thread_id);
            if old_thread != Some(new_thread) {
                differences.push(format!(
                    "thread {}: {old_thread:?} -> {new_thread:?}",
                    new_thread.thread_id
                ));
            }
        }
        debug_assert!(
            differences.is_empty(),
            "step() mutated durable Runtime state but reported state_changed == false: {differences:#?}"
        );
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

    fn durable_event(
        &self,
        thread_id: ThreadId,
        command_id: Option<CommandId>,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        now: LogicalTime,
        payload: RuntimeEventPayload,
    ) -> RuntimeEvent {
        RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id,
            command_id,
            run_id,
            step_id,
            payload,
        }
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

    /// Allocates the next `EntryId`, links it to the thread's current leaf, appends it to the
    /// in-memory active window, advances `leaf_id`, and records it in `output.new_entries`.
    /// This is the only way the `Runtime` appends a freshly allocated transcript entry.
    fn append_entry(
        &mut self,
        thread_id: &ThreadId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        kind: TranscriptEntryKind,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Option<EntryId> {
        let entry_id = self.counters.alloc_entry_id();
        let thread = self.threads.get_mut(thread_id)?;
        let entry = TranscriptEntry {
            entry_id,
            parent_entry_id: thread.leaf_id,
            logical_time: now,
            run_id,
            step_id,
            kind,
        };
        thread.transcript.push(entry.clone());
        thread.leaf_id = Some(entry_id);
        output.new_entries.push(ThreadEntryDelta {
            thread_id: thread_id.clone(),
            entry,
        });
        Some(entry_id)
    }

    /// Starts a run for `cmd`, or — when the thread no longer accepts a new run — settles the
    /// prompt with an explicit terminal event so an admitted prompt is never dropped silently.
    fn start_or_settle_prompt(
        &mut self,
        cmd: PromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let command_id = cmd.command_id.clone();
        let thread_id = cmd.thread_id.clone();
        if let Err(error) = self.start_prompt_run(cmd, None, now, output) {
            self.settle_unstarted_prompt(
                &thread_id,
                command_id,
                RunOutcome::Aborted {
                    reason: Some(format!("prompt could not start: {error}")),
                    side_effect_status: SideEffectStatus::None,
                },
                now,
                output,
            );
        }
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
