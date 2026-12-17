//! Crash recovery: rebuild a `Runtime` from a validated [`CoreCheckpoint`] plus the active
//! transcript window of every `Thread`, settling or preserving in-flight work without ever
//! replaying an operation.

use super::*;
use crate::checkpoint::{
    ActiveCompactionCheckpoint, ActiveRunCheckpoint, ActiveWaitCheckpoint, CheckpointCoverage,
    CheckpointExecutionFact, CoreCheckpoint, CoreCheckpointV3, RecoveryPolicy,
    WaitSourceCheckpoint,
};
use crate::identity::CallScope;
use crate::tool_batch::{BatchExecContext, QuiescentApprovalRecovery};

/// Why unfinished work is settled the way it is during recovery.
const RECOVER_INTERRUPTED: &str = "interrupted during runtime recovery";

/// One `Thread`'s checkpoint slice, held back until the recovery pass reaches that thread.
struct RecoverPayload {
    status: ThreadStatus,
    active_run: Option<ActiveRunCheckpoint>,
    active_wait: Option<ActiveWaitCheckpoint>,
    active_compaction: Option<ActiveCompactionCheckpoint>,
}

impl Runtime {
    /// Rebuilds a `Runtime` from a validated `checkpoint` and the active transcript window of
    /// every `Thread`, bumping `RuntimeIncarnation`, preserving all monotonic ID counters, and
    /// returning `(Runtime, StepOutput)` with the recovery events and operations the caller
    /// must commit before dispatching anything.
    ///
    /// `active_entries[thread_id]` must be the complete in-memory window of that thread: every
    /// entry from its `active_from_entry_id` (or its first entry) up to and including
    /// `leaf_id`, in order. A thread without a `leaf_id` must supply no entries.
    ///
    /// Recovery never replays `RunModel`, `AuthorizeTool`, or `RunTool`. An in-flight `RunTool`
    /// is settled as `interrupted` with `SideEffectStatus::Unknown` because the tool may have
    /// had external effects before the crash; `RunModel` and `AuthorizeTool` settle with
    /// `SideEffectStatus::None`. Only a purely quiescent `WaitingApproval` pause survives, and
    /// only under [`RecoveryPolicy::PreserveValidApprovals`] while its approval deadline is
    /// still ahead; its approvals are re-requested under fresh `OperationId`s in the returned
    /// `StepOutput`.
    ///
    /// The returned `state_changed` is always `true`: the incarnation bump alone is a durable
    /// change the caller has to commit.
    pub fn recover(
        config: RuntimeConfig,
        checkpoint: CoreCheckpoint,
        active_entries: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
        logical_time: LogicalTime,
        policy: RecoveryPolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        let checkpoint = CoreCheckpointV3::from_v2(checkpoint)?;
        Self::recover_validated(config, checkpoint, active_entries, logical_time, policy)
    }

    /// Recovers from an explicitly decoded v3 checkpoint, restoring retained execution
    /// operation identities for completed items of active/suspended batches. Legacy v2
    /// checkpoints continue to use [`Runtime::recover`] and stay marked `legacy_partial`.
    pub fn recover_v3(
        config: RuntimeConfig,
        checkpoint: CoreCheckpointV3,
        active_entries: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
        logical_time: LogicalTime,
        policy: RecoveryPolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        checkpoint.validate()?;
        Self::recover_validated(config, checkpoint, active_entries, logical_time, policy)
    }

    fn recover_validated(
        config: RuntimeConfig,
        checkpoint: CoreCheckpointV3,
        active_entries: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
        logical_time: LogicalTime,
        policy: RecoveryPolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        validate_config(&config)?;
        let CoreCheckpointV3 {
            body: checkpoint,
            execution_facts,
            run_facts,
            coverage: source_coverage,
        } = checkpoint;
        if checkpoint.session_id != config.session_id {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "checkpoint session_id `{}` does not match config session_id `{}`",
                    checkpoint.session_id, config.session_id
                ),
            });
        }
        if logical_time < checkpoint.last_logical_time {
            return Err(CoreError::NonMonotonicTime {
                previous: checkpoint.last_logical_time,
                provided: logical_time,
            });
        }
        validate_active_entries(&checkpoint, &active_entries)?;

        let CoreCheckpoint {
            session_id: _,
            schema_version: _,
            runtime_incarnation,
            last_logical_time: _,
            counters,
            known_thread_ids,
            main_slot_queue: _,
            sub_slot_queue: _,
            threads: thread_checkpoints,
        } = checkpoint;

        let mut active_entries = active_entries;
        let mut threads = BTreeMap::new();
        let mut payloads = BTreeMap::new();
        let seeded_run_facts = Self::seed_recovered_run_facts(&thread_checkpoints, &run_facts);
        let coverage_legacy = source_coverage == CheckpointCoverage::LegacyPartial
            || seeded_run_facts
                .values()
                .any(|facts| facts.coverage == CheckpointCoverage::LegacyPartial);
        for t in thread_checkpoints {
            let entries = active_entries.remove(&t.thread_id).unwrap_or_default();
            let mut state = ThreadState::new(
                t.thread_id.clone(),
                t.parent_thread_id.clone(),
                t.forked_from.clone(),
                t.depth,
                t.created_at,
                t.pinned_system_prompt.clone(),
                entries,
                t.suppress_parent_notify,
            );
            state.status = t.status;
            state.active_from_entry_id = t.active_from_entry_id;
            state.pending_child_notices = t.pending_child_notices.into();
            state.last_run_id = t.last_run_id;
            state.last_run_outcome = t.last_run_outcome.clone();
            state.queued_prompts = t.queued_prompts.into();
            threads.insert(t.thread_id.clone(), state);
            payloads.insert(
                t.thread_id.clone(),
                RecoverPayload {
                    status: t.status,
                    active_run: t.active_run,
                    active_wait: t.active_wait,
                    active_compaction: t.active_compaction,
                },
            );
        }

        // Slot queues start empty: recovered runs hold no slot, and the next `step()` re-grants
        // slots in its Phase 5 from scratch.
        let mut runtime = Self {
            config,
            runtime_incarnation: runtime_incarnation.next(),
            last_logical_time: logical_time,
            counters,
            known_thread_ids,
            threads,
            issued_ops: BTreeMap::new(),
            main_slot_queue: VecDeque::new(),
            sub_slot_queue: VecDeque::new(),
            pending_commands: VecDeque::new(),
            compaction_accepted_prompts: BTreeSet::new(),
            pending_results: VecDeque::new(),
            compaction_terminal_this_tick: BTreeMap::new(),
            run_facts: seeded_run_facts,
            coverage_legacy,
            unobserved_mutation: false,
        };

        let mut output = StepOutput::default();

        // Pass A, bottom-up (deepest first, tie-broken by ThreadId) so every child has its
        // final recovered status before a parent evaluates its WaitingAgents wait.
        let mut bottom_up_ids: Vec<ThreadId> = runtime.threads.keys().cloned().collect();
        bottom_up_ids.sort_by(|a, b| {
            runtime
                .thread_depth(b)
                .cmp(&runtime.thread_depth(a))
                .then_with(|| a.cmp(b))
        });

        let mut deferred_waiters = Vec::new();
        for tid in &bottom_up_ids {
            let Some(payload) = payloads.remove(tid) else {
                continue;
            };
            if payload.status == ThreadStatus::WaitingAgents || payload.active_wait.is_some() {
                deferred_waiters.push((tid.clone(), payload));
                continue;
            }
            runtime.recover_thread_non_wait(
                tid,
                payload,
                logical_time,
                policy,
                &execution_facts,
                &mut output,
            );
        }

        // Pass B: waiters, now that every descendant status is final.
        for (tid, payload) in deferred_waiters {
            runtime.recover_thread_wait(&tid, payload, logical_time, &execution_facts, &mut output);
        }

        runtime.phase_compute_wakeup(&mut output);
        runtime.finalize_run_facts(&mut output);
        output.state_changed = true;
        Ok((runtime, output))
    }

    #[allow(clippy::too_many_arguments)]
    fn recover_thread_non_wait(
        &mut self,
        tid: &ThreadId,
        payload: RecoverPayload,
        now: LogicalTime,
        policy: RecoveryPolicy,
        execution_facts: &[CheckpointExecutionFact],
        output: &mut StepOutput,
    ) {
        let RecoverPayload {
            status,
            active_run,
            active_wait: _,
            active_compaction,
        } = payload;

        // 1. Interrupted compaction: the stale summary is discarded, the run it suspended (if
        //    any) and every queued prompt settle terminally. Pending child notices stay.
        if status == ThreadStatus::Compacting || active_compaction.is_some() {
            let error =
                OperationError::compaction_failed("compaction interrupted during runtime recovery");
            let outcome = RunOutcome::Failed {
                error: error.clone(),
            };
            if let Some(comp) = active_compaction {
                output.events.push(self.durable_event(
                    tid.clone(),
                    comp.trigger_command_id,
                    None,
                    None,
                    now,
                    RuntimeEventPayload::CompactionFailed {
                        operation_id: comp.operation_id,
                        source_leaf_id: comp.source_leaf_id,
                        context_hash: comp.context_hash,
                        reason: comp.reason,
                        error,
                    },
                ));
                if let Some(run) = comp.suspended_run {
                    if let Some(thread) = self.threads.get_mut(tid) {
                        thread.last_run_id = Some(run.run_id);
                    }
                    self.push_run_settled(
                        tid,
                        run.trigger_command_id,
                        Some(run.run_id),
                        Some(run.step_id),
                        now,
                        outcome.clone(),
                        output,
                    );
                }
                for prompt in comp.queued_prompts {
                    self.push_run_settled(
                        tid,
                        prompt.command_id,
                        None,
                        None,
                        now,
                        outcome.clone(),
                        output,
                    );
                }
            }
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.last_run_outcome = Some(outcome.clone());
                thread.status = ThreadStatus::Errored;
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            return;
        }

        // 2. In-flight run.
        if let Some(run_cp) = active_run {
            let run_id = run_cp.run_id;
            let step_id = run_cp.step_id;
            let trigger_command_id = run_cp.trigger_command_id.clone();
            let mut run_cp = run_cp;
            let mut batch = run_cp.tool_batch.take().map(ToolBatch::from_checkpoint);
            if let Some(batch) = batch.as_mut() {
                batch.bind_call_scope(&CallScope {
                    session_id: self.config.session_id.clone(),
                    thread_id: tid.clone(),
                    run_id,
                    step_id,
                    runtime_incarnation: RuntimeIncarnation(
                        self.runtime_incarnation.0.saturating_sub(1),
                    ),
                });
                batch.apply_execution_facts(tid, run_id, step_id, execution_facts);
            }
            let ctx = RunStepContext {
                thread_id: tid,
                run_id,
                step_id,
                trigger_cmd: &trigger_command_id,
                now,
            };

            // A purely quiescent approval pause is the one thing recovery may keep.
            if let Some(mut batch) = batch
                .take_if(|b| b.is_purely_quiescent_waiting_approval(run_cp.has_in_flight_model))
            {
                let recovery = batch.recover_quiescent_approvals(
                    BatchExecContext {
                        runtime_incarnation: self.runtime_incarnation,
                        thread_id: tid,
                        run_id,
                        step_id,
                    },
                    now,
                    policy,
                    &mut self.counters,
                );
                match recovery {
                    QuiescentApprovalRecovery::Preserved {
                        dispatches,
                        events,
                        call_facts,
                    } => {
                        output.call_facts.extend(call_facts);
                        for payload in events {
                            output.events.push(self.durable_event(
                                tid.clone(),
                                Some(trigger_command_id.clone()),
                                Some(run_id),
                                Some(step_id),
                                now,
                                payload,
                            ));
                        }
                        for dispatched in dispatches {
                            let op_id = dispatched.operation.operation_id();
                            let kind = dispatched.operation.kind();
                            self.record_issued_op(
                                op_id,
                                IssuedOperationRecord::active(kind, tid.clone())
                                    .with_run_step(Some(run_id), Some(step_id))
                                    .with_call_id(Some(dispatched.call_id))
                                    .with_approval_deadline(dispatched.approval_deadline),
                            );
                            output.operations.push(dispatched.operation);
                        }
                        let mut recovered_run = ActiveRun::from_checkpoint(ActiveRunCheckpoint {
                            tool_batch: None,
                            ..run_cp
                        });
                        recovered_run.phase = RunPhase::AwaitTools;
                        recovered_run.tool_batch = Some(batch);
                        if let Some(thread) = self.threads.get_mut(tid) {
                            thread.status = ThreadStatus::WaitingApproval;
                            thread.active_run = Some(recovered_run);
                        }
                    }
                    QuiescentApprovalRecovery::ExpiredAndSettled {
                        events,
                        call_facts,
                        reason,
                    } => {
                        output.call_facts.extend(call_facts);
                        for payload in events {
                            output.events.push(self.durable_event(
                                tid.clone(),
                                Some(trigger_command_id.clone()),
                                Some(run_id),
                                Some(step_id),
                                now,
                                payload,
                            ));
                        }
                        let write_pause_reason = batch.write_pause_reason();
                        let batch_side_effect = batch.aggregate_side_effect_status();
                        self.commit_tool_batch_to_transcript(ctx, batch, output);
                        let outcome = if let Some(reason) = write_pause_reason {
                            RunOutcome::Failed {
                                error: OperationError::write_paused(reason)
                                    .with_side_effect_status(batch_side_effect),
                            }
                        } else {
                            RunOutcome::Interrupted {
                                reason,
                                side_effect_status: SideEffectStatus::None,
                            }
                        };
                        self.settle_recovered_run_errored(ctx, outcome, output);
                    }
                }
                return;
            }

            // Everything else settles honestly with zero replay: unfinished `RunTool` calls
            // are `interrupted` with unknown side effects.
            let mut aggregate_se = SideEffectStatus::None;
            let mut write_pause_reason = None;
            if let Some(mut batch) = batch {
                let settle = batch.settle_for_recover(RECOVER_INTERRUPTED);
                output.call_facts.extend(settle.call_facts);
                for payload in settle.events {
                    output.events.push(self.durable_event(
                        tid.clone(),
                        Some(trigger_command_id.clone()),
                        Some(run_id),
                        Some(step_id),
                        now,
                        payload,
                    ));
                }
                aggregate_se = settle.aggregate_side_effect_status;
                write_pause_reason = batch.write_pause_reason();
                self.commit_tool_batch_to_transcript(ctx, batch, output);
            }
            let outcome = if let Some(reason) = write_pause_reason {
                RunOutcome::Failed {
                    error: OperationError::write_paused(reason)
                        .with_side_effect_status(aggregate_se),
                }
            } else {
                RunOutcome::Interrupted {
                    reason: RECOVER_INTERRUPTED.to_string(),
                    side_effect_status: aggregate_se,
                }
            };
            self.settle_recovered_run_errored(ctx, outcome, output);
            return;
        }

        // 3. No in-flight run.
        match status {
            ThreadStatus::Running => {
                let outcome = RunOutcome::Interrupted {
                    reason: RECOVER_INTERRUPTED.to_string(),
                    side_effect_status: SideEffectStatus::None,
                };
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = ThreadStatus::Errored;
                    thread.last_run_outcome = Some(outcome.clone());
                }
                self.settle_thread_queued_prompts(tid, outcome, now, output);
            }
            ThreadStatus::WaitingApproval => {
                // `CoreCheckpoint::validate()` rejects `WaitingApproval` without `active_run`,
                // so a valid checkpoint reaches this arm only when `active_run` was handled above.
                unreachable!("validated WaitingApproval thread always carries active_run")
            }
            ThreadStatus::Closed => {
                let outcome = RunOutcome::Interrupted {
                    reason: "thread closed during runtime recovery".to_string(),
                    side_effect_status: SideEffectStatus::None,
                };
                self.settle_thread_queued_prompts(tid, outcome, now, output);
            }
            ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {}
            // Interrupted compaction returned above and waiters are handled in the waiter pass.
            ThreadStatus::Compacting | ThreadStatus::WaitingAgents => {}
        }
    }

    fn recover_thread_wait(
        &mut self,
        tid: &ThreadId,
        payload: RecoverPayload,
        now: LogicalTime,
        execution_facts: &[CheckpointExecutionFact],
        output: &mut StepOutput,
    ) {
        let RecoverPayload {
            active_wait,
            active_run,
            ..
        } = payload;

        let Some(wait) = active_wait else {
            let outcome = RunOutcome::Interrupted {
                reason: "wait interrupted during runtime recovery".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.status = if active_run.is_some() {
                    ThreadStatus::Errored
                } else {
                    ThreadStatus::Idle
                };
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            return;
        };

        // A wait never resumes: the waiter learns how its targets ended up.
        let result = self.build_wait_result_from_targets(
            &wait.targets,
            wait.mode,
            WaitOutcomeStatus::Recovered,
        );
        match wait.source {
            WaitSourceCheckpoint::Command { command_id } => {
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = ThreadStatus::Idle;
                }
                output.events.push(self.durable_event(
                    tid.clone(),
                    Some(command_id),
                    None,
                    None,
                    now,
                    RuntimeEventPayload::WaitCompleted {
                        call_id: None,
                        result,
                    },
                ));
            }
            WaitSourceCheckpoint::ToolCall {
                call_index,
                call_id,
                run_id,
                step_id,
                trigger_command_id,
            } => {
                let result_json = serde_json::to_value(&result).unwrap_or(Value::Null);
                output.events.push(self.durable_event(
                    tid.clone(),
                    Some(trigger_command_id.clone()),
                    Some(run_id),
                    Some(step_id),
                    now,
                    RuntimeEventPayload::WaitCompleted {
                        call_id: Some(call_id),
                        result,
                    },
                ));

                let mut aggregate_se = SideEffectStatus::None;
                let mut write_pause_reason = None;
                if let Some(batch_cp) = active_run.and_then(|r| r.tool_batch) {
                    let mut batch = ToolBatch::from_checkpoint(batch_cp);
                    batch.bind_call_scope(&CallScope {
                        session_id: self.config.session_id.clone(),
                        thread_id: tid.clone(),
                        run_id,
                        step_id,
                        runtime_incarnation: RuntimeIncarnation(
                            self.runtime_incarnation.0.saturating_sub(1),
                        ),
                    });
                    batch.apply_execution_facts(tid, run_id, step_id, execution_facts);
                    if let Some(settlement) =
                        batch.complete_collab_ok(call_index, result_json, SideEffectStatus::None)
                    {
                        output.call_facts.push(settlement.fact);
                        output.events.push(self.durable_event(
                            tid.clone(),
                            Some(trigger_command_id.clone()),
                            Some(run_id),
                            Some(step_id),
                            now,
                            settlement.event,
                        ));
                    }
                    let settle = batch.settle_for_recover(RECOVER_INTERRUPTED);
                    output.call_facts.extend(settle.call_facts);
                    for payload in settle.events {
                        output.events.push(self.durable_event(
                            tid.clone(),
                            Some(trigger_command_id.clone()),
                            Some(run_id),
                            Some(step_id),
                            now,
                            payload,
                        ));
                    }
                    aggregate_se = settle.aggregate_side_effect_status;
                    write_pause_reason = batch.write_pause_reason();
                    self.commit_tool_batch_to_transcript(
                        RunStepContext {
                            thread_id: tid,
                            run_id,
                            step_id,
                            trigger_cmd: &trigger_command_id,
                            now,
                        },
                        batch,
                        output,
                    );
                }

                let outcome = if let Some(reason) = write_pause_reason {
                    RunOutcome::Failed {
                        error: OperationError::write_paused(reason)
                            .with_side_effect_status(aggregate_se),
                    }
                } else {
                    RunOutcome::Interrupted {
                        reason: "interrupted during runtime recovery (wait recovered)".to_string(),
                        side_effect_status: aggregate_se,
                    }
                };
                self.settle_recovered_run_errored(
                    RunStepContext {
                        thread_id: tid,
                        run_id,
                        step_id,
                        trigger_cmd: &trigger_command_id,
                        now,
                    },
                    outcome,
                    output,
                );
            }
        }
    }

    /// Marks an interrupted thread `Errored`, emits its terminal `RunSettled`, and settles
    /// any queued prompts with the same outcome.
    fn settle_recovered_run_errored(
        &mut self,
        ctx: RunStepContext<'_>,
        outcome: RunOutcome,
        output: &mut StepOutput,
    ) {
        if let Some(thread) = self.threads.get_mut(ctx.thread_id) {
            thread.status = ThreadStatus::Errored;
            thread.last_run_id = Some(ctx.run_id);
            thread.last_run_outcome = Some(outcome.clone());
        }
        self.push_run_settled(
            ctx.thread_id,
            ctx.trigger_cmd.clone(),
            Some(ctx.run_id),
            Some(ctx.step_id),
            ctx.now,
            outcome.clone(),
            output,
        );
        self.settle_thread_queued_prompts(ctx.thread_id, outcome, ctx.now, output);
    }

    /// Announces how a command's work ended during recovery without going through a run.
    #[allow(clippy::too_many_arguments)]
    fn push_run_settled(
        &self,
        thread_id: &ThreadId,
        command_id: CommandId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        now: LogicalTime,
        outcome: RunOutcome,
        output: &mut StepOutput,
    ) {
        output.events.push(self.durable_event(
            thread_id.clone(),
            Some(command_id),
            run_id,
            step_id,
            now,
            RuntimeEventPayload::RunSettled {
                outcome,
                run_facts: None,
            },
        ));
    }
}

/// Checks that `active_entries` supplies exactly the active window `checkpoint` describes:
/// strictly increasing ids below `counters.next_entry_id`, linked by adjacent
/// `parent_entry_id` predecessors, ending at `leaf_id`, and starting at
/// `active_from_entry_id` whenever the thread has been compacted. Entry ids may skip numbers
/// belonging to other threads; a retained first entry may point at a trimmed predecessor only
/// at a known window boundary (compaction or Fork).
fn validate_active_entries(
    checkpoint: &CoreCheckpoint,
    active_entries: &BTreeMap<ThreadId, Vec<TranscriptEntry>>,
) -> Result<(), CoreError> {
    let corrupted = |message: String| CoreError::CorruptedCheckpoint { message };

    for (tid, entries) in active_entries {
        validate_thread_id(tid)?;
        let Some(thread) = checkpoint.threads.iter().find(|t| &t.thread_id == tid) else {
            return Err(corrupted(format!(
                "active_entries references thread `{tid}` absent from checkpoint"
            )));
        };
        let Some(leaf_id) = thread.leaf_id else {
            if entries.is_empty() {
                continue;
            }
            return Err(corrupted(format!(
                "thread `{tid}` has no leaf_id but active_entries holds {} entries",
                entries.len()
            )));
        };
        let Some(first) = entries.first() else {
            return Err(corrupted(format!(
                "thread `{tid}` has leaf_id {leaf_id} but active_entries is empty"
            )));
        };
        let Some(last) = entries.last() else {
            unreachable!("checked nonempty above");
        };
        let mut prev: Option<&TranscriptEntry> = None;
        for entry in entries {
            if let Some(prev) = prev {
                if entry.entry_id <= prev.entry_id {
                    return Err(corrupted(format!(
                        "active entries for thread `{tid}` have non-increasing entry_id ({} after {})",
                        entry.entry_id, prev.entry_id
                    )));
                }
                let expected_parent = Some(prev.entry_id);
                if entry.parent_entry_id != expected_parent {
                    return Err(corrupted(format!(
                        "active entries for thread `{tid}` break the predecessor chain at entry {}: parent_entry_id is {:?}, expected {:?}",
                        entry.entry_id, entry.parent_entry_id, expected_parent
                    )));
                }
            }
            if entry.entry_id.0 >= checkpoint.counters.next_entry_id {
                return Err(corrupted(format!(
                    "active entries for thread `{tid}` have entry_id ({}) >= counters.next_entry_id ({})",
                    entry.entry_id, checkpoint.counters.next_entry_id
                )));
            }
            if let Some(parent) = entry.parent_entry_id
                && parent.0 >= entry.entry_id.0
            {
                return Err(corrupted(format!(
                    "active entry {} on thread `{tid}` has parent_entry_id {parent} which is not older than the entry",
                    entry.entry_id
                )));
            }
            if let Some(run_id) = entry.run_id
                && run_id.0 >= checkpoint.counters.next_run_id
            {
                return Err(corrupted(format!(
                    "active entry {} on thread `{tid}` has run_id ({run_id}) >= counters.next_run_id ({})",
                    entry.entry_id, checkpoint.counters.next_run_id
                )));
            }
            if let Some(step_id) = entry.step_id
                && step_id.0 >= checkpoint.counters.next_step_id
            {
                return Err(corrupted(format!(
                    "active entry {} on thread `{tid}` has step_id ({step_id}) >= counters.next_step_id ({})",
                    entry.entry_id, checkpoint.counters.next_step_id
                )));
            }
            validate_window_entry_kind(tid, entry)?;
            prev = Some(entry);
        }
        if last.entry_id != leaf_id {
            return Err(corrupted(format!(
                "active entries for thread `{tid}` end at {} but leaf_id is {leaf_id}",
                last.entry_id
            )));
        }
        match thread.active_from_entry_id {
            Some(from) => {
                if first.entry_id != from {
                    return Err(corrupted(format!(
                        "active entries for thread `{tid}` start at {} but active_from_entry_id is {from}",
                        first.entry_id
                    )));
                }
            }
            None => {
                if let Some(parent) = first.parent_entry_id {
                    // A legacy v2 Fork seed did not record its window start, so a parent
                    // window compacted before the copy can legitimately leave the first
                    // copied entry pointing at a trimmed predecessor. New Fork seeds record
                    // their start in `active_from_entry_id`; for this legacy case we can only
                    // bound the copied prefix by `forked_from` and cannot prove a missing
                    // leading text entry, so legal v2 replays are not rejected here.
                    let Some((_, fork_leaf)) = &thread.forked_from else {
                        return Err(corrupted(format!(
                            "active entries for thread `{tid}` start at {} with outside parent {parent}, but the thread is neither compacted nor forked",
                            first.entry_id
                        )));
                    };
                    if first.entry_id.0 > fork_leaf.0 {
                        return Err(corrupted(format!(
                            "active entries for thread `{tid}` start at {} beyond forked_from leaf {fork_leaf} while referencing outside parent {parent}",
                            first.entry_id
                        )));
                    }
                }
            }
        }
        validate_window_tool_pairing(tid, entries)?;
    }

    for thread in &checkpoint.threads {
        if let Some(leaf_id) = thread.leaf_id
            && !active_entries.contains_key(&thread.thread_id)
        {
            return Err(corrupted(format!(
                "thread `{}` has leaf_id {leaf_id} but active_entries has no window for it",
                thread.thread_id
            )));
        }
    }
    Ok(())
}

/// Validates entry-kind-specific boundaries that can be checked from the entry itself:
/// a compaction barrier must link back to its `source_leaf_id` and keep a strictly older
/// `first_kept_entry_id` when present.
fn validate_window_entry_kind(
    thread_id: &ThreadId,
    entry: &TranscriptEntry,
) -> Result<(), CoreError> {
    if let TranscriptEntryKind::Compaction {
        source_leaf_id,
        first_kept_entry_id,
        ..
    } = &entry.kind
    {
        if entry.parent_entry_id != Some(*source_leaf_id) {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "compaction barrier entry {} on thread `{thread_id}` has parent_entry_id {:?}, expected source_leaf_id {source_leaf_id}",
                    entry.entry_id, entry.parent_entry_id
                ),
            });
        }
        if let Some(kept) = first_kept_entry_id
            && kept.0 >= entry.entry_id.0
        {
            return Err(CoreError::CorruptedCheckpoint {
                message: format!(
                    "compaction barrier entry {} on thread `{thread_id}` has first_kept_entry_id {kept} not older than the barrier",
                    entry.entry_id
                ),
            });
        }
    }
    Ok(())
}

/// A ToolResult block in the window must pair with a preceding ToolUse block in the same
/// window. Compaction never splits an atomic tool group and Fork only copies complete groups,
/// so an orphan ToolResult means a required earlier entry was dropped.
fn validate_window_tool_pairing(
    thread_id: &ThreadId,
    entries: &[TranscriptEntry],
) -> Result<(), CoreError> {
    let mut open_tool_uses: Vec<ToolCallId> = Vec::new();
    for entry in entries {
        let TranscriptEntryKind::Message { message } = &entry.kind else {
            continue;
        };
        for block in &message.content {
            match block {
                ContentBlock::ToolUse { call_id, .. } => {
                    open_tool_uses.push(call_id.clone());
                }
                ContentBlock::ToolResult { call_id, .. } => {
                    if let Some(pos) = open_tool_uses.iter().position(|id| id == call_id) {
                        open_tool_uses.remove(pos);
                    } else {
                        return Err(CoreError::CorruptedCheckpoint {
                            message: format!(
                                "active entries for thread `{thread_id}` contain tool result for `{call_id}` at entry {} without a preceding ToolUse in the window",
                                entry.entry_id
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}
