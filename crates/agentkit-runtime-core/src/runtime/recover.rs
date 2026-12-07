//! Crash recovery: rebuild a `Runtime` from a validated [`CoreCheckpoint`] plus the active
//! transcript window of every `Thread`, settling or preserving in-flight work without ever
//! replaying an operation.

use super::*;
use crate::checkpoint::{
    ActiveCompactionCheckpoint, ActiveRunCheckpoint, ActiveWaitCheckpoint, CoreCheckpoint,
    RestorePolicy, WaitSourceCheckpoint,
};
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
    /// only under [`RestorePolicy::PreserveValidApprovals`] while its approval deadline is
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
        policy: RestorePolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        validate_config(&config)?;
        checkpoint.validate()?;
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
            pending_results: VecDeque::new(),
            compaction_terminal_this_tick: BTreeMap::new(),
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
            runtime.recover_thread_non_wait(tid, payload, logical_time, policy, &mut output);
        }

        // Pass B: waiters, now that every descendant status is final.
        for (tid, payload) in deferred_waiters {
            runtime.recover_thread_wait(&tid, payload, logical_time, &mut output);
        }

        runtime.phase_compute_wakeup(&mut output);
        output.state_changed = true;
        Ok((runtime, output))
    }

    fn recover_thread_non_wait(
        &mut self,
        tid: &ThreadId,
        payload: RecoverPayload,
        now: LogicalTime,
        policy: RestorePolicy,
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
                    QuiescentApprovalRecovery::Preserved { dispatches, events } => {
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
                        let mut restored_run = ActiveRun::from_checkpoint(ActiveRunCheckpoint {
                            tool_batch: None,
                            ..run_cp
                        });
                        restored_run.phase = RunPhase::AwaitTools;
                        restored_run.tool_batch = Some(batch);
                        if let Some(thread) = self.threads.get_mut(tid) {
                            thread.status = ThreadStatus::WaitingApproval;
                            thread.active_run = Some(restored_run);
                        }
                    }
                    QuiescentApprovalRecovery::ExpiredAndSettled { events, reason } => {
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
                        self.commit_tool_batch_to_transcript(ctx, batch, output);
                        let outcome = RunOutcome::Interrupted {
                            reason,
                            side_effect_status: SideEffectStatus::None,
                        };
                        if let Some(thread) = self.threads.get_mut(tid) {
                            thread.status = ThreadStatus::Errored;
                            thread.last_run_id = Some(run_id);
                            thread.last_run_outcome = Some(outcome.clone());
                        }
                        self.push_run_settled(
                            tid,
                            trigger_command_id,
                            Some(run_id),
                            Some(step_id),
                            now,
                            outcome.clone(),
                            output,
                        );
                        self.settle_thread_queued_prompts(tid, outcome, now, output);
                    }
                }
                return;
            }

            // Everything else settles honestly with zero replay: unfinished `RunTool` calls
            // are `interrupted` with unknown side effects.
            let mut aggregate_se = SideEffectStatus::None;
            if let Some(mut batch) = batch {
                let settle = batch.settle_for_recover(RECOVER_INTERRUPTED);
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
                self.commit_tool_batch_to_transcript(ctx, batch, output);
            }
            let outcome = RunOutcome::Interrupted {
                reason: RECOVER_INTERRUPTED.to_string(),
                side_effect_status: aggregate_se,
            };
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.status = ThreadStatus::Errored;
                thread.last_run_id = Some(run_id);
                thread.last_run_outcome = Some(outcome.clone());
            }
            self.push_run_settled(
                tid,
                trigger_command_id,
                Some(run_id),
                Some(step_id),
                now,
                outcome.clone(),
                output,
            );
            self.settle_thread_queued_prompts(tid, outcome, now, output);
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
                // A checkpoint without a run payload behind WaitingApproval has nothing to
                // preserve; the policy alone decides whether the pause is kept or expired.
                if policy == RestorePolicy::ExpireApprovals
                    && let Some(thread) = self.threads.get_mut(tid)
                {
                    thread.status = ThreadStatus::Errored;
                }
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
                if let Some(batch_cp) = active_run.and_then(|r| r.tool_batch) {
                    let mut batch = ToolBatch::from_checkpoint(batch_cp);
                    if let Some(payload) =
                        batch.complete_collab_ok(call_index, result_json, SideEffectStatus::None)
                    {
                        output.events.push(self.durable_event(
                            tid.clone(),
                            Some(trigger_command_id.clone()),
                            Some(run_id),
                            Some(step_id),
                            now,
                            payload,
                        ));
                    }
                    let settle = batch.settle_for_recover(RECOVER_INTERRUPTED);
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

                let outcome = RunOutcome::Interrupted {
                    reason: "interrupted during runtime recovery (wait recovered)".to_string(),
                    side_effect_status: aggregate_se,
                };
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = ThreadStatus::Errored;
                    thread.last_run_id = Some(run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                }
                self.push_run_settled(
                    tid,
                    trigger_command_id,
                    Some(run_id),
                    Some(step_id),
                    now,
                    outcome.clone(),
                    output,
                );
                self.settle_thread_queued_prompts(tid, outcome, now, output);
            }
        }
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
            RuntimeEventPayload::RunSettled { outcome },
        ));
    }
}

/// Checks that `active_entries` supplies exactly the active window `checkpoint` describes:
/// strictly increasing ids below `counters.next_entry_id`, ending at `leaf_id`, and starting
/// at `active_from_entry_id` whenever the thread has been compacted.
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
        let Some(last) = entries.last() else {
            return Err(corrupted(format!(
                "thread `{tid}` has leaf_id {leaf_id} but active_entries is empty"
            )));
        };
        let mut prev_id: Option<EntryId> = None;
        for entry in entries {
            if prev_id.is_some_and(|prev| entry.entry_id <= prev) {
                return Err(corrupted(format!(
                    "active entries for thread `{tid}` have non-increasing entry_id ({} after {prev_id:?})",
                    entry.entry_id
                )));
            }
            if entry.entry_id.0 >= checkpoint.counters.next_entry_id {
                return Err(corrupted(format!(
                    "active entries for thread `{tid}` have entry_id ({}) >= counters.next_entry_id ({})",
                    entry.entry_id, checkpoint.counters.next_entry_id
                )));
            }
            prev_id = Some(entry.entry_id);
        }
        if last.entry_id != leaf_id {
            return Err(corrupted(format!(
                "active entries for thread `{tid}` end at {} but leaf_id is {leaf_id}",
                last.entry_id
            )));
        }
        if let Some(from) = thread.active_from_entry_id
            && entries[0].entry_id != from
        {
            return Err(corrupted(format!(
                "active entries for thread `{tid}` start at {} but active_from_entry_id is {from}",
                entries[0].entry_id
            )));
        }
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
