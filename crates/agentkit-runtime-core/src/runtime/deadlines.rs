//! Phase 2 (deadline expiration) and the earliest-wakeup computation that closes a step.

use super::*;

impl Runtime {
    /// Expires every deadline that is due at `now` (`now >= deadline`), in deterministic
    /// shallowest-thread-first order so a parent never observes a stale child status.
    pub(super) fn phase_expire_deadlines(
        &mut self,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) {
        let mut thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
        thread_ids.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });

        for tid in thread_ids {
            let mut timed_out_reason: Option<String> = None;
            let mut retry_due = false;

            if let Some(thread) = self.threads.get_mut(&tid)
                && let Some(run) = thread.active_run.as_mut()
            {
                // Run wall-clock timeout only ticks while active (paused in WaitingApproval and AwaitingSlot).
                if let Some(run_dl) = run.run_timeout.active_deadline()
                    && now.is_due(run_dl)
                {
                    timed_out_reason = Some("run timeout expired".to_string());
                } else if thread.status == ThreadStatus::Running
                    && run.phase == RunPhase::AwaitModel
                    && let Some(model_dl) = run.model_deadline
                    && now.is_due(model_dl)
                {
                    timed_out_reason = Some("model timeout expired".to_string());
                } else if thread.status == ThreadStatus::Running
                    && run.phase == RunPhase::RetryWait
                    && let Some(retry_at) = run.retry_at
                    && now.is_due(retry_at)
                {
                    run.retry_at = None;
                    run.phase = RunPhase::AwaitModel;
                    run.needs_model_dispatch = true;
                    retry_due = true;
                }
            }

            if let Some(reason) = timed_out_reason {
                self.remove_slot_waiter(&tid);
                let (run, cancelled_wait) = {
                    let Some(thread) = self.threads.get_mut(&tid) else {
                        continue;
                    };
                    let cancelled_wait = thread.active_wait.take();
                    let run = thread.active_run.take();
                    if run.is_some() {
                        thread.status = ThreadStatus::Errored;
                    }
                    (run, cancelled_wait)
                };
                if let Some(wait) = cancelled_wait {
                    self.emit_aborted_wait_event(
                        &tid,
                        &wait,
                        WaitOutcomeStatus::TimedOut,
                        now,
                        output,
                    );
                }
                if let Some(run) = run {
                    let (run_id, step_id, trigger_command_id) =
                        (run.run_id, run.step_id, run.trigger_command_id.clone());
                    let side_effect_status = self.cancel_active_run(
                        &tid,
                        run,
                        "timeout",
                        &reason,
                        IssuedOpStatus::TimedOut,
                        Some(reason.clone()),
                        now,
                        proofs,
                        output,
                    );
                    self.settle_run_draining_queue(
                        &tid,
                        run_id,
                        step_id,
                        &trigger_command_id,
                        RunOutcome::Failed {
                            error: OperationError::timeout(reason, side_effect_status),
                        },
                        None,
                        now,
                        output,
                    );
                }
                continue;
            }

            if retry_due {
                // Phase 5 will emit the retry RunModel operation.
                continue;
            }

            // Expire due compaction timeout (now >= compaction_deadline): cancel CompactContext,
            // retain queued ChildNotices, and settle all queued Prompts (plus any suspended overflow Run)
            // immediately with Failed(CompactionFailed) — never auto-starting RunModel.
            let expired_compaction = self.threads.get_mut(&tid).and_then(|t| {
                if t.status == ThreadStatus::Compacting
                    && t.active_compaction
                        .as_ref()
                        .and_then(|c| c.deadline)
                        .is_some_and(|dl| now.is_due(dl))
                {
                    t.active_compaction.take()
                } else {
                    None
                }
            });
            if let Some(comp) = expired_compaction {
                self.emit_cancel_operation(
                    CancelOpRequest {
                        thread_id: &tid,
                        run_id: None,
                        step_id: None,
                        target_operation_id: comp.operation_id,
                        target_operation_kind: OperationKind::CompactContext,
                        target_status: IssuedOpStatus::TimedOut,
                        reason: Some("compaction timeout expired".to_string()),
                    },
                    output,
                );
                let err = OperationError::compaction_failed("compaction timeout expired");
                self.fail_active_compaction(&tid, comp, err, now, output);
                continue;
            }

            // Expire due wait_timeout (now >= wait_deadline): settles ONLY the waiter, never aborts children!
            let wait_due = self.threads.get(&tid).is_some_and(|t| {
                t.status == ThreadStatus::WaitingAgents
                    && t.active_wait
                        .as_ref()
                        .and_then(|w| w.deadline)
                        .is_some_and(|dl| now.is_due(dl))
            });
            if wait_due {
                self.settle_active_wait(&tid, WaitOutcomeStatus::TimedOut, now, output);
                continue;
            }

            // Expire any due approval deadlines (now >= approval_deadline), regardless of whether
            // the thread is quiescent in WaitingApproval or in a mixed shared batch / AwaitingSlot.
            let approval_exp = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                let is_sub = thread.parent_thread_id.is_some();
                let Some(run) = thread.active_run.as_mut() else {
                    continue;
                };
                let Some(batch) = run.tool_batch.as_mut() else {
                    continue;
                };
                let exp = batch.expire_due_approvals(now);
                if exp.expired_op_ids.is_empty() {
                    None
                } else {
                    let wake_for_slot = exp.abort_run.is_none()
                        && thread.status == ThreadStatus::WaitingApproval
                        && batch.has_runnable_work();
                    if wake_for_slot {
                        thread.status = ThreadStatus::Running;
                        run.phase = RunPhase::AwaitingSlot;
                        run.holds_slot = false;
                    }
                    Some((
                        exp,
                        run.run_id,
                        run.step_id,
                        run.trigger_command_id.clone(),
                        wake_for_slot,
                        is_sub,
                    ))
                }
            };

            if let Some((exp, run_id, step_id, trigger_cmd, wake_for_slot, is_sub)) = approval_exp {
                for op_id in exp.expired_op_ids {
                    if let Some(rec) = self.issued_ops.get_mut(&op_id) {
                        rec.status = IssuedOpStatus::TimedOut;
                    }
                }
                output.call_facts.extend(exp.call_facts);
                for payload in exp.events {
                    output.events.push(self.durable_event(
                        tid.clone(),
                        Some(trigger_cmd.clone()),
                        Some(run_id),
                        Some(step_id),
                        now,
                        payload,
                    ));
                }
                if let Some(abort_reason) = exp.abort_run {
                    self.abort_run_from_approval_policy(
                        &tid,
                        "approval_expired",
                        abort_reason,
                        now,
                        proofs,
                        output,
                    );
                } else if wake_for_slot {
                    self.enqueue_slot_waiter(tid, is_sub);
                }
            }
        }
    }

    /// Computes the earliest pending wakeup across all threads (approval deadlines, wait
    /// timeouts, compaction deadlines, model retries; paused run_timeouts contribute `None`).
    pub(super) fn phase_compute_wakeup(&self, output: &mut StepOutput) {
        fn earliest(current: Option<LogicalTime>, candidate: LogicalTime) -> LogicalTime {
            match current {
                Some(curr) => curr.min(candidate),
                None => candidate,
            }
        }

        let mut wakeups: Option<LogicalTime> = None;
        for thread in self.threads.values() {
            if let Some(comp_dl) = thread.active_compaction.as_ref().and_then(|c| c.deadline) {
                wakeups = Some(earliest(wakeups, comp_dl));
            }
            if let Some(wait_dl) = thread.active_wait.as_ref().and_then(|w| w.deadline) {
                wakeups = Some(earliest(wakeups, wait_dl));
            }
            if let Some(run) = &thread.active_run {
                let approval_dl = run
                    .tool_batch
                    .as_ref()
                    .and_then(ToolBatch::earliest_approval_deadline);
                for candidate in [
                    run.retry_at,
                    run.model_deadline,
                    run.run_timeout.active_deadline(),
                    approval_dl,
                ]
                .into_iter()
                .flatten()
                {
                    wakeups = Some(earliest(wakeups, candidate));
                }
            }
        }
        output.next_wakeup = wakeups;
    }
}
