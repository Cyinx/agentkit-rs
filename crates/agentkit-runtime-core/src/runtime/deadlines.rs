use super::*;

impl Runtime {
    pub(super) fn phase_expire_deadlines(&mut self, now: LogicalTime, output: &mut StepOutput) {
        if self.owner_fenced {
            return;
        }
        if let Some(retry) = self.persist_retry.as_mut()
            && let Some(retry_at) = retry.retry_at
            && now.is_due(retry_at)
        {
            retry.retry_at = None;
        }
        for phase in self.disk_orphan_cleanups.values_mut() {
            if let OrphanCleanupPhase::RetryDeleteWait {
                failed_attempts,
                retry_at,
            } = phase
                && now.is_due(*retry_at)
            {
                let attempts = *failed_attempts;
                *phase = OrphanCleanupPhase::PendingDeleteDispatch {
                    failed_attempts: attempts,
                };
            }
        }

        let mut thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
        thread_ids.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });
        let mut newly_closed_by_deadline = Vec::new();
        for tid in thread_ids {
            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.status == ThreadStatus::Closing
                && let Some(dl) = thread.closing_deadline
                && now.is_due(dl)
            {
                thread.closing_deadline = None;
                thread.status = ThreadStatus::Closed;
                let dirty_leaf = if thread.dirty_cut().is_some() {
                    Some(thread.leaf_id)
                } else {
                    None
                };
                if let Some(leaf) = dirty_leaf {
                    self.persist_exhausted_leaves.insert(tid.clone(), leaf);
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: None,
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadClosed,
                });
                newly_closed_by_deadline.push(tid);
                continue;
            }

            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.status == ThreadStatus::OrphanCleanupPending
                && let Some(OrphanCleanupPhase::RetryDeleteWait {
                    failed_attempts,
                    retry_at,
                }) = thread.orphan_cleanup.as_ref()
                && now.is_due(*retry_at)
            {
                let attempts = *failed_attempts;
                thread.orphan_cleanup = Some(OrphanCleanupPhase::PendingDeleteDispatch {
                    failed_attempts: attempts,
                });
                continue;
            }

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
                    let wait = thread.active_wait.take();
                    let Some(run) = thread.active_run.take() else {
                        continue;
                    };
                    thread.status = ThreadStatus::Errored;
                    (run, wait)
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

                let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
                if let Some(op_id) = run.active_model_op_id {
                    ops_to_cancel.push((op_id, OperationKind::RunModel));
                }

                let mut side_effect_status = SideEffectStatus::None;
                if let Some(mut batch) = run.tool_batch {
                    let cancel_res = batch.settle_for_cancel("timeout", &reason);
                    for approval_op_id in cancel_res.cancelled_approval_op_ids {
                        if let Some(rec) = self.issued_ops.get_mut(&approval_op_id) {
                            rec.status = IssuedOpStatus::Cancelled;
                        }
                    }
                    for payload in cancel_res.events {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(run.trigger_command_id.clone()),
                            run_id: Some(run.run_id),
                            step_id: Some(run.step_id),
                            payload,
                        });
                    }
                    ops_to_cancel.extend(cancel_res.ops_to_cancel);
                    side_effect_status = cancel_res.aggregate_side_effect_status;
                    self.append_durable_wal_entry_kinds(
                        &tid,
                        Some(run.run_id),
                        Some(run.step_id),
                        cancel_res.wal_entries,
                        now,
                    );
                    let _ = self.commit_tool_batch_to_transcript(
                        RunStepContext {
                            thread_id: &tid,
                            run_id: run.run_id,
                            step_id: run.step_id,
                            trigger_cmd: &run.trigger_command_id,
                            now,
                        },
                        batch,
                        output,
                    );
                }

                for (op_id, target_kind) in ops_to_cancel {
                    self.emit_cancel_operation(
                        CancelOpRequest {
                            thread_id: &tid,
                            run_id: Some(run.run_id),
                            step_id: Some(run.step_id),
                            target_operation_id: op_id,
                            target_operation_kind: target_kind,
                            target_status: IssuedOpStatus::TimedOut,
                            reason: Some(reason.clone()),
                        },
                        output,
                    );
                }

                let outcome = RunOutcome::Failed {
                    error: OperationError::timeout(reason, side_effect_status),
                };
                if let Some(thread) = self.threads.get_mut(&tid) {
                    thread.last_run_id = Some(run.run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                }
                self.mark_thread_snapshot_dirty(&tid);
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(run.trigger_command_id),
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: outcome.clone(),
                    },
                });
                self.settle_thread_queued_prompts(&tid, outcome.clone(), now, output);
                self.on_thread_became_wakeable(&tid, Some((run.run_id, outcome)), now, output);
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
                self.append_durable_wal_entry_kinds(
                    &tid,
                    Some(run_id),
                    Some(step_id),
                    exp.wal_entries,
                    now,
                );
                for payload in exp.events {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: Some(trigger_cmd.clone()),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload,
                    });
                }
                if let Some(abort_reason) = exp.abort_run {
                    self.abort_run_from_approval_policy(
                        &tid,
                        "approval_expired",
                        abort_reason,
                        now,
                        output,
                    );
                } else if wake_for_slot {
                    self.enqueue_slot_waiter(tid, is_sub);
                }
            }
        }

        for tid in newly_closed_by_deadline {
            self.on_thread_became_wakeable(&tid, None, now, output);
        }
    }
}
