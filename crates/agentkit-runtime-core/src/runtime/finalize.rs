//! Finalization phase: settle every already-received input without starting new external work.

use super::*;

impl Runtime {
    /// Applies finalization after Phases 2–4 have processed due deadlines, arrived results, and
    /// ingested commands. Runs that naturally completed already have their real terminal state;
    /// this pass keeps quiescent valid approvals and aborts/cleans up every other unfinished run,
    /// wait, compaction, and queued prompt. It never grants a slot or dispatches new work.
    pub(super) fn phase_finalize(
        &mut self,
        reason: &str,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        if !self.main_slot_queue.is_empty() || !self.sub_slot_queue.is_empty() {
            self.main_slot_queue.clear();
            self.sub_slot_queue.clear();
            self.unobserved_mutation = true;
        }

        let mut thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
        thread_ids.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });

        for tid in thread_ids {
            if self.finalize_preserves_waiting_approval(&tid) {
                continue;
            }
            let (status, active_wait, active_compaction, active_run) = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                let status = thread.status;
                let active_wait = thread.active_wait.take();
                let active_compaction = thread.active_compaction.take();
                let active_run = thread.active_run.take();
                (status, active_wait, active_compaction, active_run)
            };

            if let Some(comp) = active_compaction {
                self.remove_slot_waiter(&tid);
                self.abort_active_compaction(&tid, comp, Some(reason.to_string()), now, output);
            }

            if let Some(wait) = active_wait {
                if active_run.is_none()
                    && let Some(thread) = self.threads.get_mut(&tid)
                    && thread.status == ThreadStatus::WaitingAgents
                {
                    thread.status = ThreadStatus::Idle;
                }
                self.emit_aborted_wait_event(&tid, &wait, WaitOutcomeStatus::Aborted, now, output);
                if active_run.is_none() {
                    self.on_thread_became_wakeable(&tid, None, now, output);
                }
            }

            if let Some(run) = active_run {
                self.remove_slot_waiter(&tid);
                if let Some(thread) = self.threads.get_mut(&tid)
                    && thread.status != ThreadStatus::Closed
                {
                    thread.status = ThreadStatus::Idle;
                }
                let (run_id, step_id, trigger_command_id) =
                    (run.run_id, run.step_id, run.trigger_command_id.clone());
                let side_effect_status = self.cancel_active_run(
                    &tid,
                    run,
                    "aborted",
                    reason,
                    IssuedOpStatus::Cancelled,
                    Some(reason.to_string()),
                    now,
                    output,
                );
                self.settle_run_draining_queue(
                    &tid,
                    run_id,
                    step_id,
                    &trigger_command_id,
                    RunOutcome::Aborted {
                        reason: Some(reason.to_string()),
                        side_effect_status,
                    },
                    now,
                    output,
                );
            } else if status == ThreadStatus::WaitingAgents
                && let Some(thread) = self.threads.get_mut(&tid)
            {
                thread.status = ThreadStatus::Idle;
            }

            self.settle_thread_queued_prompts(
                &tid,
                RunOutcome::Aborted {
                    reason: Some(reason.to_string()),
                    side_effect_status: SideEffectStatus::None,
                },
                now,
                output,
            );
        }

        if !self.main_slot_queue.is_empty() || !self.sub_slot_queue.is_empty() {
            self.main_slot_queue.clear();
            self.sub_slot_queue.clear();
            self.unobserved_mutation = true;
        }
    }

    /// The only unfinished work finalization may keep is a purely quiescent, still-valid
    /// `WaitingApproval` pause, matching the recovery preservation rules.
    fn finalize_preserves_waiting_approval(&self, tid: &ThreadId) -> bool {
        let Some(thread) = self.threads.get(tid) else {
            return false;
        };
        if thread.status != ThreadStatus::WaitingApproval {
            return false;
        }
        let Some(run) = thread.active_run.as_ref() else {
            return false;
        };
        let Some(batch) = run.tool_batch.as_ref() else {
            return false;
        };
        batch.is_purely_quiescent_waiting_approval(run.active_model_op_id.is_some())
    }
}
