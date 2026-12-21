//! Resolution of pending human approvals (`RuntimeCommand::ResolveApproval`).

use super::*;

impl Runtime {
    pub(super) fn handle_resolve_approval(
        &mut self,
        cmd: ResolveApprovalCommand,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let resolution = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id,
                });
            };
            let is_sub = thread.parent_thread_id.is_some();
            match thread.active_run.as_mut() {
                None => Err("approval no longer active (run already ended or aborted)"),
                Some(run) => match run.tool_batch.as_mut() {
                    None => Err("approval no longer active"),
                    Some(batch) => {
                        let run_id = run.run_id;
                        let step_id = run.step_id;
                        let res = batch.apply_resolve_approval(
                            cmd.operation_id,
                            cmd.decision,
                            cmd.reason.clone(),
                        );
                        if !res.resolved {
                            Err("approval already expired or resolved in this step")
                        } else {
                            let wake_for_slot = res.abort_run.is_none()
                                && thread.status == ThreadStatus::WaitingApproval
                                && batch.has_runnable_work();
                            if wake_for_slot {
                                thread.status = ThreadStatus::Running;
                                run.phase = RunPhase::AwaitingSlot;
                                run.holds_slot = false;
                            }
                            Ok((res, run_id, step_id, wake_for_slot, is_sub))
                        }
                    }
                },
            }
        };

        let (res, run_id, step_id, wake_for_slot, is_sub) = match resolution {
            Ok(resolved) => resolved,
            Err(reason) => {
                // The command was valid when buffered, but an earlier same-step command or
                // deadline already removed the approval it targets.
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Diagnostic,
                    thread_id: cmd.thread_id.clone(),
                    command_id: Some(cmd.command_id.clone()),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ApprovalResolutionRejected {
                        operation_id: cmd.operation_id,
                        call_id: cmd.call_id.clone(),
                        reason: reason.to_string(),
                    },
                });
                return match self.threads.get(&cmd.thread_id) {
                    None => Err(CoreError::ThreadNotFound {
                        thread_id: cmd.thread_id,
                    }),
                    Some(thread) => Err(self.resolve_approval_rejection_error(thread, &cmd)),
                };
            }
        };

        if let Some(rec) = self.issued_ops.get_mut(&cmd.operation_id) {
            rec.status = IssuedOpStatus::Completed;
        }
        output.call_facts.extend(res.call_facts);
        for payload in res.events {
            output.events.push(self.durable_event(
                cmd.thread_id.clone(),
                Some(cmd.command_id.clone()),
                Some(run_id),
                Some(step_id),
                now,
                payload,
            ));
        }
        if let Some(abort_reason) = res.abort_run {
            self.abort_run_from_approval_policy(
                &cmd.thread_id,
                "approval_denied",
                abort_reason,
                now,
                proofs,
                output,
            );
        } else if wake_for_slot {
            self.enqueue_slot_waiter(cmd.thread_id, is_sub);
        }
        Ok(())
    }

    /// Tears down the active run after a denied or expired approval whose frozen policy is
    /// `ApprovalRejectionAction::AbortRun`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn abort_run_from_approval_policy(
        &mut self,
        thread_id: &ThreadId,
        code: &str,
        reason: String,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) {
        self.remove_slot_waiter(thread_id);
        let run = {
            let Some(thread) = self.threads.get_mut(thread_id) else {
                return;
            };
            let Some(run) = thread.active_run.take() else {
                return;
            };
            thread.active_wait = None;
            thread.status = ThreadStatus::Idle;
            run
        };

        let (run_id, step_id, trigger_command_id) =
            (run.run_id, run.step_id, run.trigger_command_id.clone());
        let side_effect_status = self.cancel_active_run(
            thread_id,
            run,
            code,
            &reason,
            IssuedOpStatus::Cancelled,
            Some(reason.clone()),
            now,
            proofs,
            output,
        );
        self.settle_run_draining_queue(
            thread_id,
            run_id,
            step_id,
            &trigger_command_id,
            RunOutcome::Aborted {
                reason: Some(reason),
                side_effect_status,
            },
            None,
            now,
            output,
        );
    }
}
