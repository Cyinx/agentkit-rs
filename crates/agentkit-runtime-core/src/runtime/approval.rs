use super::*;

impl Runtime {
    pub(super) fn handle_resolve_approval(
        &mut self,
        cmd: ResolveApprovalCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let resolution = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return;
            };
            let is_sub = thread.parent_thread_id.is_some();
            let Some(run) = thread.active_run.as_mut() else {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Diagnostic,
                    thread_id: cmd.thread_id,
                    command_id: Some(cmd.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ApprovalResolutionRejected {
                        operation_id: cmd.operation_id,
                        call_id: cmd.call_id,
                        reason: "approval no longer active (run already ended or aborted)"
                            .to_string(),
                    },
                });
                return;
            };
            let run_id = run.run_id;
            let step_id = run.step_id;
            let Some(batch) = run.tool_batch.as_mut() else {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Diagnostic,
                    thread_id: cmd.thread_id,
                    command_id: Some(cmd.command_id),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::ApprovalResolutionRejected {
                        operation_id: cmd.operation_id,
                        call_id: cmd.call_id,
                        reason: "approval no longer active".to_string(),
                    },
                });
                return;
            };

            let res = batch.apply_resolve_approval(cmd.operation_id, cmd.decision, cmd.reason);
            if !res.resolved {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Diagnostic,
                    thread_id: cmd.thread_id,
                    command_id: Some(cmd.command_id),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::ApprovalResolutionRejected {
                        operation_id: cmd.operation_id,
                        call_id: cmd.call_id,
                        reason: "approval already expired or resolved in this step".to_string(),
                    },
                });
                return;
            }

            let wake_for_slot = res.abort_run.is_none()
                && thread.status == ThreadStatus::WaitingApproval
                && batch.has_runnable_work();
            if wake_for_slot {
                thread.status = ThreadStatus::Running;
                run.phase = RunPhase::AwaitingSlot;
                run.holds_slot = false;
            }
            (res, run_id, step_id, wake_for_slot, is_sub)
        };

        let (res, run_id, step_id, wake_for_slot, is_sub) = resolution;
        if let Some(rec) = self.issued_ops.get_mut(&cmd.operation_id) {
            rec.status = IssuedOpStatus::Completed;
        }
        self.append_durable_wal_entry_kinds(
            &cmd.thread_id,
            Some(run_id),
            Some(step_id),
            res.wal_entries,
            now,
        );
        for payload in res.events {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: cmd.thread_id.clone(),
                command_id: Some(cmd.command_id.clone()),
                run_id: Some(run_id),
                step_id: Some(step_id),
                payload,
            });
        }
        if let Some(abort_reason) = res.abort_run {
            self.abort_run_from_approval_policy(
                &cmd.thread_id,
                "approval_denied",
                abort_reason,
                now,
                output,
            );
        } else if wake_for_slot {
            self.enqueue_slot_waiter(cmd.thread_id, is_sub);
        }
    }

    pub(super) fn abort_run_from_approval_policy(
        &mut self,
        thread_id: &ThreadId,
        code: &str,
        reason: String,
        now: LogicalTime,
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
            thread.status = ThreadStatus::Idle;
            run
        };

        let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
        if let Some(op_id) = run.active_model_op_id {
            ops_to_cancel.push((op_id, OperationKind::RunModel));
        }

        let mut side_effect_status = SideEffectStatus::None;
        if let Some(mut batch) = run.tool_batch {
            let cancel_res = batch.settle_for_cancel(code, &reason);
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
                    thread_id: thread_id.clone(),
                    command_id: Some(run.trigger_command_id.clone()),
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    payload,
                });
            }
            ops_to_cancel.extend(cancel_res.ops_to_cancel);
            side_effect_status = cancel_res.aggregate_side_effect_status;
            self.append_durable_wal_entry_kinds(
                thread_id,
                Some(run.run_id),
                Some(run.step_id),
                cancel_res.wal_entries,
                now,
            );
            let _ = self.commit_tool_batch_to_transcript(
                RunStepContext {
                    thread_id,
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
                    thread_id,
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    target_operation_id: op_id,
                    target_operation_kind: target_kind,
                    target_status: IssuedOpStatus::Cancelled,
                    reason: Some(reason.clone()),
                },
                output,
            );
        }

        let outcome = RunOutcome::Aborted {
            reason: Some(reason),
            side_effect_status,
        };
        if let Some(thread) = self.threads.get_mut(thread_id) {
            thread.active_wait = None;
            thread.last_run_id = Some(run.run_id);
            thread.last_run_outcome = Some(outcome.clone());
        }
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: Some(run.trigger_command_id),
            run_id: Some(run.run_id),
            step_id: Some(run.step_id),
            payload: RuntimeEventPayload::RunSettled {
                outcome: outcome.clone(),
            },
        });
        self.settle_thread_queued_prompts(thread_id, outcome.clone(), now, output);
        self.on_thread_became_wakeable(thread_id, Some((run.run_id, outcome)), now, output);
    }
}
