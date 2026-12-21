//! Shared teardown helpers: cancelling an in-flight run, committing its paired tool results,
//! and recording a terminal `RunOutcome` on a `Thread`.

use super::*;

impl Runtime {
    /// Appends every item of a finished `ToolBatch` as a paired `Tool` message (in strict
    /// assistant call order `0..N`), returning the `EntryId` of the last appended message.
    pub(super) fn commit_tool_batch_to_transcript(
        &mut self,
        ctx: RunStepContext<'_>,
        batch: ToolBatch,
        output: &mut StepOutput,
    ) -> Option<EntryId> {
        let mut last_entry_id = None;
        for item in batch.items {
            let message = item.into_tool_message();
            let entry_id = self.append_entry(
                ctx.thread_id,
                Some(ctx.run_id),
                Some(ctx.step_id),
                TranscriptEntryKind::Message { message },
                ctx.now,
                output,
            );
            if let Some(entry_id) = entry_id {
                last_entry_id = Some(entry_id);
                output.events.push(self.durable_event(
                    ctx.thread_id.clone(),
                    Some(ctx.trigger_cmd.clone()),
                    Some(ctx.run_id),
                    Some(ctx.step_id),
                    ctx.now,
                    RuntimeEventPayload::MessageAppended {
                        entry_id,
                        role: MessageRole::Tool,
                    },
                ));
            }
        }
        last_entry_id
    }

    /// Settles every unfinished item of `batch` with `(code, reason)`, marks cancelled
    /// approvals as such in the issued-operation ledger, and commits the paired tool results.
    /// Returns the operations the caller must cancel and the aggregate side-effect status of
    /// everything that had already completed.
    fn cancel_batch_and_commit(
        &mut self,
        ctx: RunStepContext<'_>,
        mut batch: ToolBatch,
        code: &str,
        reason: &str,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> (Vec<(OperationId, OperationKind)>, SideEffectStatus) {
        let cancel_res = batch.settle_for_cancel(code, reason, proofs);
        for approval_op_id in &cancel_res.cancelled_approval_op_ids {
            if let Some(rec) = self.issued_ops.get_mut(approval_op_id) {
                rec.status = IssuedOpStatus::Cancelled;
            }
        }
        for payload in cancel_res.events {
            output.events.push(self.durable_event(
                ctx.thread_id.clone(),
                Some(ctx.trigger_cmd.clone()),
                Some(ctx.run_id),
                Some(ctx.step_id),
                ctx.now,
                payload,
            ));
        }
        output.call_facts.extend(cancel_res.call_facts);
        let aggregate_side_effect_status = cancel_res.aggregate_side_effect_status;
        self.commit_tool_batch_to_transcript(ctx, batch, output);
        (cancel_res.ops_to_cancel, aggregate_side_effect_status)
    }

    /// Tears down an in-flight `run` that has already been detached from its `Thread`: emits
    /// `Cancel` for its in-flight `RunModel`, settles unfinished tool calls as `(code, reason)`
    /// while preserving completed results, and commits the paired tool results.
    ///
    /// The caller still owns the terminal `RunOutcome` and the thread's resulting status.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cancel_active_run(
        &mut self,
        thread_id: &ThreadId,
        run: ActiveRun,
        code: &str,
        reason: &str,
        target_status: IssuedOpStatus,
        cancel_reason: Option<String>,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> SideEffectStatus {
        let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
        if let Some(op_id) = run.active_model_op_id {
            ops_to_cancel.push((op_id, OperationKind::RunModel));
        }

        let ctx = RunStepContext {
            thread_id,
            run_id: run.run_id,
            step_id: run.step_id,
            trigger_cmd: &run.trigger_command_id,
            now,
        };
        let mut side_effect_status = SideEffectStatus::None;
        if let Some(batch) = run.tool_batch {
            let (batch_ops, batch_status) =
                self.cancel_batch_and_commit(ctx, batch, code, reason, proofs, output);
            ops_to_cancel.extend(batch_ops);
            side_effect_status = batch_status;
        }

        for (op_id, target_kind) in ops_to_cancel {
            self.emit_cancel_operation(
                CancelOpRequest {
                    thread_id,
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    target_operation_id: op_id,
                    target_operation_kind: target_kind,
                    target_status,
                    reason: cancel_reason.clone(),
                },
                output,
            );
        }
        side_effect_status
    }

    /// Detaches and tears down the active run of `thread_id` exactly like
    /// [`Runtime::cancel_active_run`], then emits its `RunSettled { Aborted }` without waking
    /// waiters or settling queued prompts (the closing workflow owns those steps).
    pub(super) fn cancel_and_settle_aborted_run(
        &mut self,
        thread_id: &ThreadId,
        run: ActiveRun,
        reason: Option<String>,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) {
        let (run_id, step_id, trigger_command_id) =
            (run.run_id, run.step_id, run.trigger_command_id.clone());
        let side_effect_status = self.cancel_active_run(
            thread_id,
            run,
            "aborted",
            reason.as_deref().unwrap_or("run aborted"),
            IssuedOpStatus::Cancelled,
            reason.clone(),
            now,
            proofs,
            output,
        );
        self.record_run_outcome(
            thread_id,
            run_id,
            step_id,
            &trigger_command_id,
            RunOutcome::Aborted {
                reason,
                side_effect_status,
            },
            None,
            now,
            output,
        );
    }

    /// Only an actual Run can report why it was aborted. Neither the step mode nor a
    /// reason supplied by a command can establish provenance.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_run_settled(
        &self,
        thread_id: &ThreadId,
        command_id: CommandId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        now: LogicalTime,
        outcome: RunOutcome,
        abort_origin: Option<RunAbortOrigin>,
        output: &mut StepOutput,
    ) {
        let abort_origin = if run_id.is_some() && matches!(outcome, RunOutcome::Aborted { .. }) {
            abort_origin
        } else {
            None
        };
        output.events.push(self.durable_event(
            thread_id.clone(),
            Some(command_id),
            run_id,
            step_id,
            now,
            RuntimeEventPayload::RunSettled {
                outcome,
                run_facts: None,
                abort_origin,
            },
        ));
    }

    /// Records `outcome` as the latest outcome of `run_id` on the thread and emits the
    /// matching `RunSettled` event (correlated with the prompt that started the run).
    #[allow(clippy::too_many_arguments)]
    fn record_run_outcome(
        &mut self,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: &CommandId,
        outcome: RunOutcome,
        abort_origin: Option<RunAbortOrigin>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        if let Some(thread) = self.threads.get_mut(thread_id) {
            thread.last_run_id = Some(run_id);
            thread.last_run_outcome = Some(outcome.clone());
        }
        self.push_run_settled(
            thread_id,
            trigger_command_id.clone(),
            Some(run_id),
            Some(step_id),
            now,
            outcome,
            abort_origin,
            output,
        );
    }

    /// Terminal transition of a run whose `Thread` status the caller has already set and
    /// whose queued prompts the caller still wants to start: records the outcome and wakes any
    /// parent waiting on this thread, leaving `queued_prompts` untouched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn settle_run_keeping_queue(
        &mut self,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: &CommandId,
        outcome: RunOutcome,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.record_run_outcome(
            thread_id,
            run_id,
            step_id,
            trigger_command_id,
            outcome.clone(),
            None,
            now,
            output,
        );
        self.on_thread_became_wakeable(thread_id, Some((run_id, outcome)), now, output);
    }

    /// Terminal transition of a run whose `Thread` status the caller has already set and
    /// whose thread will not continue (aborted, failed, closed): records the outcome, settles
    /// every queued prompt with the same outcome (they were reported `Admitted` when queued,
    /// so they are owed an explicit terminal event), and wakes waiting parents. Queued prompts
    /// never started a Run, so they never carry the Run's abort origin.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn settle_run_draining_queue(
        &mut self,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: &CommandId,
        outcome: RunOutcome,
        abort_origin: Option<RunAbortOrigin>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.record_run_outcome(
            thread_id,
            run_id,
            step_id,
            trigger_command_id,
            outcome.clone(),
            abort_origin,
            now,
            output,
        );
        self.settle_thread_queued_prompts(thread_id, outcome.clone(), now, output);
        self.on_thread_became_wakeable(thread_id, Some((run_id, outcome)), now, output);
    }

    /// Emits `RunSettled { outcome }` for every prompt queued on `thread_id` and drains them.
    pub(super) fn settle_thread_queued_prompts(
        &mut self,
        thread_id: &ThreadId,
        outcome: RunOutcome,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(thread_id) else {
            return;
        };
        for prompt in std::mem::take(&mut thread.queued_prompts) {
            self.settle_unstarted_prompt(
                thread_id,
                prompt.command_id,
                outcome.clone(),
                now,
                output,
            );
        }
    }

    /// Admitted but unstarted Prompts have neither a Run identity nor an abort origin.
    pub(super) fn settle_unstarted_prompt(
        &self,
        thread_id: &ThreadId,
        command_id: CommandId,
        outcome: RunOutcome,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.push_run_settled(
            thread_id, command_id, None, None, now, outcome, None, output,
        );
    }
}
