//! Applying authoritative `OperationResult` receipts: tool results, authorization decisions,
//! model responses (settle / steer / follow-up / retry / overflow compaction), plus the
//! main/sub concurrency-slot bookkeeping.

use super::*;

impl Runtime {
    pub(super) fn apply_operation_result(
        &mut self,
        result: OperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        // Stale incarnation: idempotently ignore + emit diagnostic event.
        if result.runtime_incarnation < self.runtime_incarnation {
            self.emit_ignored_result(&result, IgnoredResultReason::StaleIncarnation, now, output);
            return;
        }

        let Some(record) = self.issued_ops.get_mut(&result.operation_id) else {
            return;
        };

        match record.status {
            IssuedOpStatus::Completed => {
                self.emit_ignored_result(&result, IgnoredResultReason::Duplicate, now, output);
                return;
            }
            IssuedOpStatus::Cancelled | IssuedOpStatus::TimedOut => {
                self.emit_ignored_result(&result, IgnoredResultReason::Late, now, output);
                return;
            }
            IssuedOpStatus::Active => {
                record.status = IssuedOpStatus::Completed;
            }
        }

        match result.payload {
            OperationResultPayload::RunModel(model_res) => {
                self.handle_model_result(
                    result.thread_id,
                    result.operation_id,
                    model_res,
                    now,
                    output,
                );
            }
            OperationResultPayload::AuthorizeTool(auth_res) => {
                self.handle_authorize_tool_result(
                    result.thread_id,
                    result.operation_id,
                    auth_res,
                    now,
                    output,
                );
            }
            OperationResultPayload::RunTool(tool_res) => {
                self.handle_tool_result(
                    result.thread_id,
                    result.operation_id,
                    tool_res,
                    now,
                    output,
                );
            }
            OperationResultPayload::Compaction(comp_res) => {
                self.handle_compaction_result(
                    result.thread_id,
                    result.operation_id,
                    comp_res,
                    now,
                    output,
                );
            }
        }
    }

    pub(super) fn handle_authorize_tool_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        auth_res: AuthorizeToolOperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(&thread_id) else {
            return;
        };
        let Some(run) = thread.active_run.as_mut() else {
            return;
        };
        let Some(batch) = run.tool_batch.as_mut() else {
            return;
        };
        let run_id = run.run_id;
        let step_id = run.step_id;
        let trigger_command_id = run.trigger_command_id.clone();

        let payloads = batch.apply_authorize_result(
            operation_id,
            auth_res,
            now,
            self.config.default_approval_timeout_ms,
        );
        for payload in payloads {
            output.events.push(self.durable_event(
                thread_id.clone(),
                Some(trigger_command_id.clone()),
                Some(run_id),
                Some(step_id),
                now,
                payload,
            ));
        }
    }

    pub(super) fn handle_tool_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        tool_res: ToolOperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(&thread_id) else {
            return;
        };
        let Some(run) = thread.active_run.as_mut() else {
            return;
        };
        let Some(batch) = run.tool_batch.as_mut() else {
            return;
        };
        let run_id = run.run_id;
        let step_id = run.step_id;
        let trigger_command_id = run.trigger_command_id.clone();

        if let Some(payload) = batch.apply_tool_result(operation_id, tool_res) {
            output.events.push(self.durable_event(
                thread_id,
                Some(trigger_command_id),
                Some(run_id),
                Some(step_id),
                now,
                payload,
            ));
        }
    }

    fn handle_model_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        model_res: ModelOperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(&thread_id) else {
            return;
        };
        let Some(run) = thread.active_run.as_mut() else {
            return;
        };
        if run.active_model_op_id != Some(operation_id) {
            return;
        }

        let run_id = run.run_id;
        let step_id = run.step_id;
        let trigger_command_id = run.trigger_command_id.clone();
        run.active_model_op_id = None;
        run.model_deadline = None;

        match model_res.outcome {
            Ok(mut response) => {
                let role = response.message.role;
                let assistant_entry_id = self.append_entry(
                    &thread_id,
                    Some(run_id),
                    Some(step_id),
                    TranscriptEntryKind::Message {
                        message: response.message,
                    },
                    now,
                    output,
                );
                if let Some(entry_id) = assistant_entry_id {
                    output.events.push(self.durable_event(
                        thread_id.clone(),
                        Some(trigger_command_id.clone()),
                        Some(run_id),
                        Some(step_id),
                        now,
                        RuntimeEventPayload::MessageAppended { entry_id, role },
                    ));
                }

                if response.tool_calls.is_empty() {
                    if let Some(entry_id) = assistant_entry_id {
                        self.settle_model_run(
                            thread_id.clone(),
                            run_id,
                            step_id,
                            trigger_command_id,
                            entry_id,
                            response.usage,
                            now,
                            output,
                        );
                    }
                } else {
                    let Some(thread) = self.threads.get_mut(&thread_id) else {
                        return;
                    };
                    let Some(run) = thread.active_run.as_mut() else {
                        return;
                    };
                    let batch = if !run.pending_steers.is_empty() {
                        ToolBatch::new_skipped_by_steer(
                            std::mem::take(&mut response.tool_calls),
                            &self.config.tools,
                            assistant_entry_id,
                        )
                    } else {
                        ToolBatch::new(
                            std::mem::take(&mut response.tool_calls),
                            &self.config.tools,
                            self.config.tool_authorization_mode,
                            self.config.enable_collab_tools,
                            assistant_entry_id,
                        )
                    };
                    run.tool_batch = Some(batch);
                    run.phase = RunPhase::AwaitAuthorize;
                    run.needs_model_dispatch = false;
                }
            }
            Err(error) => {
                if error.kind == OperationErrorKind::Cancelled {
                    // A cancelled RunModel receipt (host worker ack) after an Abort/close.
                    thread.active_run = None;
                    thread.status = ThreadStatus::Idle;
                    self.settle_run(
                        &thread_id,
                        run_id,
                        step_id,
                        &trigger_command_id,
                        RunOutcome::Aborted {
                            reason: Some(error.message),
                            side_effect_status: error.side_effect_status,
                        },
                        now,
                        output,
                    );
                    return;
                }

                let failure_kind = match error.kind {
                    OperationErrorKind::Model { failure_kind } => failure_kind,
                    OperationErrorKind::Timeout => ModelFailureKind::Timeout,
                    OperationErrorKind::WorkerPanic => ModelFailureKind::WorkerPanic,
                    _ => ModelFailureKind::Fatal,
                };

                // Automatic overflow compaction: ONLY when auto_compact_on_overflow == true,
                // zero partial output was emitted downstream, and this run has not already
                // attempted overflow compaction (prevents ContextOverflow infinite loops).
                let can_overflow_compact = failure_kind == ModelFailureKind::ContextOverflow
                    && !model_res.emitted_partial_output
                    && self.config.compaction_policy.auto_compact_on_overflow
                    && run.overflow_compactions == 0;

                if can_overflow_compact {
                    let can_plan = plan_compaction(
                        &thread.transcript,
                        thread.leaf_id,
                        thread.system_prompt.as_ref(),
                        self.config.compaction_policy.keep_recent_messages,
                    )
                    .ok()
                    .flatten()
                    .is_some();
                    if can_plan && let Some(mut suspended_run) = thread.active_run.take() {
                        suspended_run.holds_slot = false;
                        suspended_run.run_timeout.pause(now);
                        suspended_run.needs_model_dispatch = false;
                        let mut suspended = Some(suspended_run);
                        if self.start_compaction(
                            thread_id.clone(),
                            CompactionReason::Overflow,
                            None,
                            &mut suspended,
                            now,
                            output,
                        ) {
                            return;
                        }
                        // Nothing was emitted; put the run back and fall through to the
                        // normal failure handling below.
                        if let Some(thread) = self.threads.get_mut(&thread_id) {
                            thread.active_run = suspended;
                        }
                    }
                }

                let Some(thread) = self.threads.get_mut(&thread_id) else {
                    return;
                };
                let Some(run) = thread.active_run.as_mut() else {
                    return;
                };

                let retries_remaining =
                    run.attempt.saturating_sub(1) < self.config.model_retry_policy.max_retries;
                let can_retry = !model_res.emitted_partial_output
                    && failure_kind.is_retryable()
                    && retries_remaining;

                if can_retry {
                    let failed_attempt = run.attempt;
                    let next_attempt = failed_attempt + 1;
                    let delay_ms = self
                        .config
                        .model_retry_policy
                        .compute_backoff_ms(failed_attempt, error.retry_after_ms);
                    let retry_at = now.saturating_add_millis(delay_ms);

                    run.attempt = next_attempt;
                    run.phase = RunPhase::RetryWait;
                    run.retry_at = Some(retry_at);
                    run.needs_model_dispatch = false;
                    // Phase, attempt and deadline moved without any durable event or entry.
                    self.unobserved_mutation = true;

                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Transient,
                        thread_id,
                        command_id: Some(trigger_command_id),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload: RuntimeEventPayload::ModelRetryScheduled {
                            failed_operation_id: operation_id,
                            failed_attempt,
                            next_attempt,
                            retry_at,
                            failure_kind,
                        },
                    });
                } else {
                    thread.active_run = None;
                    thread.status = ThreadStatus::Errored;
                    self.settle_run(
                        &thread_id,
                        run_id,
                        step_id,
                        &trigger_command_id,
                        RunOutcome::Failed { error },
                        now,
                        output,
                    );
                }
            }
        }
    }

    /// A model response without tool calls ends the current step: pending `Steer`s or the next
    /// `FollowUp` continue the same run with a fresh step, otherwise the run settles.
    #[allow(clippy::too_many_arguments)]
    fn settle_model_run(
        &mut self,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        trigger_command_id: CommandId,
        assistant_entry_id: EntryId,
        response_usage: Option<TokenUsage>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        if let Some(run) = self
            .threads
            .get_mut(&thread_id)
            .and_then(|t| t.active_run.as_mut())
        {
            if !run.pending_steers.is_empty() {
                run.step_id = self.counters.alloc_step_id();
                run.attempt = 1;
                run.phase = RunPhase::AwaitModel;
                run.needs_model_dispatch = true;
                return;
            }
            if let Some(follow_up) = run.pending_follow_ups.pop_front() {
                let next_step_id = self.counters.alloc_step_id();
                let follow_up_command_id = follow_up.command_id;
                run.step_id = next_step_id;
                run.attempt = 1;
                run.phase = RunPhase::AwaitModel;
                run.needs_model_dispatch = true;

                let user_message = CanonicalMessage {
                    role: MessageRole::User,
                    content: follow_up.content,
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                };
                if let Some(fu_entry_id) = self.append_entry(
                    &thread_id,
                    Some(run_id),
                    Some(next_step_id),
                    TranscriptEntryKind::Message {
                        message: user_message,
                    },
                    now,
                    output,
                ) {
                    output.events.push(self.durable_event(
                        thread_id.clone(),
                        Some(follow_up_command_id.clone()),
                        Some(run_id),
                        Some(next_step_id),
                        now,
                        RuntimeEventPayload::MessageAppended {
                            entry_id: fu_entry_id,
                            role: MessageRole::User,
                        },
                    ));
                    output.events.push(self.durable_event(
                        thread_id,
                        Some(follow_up_command_id),
                        Some(run_id),
                        Some(next_step_id),
                        now,
                        RuntimeEventPayload::FollowUpApplied {
                            entry_id: fu_entry_id,
                        },
                    ));
                }
                return;
            }
        }

        let threshold_reached = self
            .config
            .compaction_policy
            .auto_compact_threshold_tokens
            .is_some_and(|threshold| {
                response_usage
                    .as_ref()
                    .is_some_and(|u| u.input_tokens.saturating_add(u.output_tokens) >= threshold)
            });
        let outcome = RunOutcome::Settled {
            final_entry_id: Some(assistant_entry_id),
        };
        if let Some(thread) = self.threads.get_mut(&thread_id) {
            thread.active_run = None;
            thread.status = ThreadStatus::Idle;
        }
        self.finish_run(
            &thread_id,
            run_id,
            step_id,
            &trigger_command_id,
            outcome,
            now,
            output,
        );

        let started_threshold_compact = threshold_reached
            && self.start_compaction(
                thread_id.clone(),
                CompactionReason::Threshold,
                None,
                &mut None,
                now,
                output,
            );

        if !started_threshold_compact
            && let Some(next_prompt) = self
                .threads
                .get_mut(&thread_id)
                .and_then(|t| t.queued_prompts.pop_front())
        {
            self.start_or_settle_prompt(next_prompt, now, output);
        }
    }

    pub(super) fn enqueue_slot_waiter(&mut self, thread_id: ThreadId, is_sub: bool) {
        let queue = if is_sub {
            &mut self.sub_slot_queue
        } else {
            &mut self.main_slot_queue
        };
        if !queue.iter().any(|existing| existing == &thread_id) {
            queue.push_back(thread_id);
        }
    }

    pub(super) fn remove_slot_waiter(&mut self, thread_id: &ThreadId) {
        self.main_slot_queue.retain(|id| id != thread_id);
        self.sub_slot_queue.retain(|id| id != thread_id);
    }

    pub(super) fn active_slot_counts(&self) -> (usize, usize) {
        let mut active_main = 0usize;
        let mut active_sub = 0usize;
        for thread in self.threads.values() {
            if thread.status == ThreadStatus::Running
                && thread.active_run.as_ref().is_some_and(|r| r.holds_slot)
            {
                if thread.parent_thread_id.is_none() {
                    active_main += 1;
                } else {
                    active_sub += 1;
                }
            }
        }
        (active_main, active_sub)
    }

    /// Grants free concurrency slots to FIFO waiters. Returns `true` when at least one slot
    /// was granted (which moves phase, slot ownership, and the run-timeout deadline without
    /// emitting anything by itself).
    pub(super) fn grant_available_slots(&mut self, now: LogicalTime) -> bool {
        let (mut active_main, mut active_sub) = self.active_slot_counts();
        let mut granted_any = false;
        let mut popped_any = false;

        while active_main < self.config.max_active_main_runs {
            let Some(tid) = self.main_slot_queue.pop_front() else {
                break;
            };
            popped_any = true;
            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.parent_thread_id.is_none()
                && thread.status == ThreadStatus::Running
                && let Some(run) = thread.active_run.as_mut()
                && !run.holds_slot
                && run.phase == RunPhase::AwaitingSlot
            {
                grant_slot(run, now);
                active_main += 1;
                granted_any = true;
            }
        }

        while active_sub < self.config.max_active_sub_runs {
            let Some(tid) = self.sub_slot_queue.pop_front() else {
                break;
            };
            popped_any = true;
            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.parent_thread_id.is_some()
                && thread.status == ThreadStatus::Running
                && let Some(run) = thread.active_run.as_mut()
                && !run.holds_slot
                && run.phase == RunPhase::AwaitingSlot
            {
                grant_slot(run, now);
                active_sub += 1;
                granted_any = true;
            }
        }

        if popped_any || granted_any {
            self.unobserved_mutation = true;
        }
        granted_any
    }
}

fn grant_slot(run: &mut ActiveRun, now: LogicalTime) {
    run.holds_slot = true;
    run.run_timeout.resume(now);
    if run.tool_batch.is_none() {
        run.phase = RunPhase::AwaitModel;
        run.needs_model_dispatch = true;
    } else {
        run.phase = RunPhase::AwaitTools;
    }
}
