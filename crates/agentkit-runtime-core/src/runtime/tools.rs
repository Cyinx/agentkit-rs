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
            OperationResultPayload::PersistCommitBatch(persist_res) => {
                self.handle_persist_result(
                    result.operation_id,
                    persist_res.checkpoint_id,
                    persist_res.outcome,
                    now,
                    output,
                );
            }
            OperationResultPayload::LoadThread(load_res) => {
                self.handle_load_thread_result(
                    result.thread_id,
                    result.operation_id,
                    load_res,
                    now,
                    output,
                );
            }
            OperationResultPayload::CreateThread(res) => {
                self.handle_create_or_fork_thread_result(
                    result.thread_id,
                    result.operation_id,
                    res.outcome,
                    now,
                    output,
                );
            }
            OperationResultPayload::ForkThread(res) => {
                self.handle_create_or_fork_thread_result(
                    result.thread_id,
                    result.operation_id,
                    res.outcome,
                    now,
                    output,
                );
            }
            OperationResultPayload::DeleteThread(res) => {
                self.handle_delete_thread_result(
                    result.thread_id,
                    result.operation_id,
                    res.outcome,
                    now,
                    output,
                );
            }
        }
    }

    pub(super) fn handle_load_thread_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        load_res: LoadThreadOperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let pending_prompt = {
            let Some(thread) = self.threads.get_mut(&thread_id) else {
                return;
            };
            if thread.status != ThreadStatus::Loading
                || thread.active_load_op_id != Some(operation_id)
            {
                return;
            }
            thread.active_load_op_id = None;
            thread.pending_load_prompt.take()
        };

        let validated_outcome = match load_res.outcome {
            Ok(loaded) => match validate_loaded_thread(
                &loaded.entries,
                loaded.leaf_id,
                loaded.persisted_watermark,
            ) {
                Ok((leaf_id, persisted_watermark)) => {
                    Ok((loaded.entries, leaf_id, persisted_watermark))
                }
                Err(msg) => Err(OperationError::storage(StorageFailureKind::Corrupted, msg)
                    .with_side_effect_status(SideEffectStatus::None)),
            },
            Err(error) => Err(error),
        };

        match validated_outcome {
            Ok((entries, leaf_id, persisted_watermark)) => {
                for entry in &entries {
                    if self.counters.next_entry_id <= entry.entry_id.0 {
                        self.counters.next_entry_id = entry.entry_id.0 + 1;
                    }
                }
                if let Some(leaf) = leaf_id
                    && self.counters.next_entry_id <= leaf.0
                {
                    self.counters.next_entry_id = leaf.0 + 1;
                }
                if let Some(wm) = persisted_watermark
                    && self.counters.next_entry_id <= wm.0
                {
                    self.counters.next_entry_id = wm.0 + 1;
                }

                let hydrated_sp = entries.iter().rev().find_map(|entry| match &entry.kind {
                    TranscriptEntryKind::SystemPrompt { system_prompt } => {
                        Some(system_prompt.clone())
                    }
                    TranscriptEntryKind::Compaction {
                        pinned_system_prompt: Some(system_prompt),
                        ..
                    } => Some(system_prompt.clone()),
                    _ => None,
                });
                let entry_count = entries.len();

                if let Some(thread) = self.threads.get_mut(&thread_id) {
                    thread.transcript = entries;
                    thread.leaf_id = leaf_id;
                    thread.persisted_watermark = persisted_watermark;
                    if let Some(sp) = hydrated_sp {
                        thread.system_prompt = Some(sp);
                    }
                    thread.loaded = true;
                    thread.status = ThreadStatus::Idle;
                }

                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Diagnostic,
                    thread_id: thread_id.clone(),
                    command_id: pending_prompt.as_ref().map(|p| p.command_id.clone()),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadLoaded {
                        entry_count,
                        leaf_id,
                        persisted_watermark,
                    },
                });

                if let Some(prompt_cmd) = pending_prompt
                    && !self.owner_fenced
                {
                    self.start_prompt_run(prompt_cmd, now, output);
                } else {
                    self.on_thread_became_wakeable(&thread_id, None, now, output);
                }
            }
            Err(error) => {
                let outcome = RunOutcome::Failed { error };
                if let Some(thread) = self.threads.get_mut(&thread_id) {
                    thread.loaded = false;
                    thread.status = ThreadStatus::Errored;
                    thread.last_run_outcome = Some(outcome.clone());
                }
                self.mark_thread_snapshot_dirty(&thread_id);
                if let Some(prompt_cmd) = pending_prompt {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: thread_id.clone(),
                        command_id: Some(prompt_cmd.command_id),
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::RunSettled { outcome },
                    });
                }
                self.on_thread_became_wakeable(&thread_id, None, now, output);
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

        let payloads = batch.apply_authorize_result(
            operation_id,
            auth_res,
            now,
            self.config.default_approval_timeout_ms,
        );
        for payload in payloads {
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

        if let Some(payload) = batch.apply_tool_result(operation_id, tool_res) {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id,
                command_id: Some(run.trigger_command_id.clone()),
                run_id: Some(run.run_id),
                step_id: Some(run.step_id),
                payload,
            });
        }
    }

    pub(super) fn append_durable_wal_entry_kinds(
        &mut self,
        thread_id: &ThreadId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        kinds: Vec<TranscriptEntryKind>,
        now: LogicalTime,
    ) {
        if kinds.is_empty() {
            return;
        }
        let Some(thread) = self.threads.get_mut(thread_id) else {
            return;
        };
        if thread.persistence_mode != PersistenceMode::Durable {
            return;
        }
        for kind in kinds {
            let entry_id = self.counters.alloc_entry_id();
            let parent_entry_id = thread.leaf_id;
            thread.transcript.push(TranscriptEntry {
                entry_id,
                parent_entry_id,
                logical_time: now,
                run_id,
                step_id,
                kind,
            });
            thread.leaf_id = Some(entry_id);
        }
    }

    pub(super) fn append_preallocated_wal_entries(
        &mut self,
        thread_id: &ThreadId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        entries: Vec<(EntryId, TranscriptEntryKind)>,
        now: LogicalTime,
    ) {
        if entries.is_empty() {
            return;
        }
        let Some(thread) = self.threads.get_mut(thread_id) else {
            return;
        };
        for (entry_id, kind) in entries {
            let parent_entry_id = thread.leaf_id;
            thread.transcript.push(TranscriptEntry {
                entry_id,
                parent_entry_id,
                logical_time: now,
                run_id,
                step_id,
                kind,
            });
            thread.leaf_id = Some(entry_id);
        }
    }

    pub(super) fn commit_tool_batch_to_transcript(
        &mut self,
        ctx: RunStepContext<'_>,
        batch: ToolBatch,
        output: &mut StepOutput,
    ) -> Option<EntryId> {
        let thread = self.threads.get_mut(ctx.thread_id)?;
        let mut last_entry_id = None;
        for item in batch.items {
            let entry_id = self.counters.alloc_entry_id();
            let parent_entry_id = thread.leaf_id;
            let message = item.into_tool_message();
            thread.transcript.push(TranscriptEntry {
                entry_id,
                parent_entry_id,
                logical_time: ctx.now,
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                kind: TranscriptEntryKind::Message { message },
            });
            thread.leaf_id = Some(entry_id);
            last_entry_id = Some(entry_id);
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: ctx.now,
                durability: DurabilityClass::Durable,
                thread_id: ctx.thread_id.clone(),
                command_id: Some(ctx.trigger_cmd.clone()),
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                payload: RuntimeEventPayload::MessageAppended {
                    entry_id,
                    role: MessageRole::Tool,
                },
            });
        }
        last_entry_id
    }

    pub(super) fn handle_model_result(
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

        run.active_model_op_id = None;
        run.model_deadline = None;

        match model_res.outcome {
            Ok(response) => {
                let run_id = run.run_id;
                let step_id = run.step_id;
                let trigger_cmd = run.trigger_command_id.clone();

                let entry_id = self.counters.alloc_entry_id();
                let parent_entry_id = thread.leaf_id;
                let role = response.message.role;
                thread.transcript.push(TranscriptEntry {
                    entry_id,
                    parent_entry_id,
                    logical_time: now,
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    kind: TranscriptEntryKind::Message {
                        message: response.message,
                    },
                });
                thread.leaf_id = Some(entry_id);

                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: thread_id.clone(),
                    command_id: Some(trigger_cmd.clone()),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::MessageAppended { entry_id, role },
                });

                if response.tool_calls.is_empty() {
                    if !run.pending_steers.is_empty() {
                        run.step_id = self.counters.alloc_step_id();
                        run.attempt = 1;
                        run.phase = RunPhase::AwaitModel;
                        run.needs_model_dispatch = true;
                    } else if let Some(follow_up) = run.pending_follow_ups.pop_front() {
                        let next_step_id = self.counters.alloc_step_id();
                        let fu_entry_id = self.counters.alloc_entry_id();
                        run.step_id = next_step_id;
                        run.attempt = 1;
                        run.phase = RunPhase::AwaitModel;
                        run.needs_model_dispatch = true;

                        let fu_parent_entry_id = thread.leaf_id;
                        let user_message = CanonicalMessage {
                            role: MessageRole::User,
                            content: follow_up.content,
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        };
                        thread.transcript.push(TranscriptEntry {
                            entry_id: fu_entry_id,
                            parent_entry_id: fu_parent_entry_id,
                            logical_time: now,
                            run_id: Some(run_id),
                            step_id: Some(next_step_id),
                            kind: TranscriptEntryKind::Message {
                                message: user_message,
                            },
                        });
                        thread.leaf_id = Some(fu_entry_id);

                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: thread_id.clone(),
                            command_id: Some(follow_up.command_id.clone()),
                            run_id: Some(run_id),
                            step_id: Some(next_step_id),
                            payload: RuntimeEventPayload::MessageAppended {
                                entry_id: fu_entry_id,
                                role: MessageRole::User,
                            },
                        });
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id,
                            command_id: Some(follow_up.command_id),
                            run_id: Some(run_id),
                            step_id: Some(next_step_id),
                            payload: RuntimeEventPayload::FollowUpApplied {
                                entry_id: fu_entry_id,
                            },
                        });
                    } else {
                        let threshold_reached = self
                            .config
                            .compaction_policy
                            .auto_compact_threshold_tokens
                            .is_some_and(|threshold| {
                                response.usage.as_ref().is_some_and(|u| {
                                    u.input_tokens.saturating_add(u.output_tokens) >= threshold
                                })
                            });
                        let outcome = RunOutcome::Settled {
                            final_entry_id: Some(entry_id),
                        };
                        thread.active_run = None;
                        thread.status = ThreadStatus::Idle;
                        thread.last_run_id = Some(run_id);
                        thread.last_run_outcome = Some(outcome.clone());
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: thread_id.clone(),
                            command_id: Some(trigger_cmd),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: RuntimeEventPayload::RunSettled {
                                outcome: outcome.clone(),
                            },
                        });
                        self.on_thread_became_wakeable(
                            &thread_id,
                            Some((run_id, outcome)),
                            now,
                            output,
                        );
                        let started_threshold_compact = if threshold_reached && !self.owner_fenced {
                            self.start_compaction(
                                thread_id.clone(),
                                CompactionReason::Threshold,
                                None,
                                None,
                                now,
                                output,
                            )
                        } else {
                            false
                        };
                        if !started_threshold_compact
                            && !self.owner_fenced
                            && let Some(next_prompt) = self
                                .threads
                                .get_mut(&thread_id)
                                .and_then(|t| t.queued_prompts.pop_front())
                        {
                            self.start_prompt_run(next_prompt, now, output);
                        }
                    }
                } else {
                    let batch = if !run.pending_steers.is_empty() {
                        ToolBatch::new_skipped_by_steer(
                            response.tool_calls,
                            &self.config.tools,
                            Some(entry_id),
                        )
                    } else {
                        ToolBatch::new(
                            response.tool_calls,
                            &self.config.tools,
                            self.config.tool_authorization_mode,
                            self.config.enable_collab_tools,
                            Some(entry_id),
                        )
                    };
                    run.tool_batch = Some(batch);
                    run.phase = RunPhase::AwaitAuthorize;
                    run.needs_model_dispatch = false;
                }
            }
            Err(error) => {
                if error.kind == OperationErrorKind::Cancelled {
                    let run_id = run.run_id;
                    let step_id = run.step_id;
                    let trigger_cmd = run.trigger_command_id.clone();
                    let outcome = RunOutcome::Aborted {
                        reason: Some(error.message),
                        side_effect_status: error.side_effect_status,
                    };
                    thread.active_run = None;
                    thread.status = ThreadStatus::Idle;
                    thread.last_run_id = Some(run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                    self.mark_thread_snapshot_dirty(&thread_id);

                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: thread_id.clone(),
                        command_id: Some(trigger_cmd),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: outcome.clone(),
                        },
                    });
                    self.settle_thread_queued_prompts(&thread_id, outcome.clone(), now, output);
                    self.on_thread_became_wakeable(
                        &thread_id,
                        Some((run_id, outcome)),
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
                    && run.overflow_compactions == 0
                    && !self.owner_fenced;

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
                    if can_plan {
                        if let Some(mut suspended_run) = thread.active_run.take() {
                            suspended_run.holds_slot = false;
                            suspended_run.run_timeout.pause(now);
                            suspended_run.needs_model_dispatch = false;
                            if self.start_compaction(
                                thread_id.clone(),
                                CompactionReason::Overflow,
                                None,
                                Some(suspended_run),
                                now,
                                output,
                            ) {
                                return;
                            }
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

                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Transient,
                        thread_id,
                        command_id: Some(run.trigger_command_id.clone()),
                        run_id: Some(run.run_id),
                        step_id: Some(run.step_id),
                        payload: RuntimeEventPayload::ModelRetryScheduled {
                            failed_operation_id: operation_id,
                            failed_attempt,
                            next_attempt,
                            retry_at,
                            failure_kind,
                        },
                    });
                } else {
                    let run_id = run.run_id;
                    let step_id = run.step_id;
                    let trigger_cmd = run.trigger_command_id.clone();
                    let outcome = RunOutcome::Failed { error };
                    thread.active_run = None;
                    thread.status = ThreadStatus::Errored;
                    thread.last_run_id = Some(run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                    self.mark_thread_snapshot_dirty(&thread_id);

                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: thread_id.clone(),
                        command_id: Some(trigger_cmd),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: outcome.clone(),
                        },
                    });
                    self.settle_thread_queued_prompts(&thread_id, outcome.clone(), now, output);
                    self.on_thread_became_wakeable(
                        &thread_id,
                        Some((run_id, outcome)),
                        now,
                        output,
                    );
                }
            }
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

    pub(super) fn grant_available_slots(&mut self, now: LogicalTime) -> bool {
        let (mut active_main, mut active_sub) = self.active_slot_counts();
        let mut granted_any = false;

        let mut deferred_main = Vec::new();
        while active_main < self.config.max_active_main_runs {
            let Some(tid) = self.main_slot_queue.pop_front() else {
                break;
            };
            if self.is_thread_paused_for_persist(&tid) {
                deferred_main.push(tid);
                continue;
            }
            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.parent_thread_id.is_none()
                && thread.status == ThreadStatus::Running
                && let Some(run) = thread.active_run.as_mut()
                && !run.holds_slot
                && run.phase == RunPhase::AwaitingSlot
            {
                run.holds_slot = true;
                run.run_timeout.resume(now);
                if run.tool_batch.is_none() {
                    run.phase = RunPhase::AwaitModel;
                    run.needs_model_dispatch = true;
                } else {
                    run.phase = RunPhase::AwaitTools;
                }
                active_main += 1;
                granted_any = true;
            }
        }
        for tid in deferred_main.into_iter().rev() {
            self.main_slot_queue.push_front(tid);
        }

        let mut deferred_sub = Vec::new();
        while active_sub < self.config.max_active_sub_runs {
            let Some(tid) = self.sub_slot_queue.pop_front() else {
                break;
            };
            if self.is_thread_paused_for_persist(&tid) {
                deferred_sub.push(tid);
                continue;
            }
            if let Some(thread) = self.threads.get_mut(&tid)
                && thread.parent_thread_id.is_some()
                && thread.status == ThreadStatus::Running
                && let Some(run) = thread.active_run.as_mut()
                && !run.holds_slot
                && run.phase == RunPhase::AwaitingSlot
            {
                run.holds_slot = true;
                run.run_timeout.resume(now);
                if run.tool_batch.is_none() {
                    run.phase = RunPhase::AwaitModel;
                    run.needs_model_dispatch = true;
                } else {
                    run.phase = RunPhase::AwaitTools;
                }
                active_sub += 1;
                granted_any = true;
            }
        }
        for tid in deferred_sub.into_iter().rev() {
            self.sub_slot_queue.push_front(tid);
        }

        granted_any
    }

    pub(super) fn phase_advance_threads(&mut self, now: LogicalTime, output: &mut StepOutput) {
        if self.owner_fenced {
            return;
        }
        let disk_orphan_retries: Vec<(ThreadId, u32)> = self
            .disk_orphan_cleanups
            .iter()
            .filter_map(|(tid, phase)| match phase {
                OrphanCleanupPhase::PendingDeleteDispatch { failed_attempts } => {
                    Some((tid.clone(), *failed_attempts))
                }
                _ => None,
            })
            .collect();
        for (orphan_tid, failed_attempts) in disk_orphan_retries {
            self.emit_disk_orphan_delete_thread(&orphan_tid, failed_attempts, output);
        }
        loop {
            let granted = self.grant_available_slots(now);
            let mut made_progress = false;

            let thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
            for tid in thread_ids {
                // Stage 5.0a: Emit retry Operation::DeleteThread for OrphanCleanupPending threads
                // whose retry backoff has expired (never blocked by persist retry pause).
                let orphan_delete_retry = self.threads.get(&tid).and_then(|t| {
                    if t.status == ThreadStatus::OrphanCleanupPending
                        && let Some(OrphanCleanupPhase::PendingDeleteDispatch { failed_attempts }) =
                            t.orphan_cleanup.as_ref()
                    {
                        Some(*failed_attempts)
                    } else {
                        None
                    }
                });
                if let Some(failed_attempts) = orphan_delete_retry {
                    self.emit_orphan_delete_thread(&tid, failed_attempts, output);
                    continue;
                }

                if self.is_thread_paused_for_persist(&tid) {
                    continue;
                }

                // Stage 5.0: Emit Operation::LoadThread for cold Durable threads in Loading state.
                let load_dispatch = {
                    let Some(thread) = self.threads.get_mut(&tid) else {
                        continue;
                    };
                    if thread.status == ThreadStatus::Loading && thread.active_load_op_id.is_none()
                    {
                        let op_id = self.counters.alloc_operation_id();
                        thread.active_load_op_id = Some(op_id);
                        Some(LoadThreadOperation {
                            runtime_incarnation: self.runtime_incarnation,
                            operation_id: op_id,
                            thread_id: tid.clone(),
                        })
                    } else {
                        None
                    }
                };
                if let Some(load_op) = load_dispatch {
                    self.record_issued_op(
                        load_op.operation_id,
                        IssuedOperationRecord::active(OperationKind::LoadThread, tid.clone()),
                    );
                    output.operations.push(Operation::LoadThread(load_op));
                    continue;
                }

                // Stage 5a: Advance active tool batch (AuthorizeTool / RequestApproval / RunTool /
                // built-in collab tools / commit / WaitingInput / WaitingAgents).
                loop {
                    let batch_outcome = {
                        let Some(thread) = self.threads.get_mut(&tid) else {
                            break;
                        };
                        if thread.status != ThreadStatus::Running {
                            break;
                        }
                        let is_durable = thread.persistence_mode == PersistenceMode::Durable;
                        let persisted_watermark = thread.persisted_watermark;
                        let Some(run) = thread.active_run.as_mut() else {
                            break;
                        };
                        if !run.holds_slot {
                            break;
                        }
                        if let Some(batch) = run.tool_batch.as_mut() {
                            let run_id = run.run_id;
                            let step_id = run.step_id;
                            let trigger_cmd = run.trigger_command_id.clone();
                            let adv = batch.advance(
                                crate::tool_batch::BatchExecContext {
                                    runtime_incarnation: self.runtime_incarnation,
                                    thread_id: &tid,
                                    run_id,
                                    step_id,
                                },
                                now,
                                is_durable,
                                persisted_watermark,
                                &mut self.counters,
                            );
                            if adv.waiting_approval_quiescent {
                                thread.status = ThreadStatus::WaitingApproval;
                                run.holds_slot = false;
                                run.run_timeout.pause(now);
                                made_progress = true;
                            } else if adv.waiting_agents {
                                thread.status = ThreadStatus::WaitingAgents;
                                run.holds_slot = false;
                                made_progress = true;
                            } else if let Some(phase) = adv.next_phase {
                                run.phase = phase;
                            }
                            let taken_batch = if adv.ready_to_commit {
                                run.tool_batch.take()
                            } else {
                                None
                            };
                            Some((adv, run_id, step_id, trigger_cmd, taken_batch))
                        } else {
                            None
                        }
                    };

                    let Some((adv, run_id, step_id, trigger_cmd, taken_batch)) = batch_outcome
                    else {
                        break;
                    };

                    self.append_preallocated_wal_entries(
                        &tid,
                        Some(run_id),
                        Some(step_id),
                        adv.wal_entries,
                        now,
                    );

                    for payload in adv.events {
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

                    for dispatched in adv.dispatches {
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

                    if let Some(abort_reason) = adv.abort_run {
                        self.abort_run_from_approval_policy(
                            &tid,
                            "approval_expired",
                            abort_reason,
                            now,
                            output,
                        );
                        made_progress = true;
                        break;
                    }

                    let step_ctx = RunStepContext {
                        thread_id: &tid,
                        run_id,
                        step_id,
                        trigger_cmd: &trigger_cmd,
                        now,
                    };

                    if let Some(collab_action) = adv.pending_collab_action {
                        let collab_progress =
                            self.execute_collab_action(step_ctx, collab_action, output);
                        match collab_progress {
                            CollabActionProgress::ReAdvance { spawned_run } => {
                                if spawned_run {
                                    made_progress = true;
                                }
                                continue;
                            }
                            CollabActionProgress::Suspended { released_slot } => {
                                if released_slot {
                                    made_progress = true;
                                }
                                break;
                            }
                        }
                    }

                    if let Some(batch) = taken_batch {
                        let last_entry_id =
                            self.commit_tool_batch_to_transcript(step_ctx, batch, output);

                        let has_pending_steers = self
                            .threads
                            .get(&tid)
                            .and_then(|t| t.active_run.as_ref())
                            .is_some_and(|r| !r.pending_steers.is_empty());

                        if adv.interrupted_run && !has_pending_steers {
                            let outcome = RunOutcome::InputRequired {
                                final_entry_id: last_entry_id,
                            };
                            if let Some(thread) = self.threads.get_mut(&tid) {
                                thread.active_run = None;
                                thread.status = ThreadStatus::WaitingInput;
                                thread.last_run_id = Some(run_id);
                                thread.last_run_outcome = Some(outcome.clone());
                                made_progress = true;
                            }
                            output.events.push(RuntimeEvent {
                                runtime_incarnation: self.runtime_incarnation,
                                logical_time: now,
                                durability: DurabilityClass::Durable,
                                thread_id: tid.clone(),
                                command_id: Some(trigger_cmd),
                                run_id: Some(run_id),
                                step_id: Some(step_id),
                                payload: RuntimeEventPayload::RunSettled {
                                    outcome: outcome.clone(),
                                },
                            });
                            self.on_thread_became_wakeable(
                                &tid,
                                Some((run_id, outcome)),
                                now,
                                output,
                            );
                            if !self.owner_fenced
                                && let Some(next_prompt) = self
                                    .threads
                                    .get_mut(&tid)
                                    .and_then(|t| t.queued_prompts.pop_front())
                            {
                                self.start_prompt_run(next_prompt, now, output);
                                made_progress = true;
                            }
                        } else if let Some(thread) = self.threads.get_mut(&tid)
                            && let Some(run) = thread.active_run.as_mut()
                        {
                            run.step_id = self.counters.alloc_step_id();
                            run.attempt = 1;
                            run.phase = RunPhase::AwaitModel;
                            run.needs_model_dispatch = true;
                        }
                    }

                    break;
                }

                // Stage 5b: Drain any queued ChildNotices & Steers right before dispatching the next RunModel.
                let dispatch = {
                    let Some(thread) = self.threads.get_mut(&tid) else {
                        continue;
                    };
                    if thread.status != ThreadStatus::Running {
                        continue;
                    }
                    let Some(run) = thread.active_run.as_mut() else {
                        continue;
                    };
                    if !run.holds_slot
                        || run.phase != RunPhase::AwaitModel
                        || !run.needs_model_dispatch
                    {
                        continue;
                    }

                    let run_id = run.run_id;
                    let step_id = run.step_id;

                    let drained_notices: Vec<ChildNotice> =
                        thread.pending_child_notices.drain(..).collect();
                    let mut notice_entry_ids = Vec::new();
                    for notice in drained_notices {
                        let entry_id = self.counters.alloc_entry_id();
                        let parent_entry_id = thread.leaf_id;
                        thread.transcript.push(TranscriptEntry {
                            entry_id,
                            parent_entry_id,
                            logical_time: now,
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            kind: TranscriptEntryKind::Message {
                                message: notice.to_canonical_message(),
                            },
                        });
                        thread.leaf_id = Some(entry_id);
                        notice_entry_ids.push(entry_id);
                    }

                    let Some(run) = thread.active_run.as_mut() else {
                        continue;
                    };
                    let drained_steers: Vec<QueuedUserInput> =
                        run.pending_steers.drain(..).collect();
                    let mut steer_events = Vec::new();
                    for steer in drained_steers {
                        let entry_id = self.counters.alloc_entry_id();
                        let parent_entry_id = thread.leaf_id;
                        let user_message = CanonicalMessage {
                            role: MessageRole::User,
                            content: steer.content,
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        };
                        thread.transcript.push(TranscriptEntry {
                            entry_id,
                            parent_entry_id,
                            logical_time: now,
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            kind: TranscriptEntryKind::Message {
                                message: user_message,
                            },
                        });
                        thread.leaf_id = Some(entry_id);
                        steer_events.push((steer.command_id, entry_id));
                    }

                    let Some(run) = thread.active_run.as_mut() else {
                        continue;
                    };
                    let op_id = self.counters.alloc_operation_id();
                    let model_deadline = self
                        .config
                        .model_timeout_ms
                        .map(|ms| now.saturating_add_millis(ms));
                    run.active_model_op_id = Some(op_id);
                    run.model_deadline = model_deadline;
                    run.needs_model_dispatch = false;
                    let attempt = run.attempt;
                    let trigger_cmd_id = run.trigger_command_id.clone();

                    let op = RunModelOperation {
                        runtime_incarnation: self.runtime_incarnation,
                        operation_id: op_id,
                        thread_id: tid.clone(),
                        run_id,
                        step_id,
                        attempt,
                        system_prompt: thread.system_prompt.clone(),
                        messages: thread.project_model_messages(),
                        tools: effective_model_tools(
                            &self.config.tools,
                            self.config.enable_collab_tools,
                        ),
                        deadline: model_deadline,
                    };
                    Some((
                        op,
                        trigger_cmd_id,
                        run_id,
                        step_id,
                        attempt,
                        notice_entry_ids,
                        steer_events,
                    ))
                };

                if let Some((
                    op,
                    cmd_id,
                    run_id,
                    step_id,
                    attempt,
                    notice_entry_ids,
                    steer_events,
                )) = dispatch
                {
                    for entry_id in notice_entry_ids {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: None,
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: RuntimeEventPayload::MessageAppended {
                                entry_id,
                                role: MessageRole::User,
                            },
                        });
                    }
                    for (steer_cmd_id, entry_id) in steer_events {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(steer_cmd_id.clone()),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: RuntimeEventPayload::MessageAppended {
                                entry_id,
                                role: MessageRole::User,
                            },
                        });
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(steer_cmd_id),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: RuntimeEventPayload::SteerApplied { entry_id },
                        });
                    }
                    self.record_issued_op(
                        op.operation_id,
                        IssuedOperationRecord::active(OperationKind::RunModel, tid.clone())
                            .with_run_step(Some(run_id), Some(step_id))
                            .with_attempt(Some(attempt)),
                    );
                    if attempt == 1 {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Transient,
                            thread_id: tid,
                            command_id: Some(cmd_id),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: RuntimeEventPayload::StepStarted,
                        });
                    }
                    output.operations.push(Operation::RunModel(op));
                }
            }

            if !granted && !made_progress {
                break;
            }
        }
    }
}

fn validate_loaded_thread(
    entries: &[TranscriptEntry],
    leaf_id: Option<EntryId>,
    persisted_watermark: Option<EntryId>,
) -> Result<(Option<EntryId>, Option<EntryId>), String> {
    let mut expected_parent: Option<EntryId> = None;
    let mut last_id: Option<EntryId> = None;
    for entry in entries {
        if let Some(prev) = last_id
            && entry.entry_id <= prev
        {
            return Err(format!(
                "loaded transcript has non-increasing entry_id {} after {prev}",
                entry.entry_id
            ));
        }
        if entry.parent_entry_id != expected_parent {
            return Err(format!(
                "loaded transcript entry {} has parent {:?}, expected {:?}",
                entry.entry_id, entry.parent_entry_id, expected_parent
            ));
        }
        expected_parent = Some(entry.entry_id);
        last_id = Some(entry.entry_id);
    }

    let resolved_leaf = leaf_id.or(last_id);
    if entries.is_empty() {
        if let (Some(wm), Some(leaf)) = (persisted_watermark, resolved_leaf)
            && wm > leaf
        {
            return Err(format!(
                "loaded thread persisted_watermark ({wm}) exceeds leaf_id ({leaf})"
            ));
        }
    } else if resolved_leaf != last_id {
        return Err(format!(
            "loaded thread leaf_id ({resolved_leaf:?}) does not match last entry ({last_id:?})"
        ));
    }

    let resolved_wm = persisted_watermark.or(resolved_leaf);
    if let (Some(wm), Some(leaf)) = (resolved_wm, resolved_leaf)
        && wm > leaf
    {
        return Err(format!(
            "loaded thread persisted_watermark ({wm}) exceeds leaf_id ({leaf})"
        ));
    }
    if resolved_wm.is_some() && resolved_leaf.is_none() {
        return Err("loaded thread has persisted_watermark without leaf_id".to_string());
    }

    Ok((resolved_leaf, resolved_wm))
}
