use super::*;

impl Runtime {
    pub(super) fn handle_compact(
        &mut self,
        cmd: CompactCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let can_start = self.threads.get(&cmd.thread_id).is_some_and(|t| {
            matches!(
                t.status,
                ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
            )
        });
        if !can_start {
            let status = self
                .threads
                .get(&cmd.thread_id)
                .map_or(ThreadStatus::Closed, |t| t.status);
            return Err(CoreError::ThreadBusy {
                thread_id: cmd.thread_id,
                status,
            });
        }
        // Admission already proved a plan exists, so this cannot fail; a vanished thread is
        // the only way here and is reported as not found.
        if !self.start_compaction(
            cmd.thread_id.clone(),
            CompactionReason::Manual,
            Some(cmd.command_id),
            &mut None,
            now,
            output,
        ) {
            return Err(CoreError::ThreadNotFound {
                thread_id: cmd.thread_id,
            });
        }
        Ok(())
    }

    pub(super) fn start_compaction(
        &mut self,
        thread_id: ThreadId,
        reason: CompactionReason,
        trigger_command_id: Option<CommandId>,
        suspended_run: &mut Option<ActiveRun>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> bool {
        let plan_and_return = {
            let Some(thread) = self.threads.get(&thread_id) else {
                return false;
            };
            let Ok(Some(plan)) = plan_compaction(
                &thread.transcript,
                thread.leaf_id,
                thread.system_prompt.as_ref(),
                self.config.compaction_policy.keep_recent_messages,
            ) else {
                return false;
            };
            let return_status_on_idle = match thread.status {
                ThreadStatus::WaitingInput => ThreadStatus::WaitingInput,
                _ => ThreadStatus::Idle,
            };
            (plan, return_status_on_idle)
        };

        let (plan, return_status_on_idle) = plan_and_return;
        let operation_id = self.counters.alloc_operation_id();
        let deadline = self
            .config
            .compaction_policy
            .compaction_timeout_ms
            .map(|ms| now.saturating_add_millis(ms));

        self.record_issued_compaction_op(
            operation_id,
            thread_id.clone(),
            plan.source_leaf_id,
            plan.context_hash.clone(),
        );

        let Some(thread) = self.threads.get_mut(&thread_id) else {
            return false;
        };
        let queued_prompts = std::mem::take(&mut thread.queued_prompts);
        thread.status = ThreadStatus::Compacting;
        thread.active_compaction = Some(ActiveCompaction {
            operation_id,
            source_leaf_id: plan.source_leaf_id,
            context_hash: plan.context_hash.clone(),
            reason,
            first_kept_entry_id: plan.first_kept_entry_id,
            pinned_system_prompt: plan.pinned_system_prompt.clone(),
            trigger_command_id: trigger_command_id.clone(),
            deadline,
            // Take ownership of the suspended run only once the compaction really starts, so
            // the caller can put it back when this returns `false`.
            suspended_run: suspended_run.take(),
            queued_prompts,
            return_status_on_idle,
        });

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Transient,
            thread_id: thread_id.clone(),
            command_id: trigger_command_id,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionStarted {
                operation_id,
                source_leaf_id: plan.source_leaf_id,
                context_hash: plan.context_hash.clone(),
                reason,
                deadline,
            },
        });

        output
            .operations
            .push(Operation::CompactContext(CompactContextOperation {
                runtime_incarnation: self.runtime_incarnation,
                operation_id,
                thread_id,
                source_leaf_id: plan.source_leaf_id,
                context_hash: plan.context_hash,
                reason,
                system_prompt: plan.pinned_system_prompt,
                messages: plan.messages,
                first_kept_entry_id: plan.first_kept_entry_id,
                deadline,
            }));

        true
    }

    pub(super) fn handle_compaction_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        comp_res: CompactionOperationResult,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(comp) = self.threads.get_mut(&thread_id).and_then(|t| {
            if t.status == ThreadStatus::Compacting
                && t.active_compaction
                    .as_ref()
                    .is_some_and(|c| c.operation_id == operation_id)
            {
                t.active_compaction.take()
            } else {
                None
            }
        }) else {
            return;
        };

        let summary = match comp_res.outcome {
            Ok(s) => s,
            Err(error) => {
                let wrapped = OperationError::compaction_failed(format!(
                    "compaction failed ({}): {}",
                    error.code, error.message
                ));
                self.fail_active_compaction(&thread_id, comp, wrapped, now, output);
                return;
            }
        };

        // Defense-in-depth live branch staleness check: refuse to pollute the branch if
        // `source_leaf_id` or RFC 8785 JCS `context_hash` drifted while CompactContext was in flight.
        let drift_error = {
            let Some(thread) = self.threads.get(&thread_id) else {
                return;
            };
            if comp_res.source_leaf_id != comp.source_leaf_id
                || thread.leaf_id != Some(comp.source_leaf_id)
            {
                Some(format!(
                    "stale compaction summary: expected leaf {}, branch is at {:?}",
                    comp.source_leaf_id, thread.leaf_id
                ))
            } else if comp_res.context_hash != comp.context_hash {
                Some(format!(
                    "stale compaction summary: context_hash mismatch (expected {}, got {})",
                    comp.context_hash, comp_res.context_hash
                ))
            } else {
                let live_hash_matches = plan_compaction(
                    &thread.transcript,
                    thread.leaf_id,
                    thread.system_prompt.as_ref(),
                    self.config.compaction_policy.keep_recent_messages,
                )
                .ok()
                .flatten()
                .is_some_and(|live| live.context_hash == comp.context_hash);
                if !live_hash_matches {
                    Some(
                        "stale compaction summary: live branch context_hash drifted during compaction"
                            .to_string(),
                    )
                } else if summary.summary_messages.is_empty() {
                    Some(
                        "compaction summary must contain at least one canonical message"
                            .to_string(),
                    )
                } else {
                    None
                }
            }
        };

        if let Some(msg) = drift_error {
            self.fail_active_compaction(
                &thread_id,
                comp,
                OperationError::compaction_failed(msg),
                now,
                output,
            );
            return;
        }

        let mut metadata = summary.extra;
        if !summary.provider_metadata.is_empty()
            && let Ok(val) = serde_json::to_value(&summary.provider_metadata)
        {
            metadata.insert("provider_metadata".to_string(), val);
        }
        if let Some(usage) = summary.usage
            && let Ok(val) = serde_json::to_value(usage)
        {
            metadata.insert("usage".to_string(), val);
        }

        let pinned_system_prompt = self
            .threads
            .get(&thread_id)
            .and_then(|t| t.system_prompt.clone())
            .or_else(|| comp.pinned_system_prompt.clone());
        let Some(barrier_entry_id) = self.append_entry(
            &thread_id,
            None,
            None,
            TranscriptEntryKind::Compaction {
                source_leaf_id: comp.source_leaf_id,
                context_hash: comp.context_hash.clone(),
                reason: comp.reason,
                pinned_system_prompt,
                summary_messages: summary.summary_messages,
                first_kept_entry_id: comp.first_kept_entry_id,
                metadata,
            },
            now,
            output,
        ) else {
            return;
        };
        let is_sub =
            self.trim_superseded_entries(&thread_id, comp.first_kept_entry_id, barrier_entry_id);

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: comp.trigger_command_id,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionCompleted {
                operation_id: comp.operation_id,
                barrier_entry_id,
                source_leaf_id: comp.source_leaf_id,
                context_hash: comp.context_hash,
                reason: comp.reason,
                first_kept_entry_id: comp.first_kept_entry_id,
            },
        });

        let mut queued_prompts = comp.queued_prompts;
        if let Some(mut suspended_run) = comp.suspended_run {
            let next_step_id = self.counters.alloc_step_id();
            suspended_run.overflow_compactions =
                suspended_run.overflow_compactions.saturating_add(1);
            suspended_run.step_id = next_step_id;
            suspended_run.attempt = 1;
            suspended_run.phase = RunPhase::AwaitingSlot;
            suspended_run.holds_slot = false;
            suspended_run.needs_model_dispatch = true;
            suspended_run.active_model_op_id = None;
            suspended_run.model_deadline = None;
            suspended_run.retry_at = None;

            if let Some(thread) = self.threads.get_mut(&thread_id) {
                thread.status = ThreadStatus::Running;
                thread.active_run = Some(suspended_run);
                thread.queued_prompts.extend(queued_prompts);
            }
            self.enqueue_slot_waiter(thread_id, is_sub);
        } else if let Some(first_prompt) = queued_prompts.pop_front() {
            if let Some(thread) = self.threads.get_mut(&thread_id) {
                thread.status = ThreadStatus::Idle;
                thread.queued_prompts.extend(queued_prompts);
            }
            self.start_or_settle_prompt(first_prompt, now, output);
        } else {
            if let Some(thread) = self.threads.get_mut(&thread_id) {
                thread.status = comp.return_status_on_idle;
            }
            self.on_thread_became_wakeable(&thread_id, None, now, output);
        }
    }

    pub(super) fn fail_active_compaction(
        &mut self,
        thread_id: &ThreadId,
        comp: ActiveCompaction,
        error: OperationError,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let outcome = RunOutcome::Failed {
            error: error.clone(),
        };
        self.compaction_terminal_this_tick
            .insert(thread_id.clone(), outcome.clone());

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: comp.trigger_command_id,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionFailed {
                operation_id: comp.operation_id,
                source_leaf_id: comp.source_leaf_id,
                context_hash: comp.context_hash,
                reason: comp.reason,
                error,
            },
        });

        let completed_run = if let Some(run) = comp.suspended_run {
            if let Some(thread) = self.threads.get_mut(thread_id) {
                thread.status = ThreadStatus::Errored;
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
            Some((run.run_id, outcome.clone()))
        } else {
            if let Some(thread) = self.threads.get_mut(thread_id) {
                thread.status = ThreadStatus::Errored;
                thread.last_run_outcome = Some(outcome.clone());
            }
            None
        };

        // CRITICAL: Never drop pending_child_notices, and NEVER blindly start queued Prompts!
        // Settle every queued Prompt immediately with explicit Failed(CompactionFailed) terminal outcome.
        for prompt in comp.queued_prompts {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: thread_id.clone(),
                command_id: Some(prompt.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::RunSettled {
                    outcome: outcome.clone(),
                },
            });
        }
        self.settle_thread_queued_prompts(thread_id, outcome, now, output);
        self.on_thread_became_wakeable(thread_id, completed_run, now, output);
    }

    pub(super) fn abort_active_compaction(
        &mut self,
        thread_id: &ThreadId,
        comp: ActiveCompaction,
        abort_reason: Option<String>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.emit_cancel_operation(
            CancelOpRequest {
                thread_id,
                run_id: None,
                step_id: None,
                target_operation_id: comp.operation_id,
                target_operation_kind: OperationKind::CompactContext,
                target_status: IssuedOpStatus::Cancelled,
                reason: abort_reason.clone(),
            },
            output,
        );

        let outcome = RunOutcome::Aborted {
            reason: abort_reason.clone(),
            side_effect_status: SideEffectStatus::None,
        };
        self.compaction_terminal_this_tick
            .insert(thread_id.clone(), outcome.clone());

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: comp.trigger_command_id,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionAborted {
                operation_id: comp.operation_id,
                source_leaf_id: comp.source_leaf_id,
                context_hash: comp.context_hash,
                reason: comp.reason,
                abort_reason,
            },
        });

        let completed_run = if let Some(run) = comp.suspended_run {
            if let Some(thread) = self.threads.get_mut(thread_id) {
                thread.status = ThreadStatus::Idle;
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
            Some((run.run_id, outcome.clone()))
        } else {
            if let Some(thread) = self.threads.get_mut(thread_id) {
                thread.status = ThreadStatus::Idle;
            }
            None
        };

        // Retain pending_child_notices untouched; immediately settle every queued Prompt as Aborted.
        for prompt in comp.queued_prompts {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: thread_id.clone(),
                command_id: Some(prompt.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::RunSettled {
                    outcome: outcome.clone(),
                },
            });
        }
        self.settle_thread_queued_prompts(thread_id, outcome, now, output);
        self.on_thread_became_wakeable(thread_id, completed_run, now, output);
    }

    pub(super) fn cancel_compaction_for_close(
        &mut self,
        thread_id: &ThreadId,
        comp: ActiveCompaction,
        close_reason: &str,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.emit_cancel_operation(
            CancelOpRequest {
                thread_id,
                run_id: None,
                step_id: None,
                target_operation_id: comp.operation_id,
                target_operation_kind: OperationKind::CompactContext,
                target_status: IssuedOpStatus::Cancelled,
                reason: Some(close_reason.to_string()),
            },
            output,
        );

        let outcome = RunOutcome::Aborted {
            reason: Some(close_reason.to_string()),
            side_effect_status: SideEffectStatus::None,
        };
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: comp.trigger_command_id,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionAborted {
                operation_id: comp.operation_id,
                source_leaf_id: comp.source_leaf_id,
                context_hash: comp.context_hash,
                reason: comp.reason,
                abort_reason: Some(close_reason.to_string()),
            },
        });
        if let Some(run) = comp.suspended_run {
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
        }
        for prompt in comp.queued_prompts {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: thread_id.clone(),
                command_id: Some(prompt.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::RunSettled {
                    outcome: outcome.clone(),
                },
            });
        }
    }

    /// Drops every entry the just-appended `Compaction` barrier superseded. The active window
    /// becomes the trailing entries the plan preserved plus the barrier itself; when the plan
    /// kept nothing, the barrier is the whole window. The pinned `SystemPrompt` lives on the
    /// `Thread`, not only in the transcript, so trimming never loses it. Advances
    /// `active_from_entry_id` to the first surviving entry. Returns whether the thread is a
    /// child.
    fn trim_superseded_entries(
        &mut self,
        thread_id: &ThreadId,
        first_kept_entry_id: Option<EntryId>,
        barrier_entry_id: EntryId,
    ) -> bool {
        let Some(thread) = self.threads.get_mut(thread_id) else {
            return false;
        };
        let active_from = first_kept_entry_id.unwrap_or(barrier_entry_id);
        thread
            .transcript
            .retain(|entry| entry.entry_id >= active_from);
        thread.active_from_entry_id = Some(active_from);
        thread.parent_thread_id.is_some()
    }
}
