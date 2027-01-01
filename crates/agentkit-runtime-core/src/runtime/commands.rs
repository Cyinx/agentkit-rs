//! Client-command handlers: prompts, mid-run steering, system prompts, and aborts.
//!
//! Every handler returns `Ok(())` when the command changed state (reported as
//! [`CommandOutcome::Admitted`]) or the reason it no longer applies (reported as
//! [`CommandOutcome::Rejected`]); none of them returns silently.

use super::*;

impl Runtime {
    pub(super) fn handle_background_notice(
        &mut self,
        cmd: BackgroundNoticeCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let prompt = cmd.into_prompt();
        let status = self
            .threads
            .get(&prompt.thread_id)
            .map(|thread| thread.status)
            .ok_or_else(|| CoreError::ThreadNotFound {
                thread_id: prompt.thread_id.clone(),
            })?;
        match status {
            ThreadStatus::Compacting => {
                if let Some(thread) = self.threads.get_mut(&prompt.thread_id) {
                    if let Some(compaction) = thread.active_compaction.as_mut() {
                        compaction.queued_prompts.push_back(prompt);
                    } else {
                        thread.queued_prompts.push_back(prompt);
                    }
                }
                Ok(())
            }
            ThreadStatus::Running | ThreadStatus::WaitingApproval | ThreadStatus::WaitingAgents => {
                self.threads
                    .get_mut(&prompt.thread_id)
                    .expect("thread checked above")
                    .queued_prompts
                    .push_back(prompt);
                Ok(())
            }
            ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                self.start_prompt_run(prompt, None, now, output)
            }
            ThreadStatus::Closed => {
                let entry_id = self
                    .append_entry(
                        &prompt.thread_id,
                        None,
                        None,
                        TranscriptEntryKind::Message {
                            message: CanonicalMessage {
                                role: MessageRole::User,
                                content: prompt.content,
                                provider_metadata: BTreeMap::new(),
                                extra: prompt.metadata,
                            },
                        },
                        now,
                        output,
                    )
                    .ok_or_else(|| CoreError::ThreadNotFound {
                        thread_id: prompt.thread_id.clone(),
                    })?;
                output.events.push(self.durable_event(
                    prompt.thread_id,
                    Some(prompt.command_id),
                    None,
                    None,
                    now,
                    RuntimeEventPayload::MessageAppended {
                        entry_id,
                        role: MessageRole::User,
                    },
                ));
                Ok(())
            }
        }
    }

    pub(super) fn handle_steer(
        &mut self,
        cmd: SteerCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        // If WaitingAgents, build the interrupted WaitResult snapshot BEFORE releasing active_wait
        // so children are never aborted and the paired tool_result carries original ToolCallId.
        let active_wait_snapshot = self
            .threads
            .get(&cmd.thread_id)
            .filter(|t| t.status == ThreadStatus::WaitingAgents)
            .and_then(|t| t.active_wait.as_ref())
            .map(|wait| {
                let result = self.build_wait_result(wait, WaitOutcomeStatus::InterruptedBySteer);
                let call_info = match &wait.source {
                    WaitSource::ToolCall {
                        call_index,
                        call_id,
                        ..
                    } => Some((*call_index, call_id.clone())),
                    WaitSource::Command { .. } => None,
                };
                (result, call_info)
            });

        let mut wait_event_payloads = Vec::new();
        let mut wait_call_facts = Vec::new();
        let (run_id, step_id, batch_res, wake_for_slot, is_sub) = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id.clone(),
                });
            };
            let is_sub = thread.parent_thread_id.is_some();
            let status = thread.status;
            let Some(run) = thread.active_run.as_mut() else {
                return Err(CoreError::InvalidStateForCommand {
                    thread_id: cmd.thread_id.clone(),
                    status,
                    command: "steer".to_string(),
                });
            };
            let run_id = run.run_id;
            let step_id = run.step_id;
            run.pending_steers.push_back(QueuedUserInput {
                command_id: cmd.command_id.clone(),
                content: cmd.content,
            });

            if let Some((wait_res, call_info)) = &active_wait_snapshot {
                thread.active_wait = None;
                let call_id = call_info.as_ref().map(|(_, call_id)| call_id.clone());
                wait_event_payloads.push(RuntimeEventPayload::WaitCompleted {
                    call_id,
                    result: wait_res.clone(),
                });
                if let Some((call_index, _)) = call_info
                    && let Some(batch) = run.tool_batch.as_mut()
                {
                    let res_json = serde_json::to_value(wait_res).unwrap_or(Value::Null);
                    if let Some(settlement) =
                        batch.complete_waiting_agents_interrupted_by_steer(*call_index, res_json)
                    {
                        wait_event_payloads.push(settlement.event);
                        wait_call_facts.push(settlement.fact);
                    }
                }
            }

            let batch_res = run.tool_batch.as_mut().map(ToolBatch::apply_steer);
            let wake_for_slot = matches!(
                thread.status,
                ThreadStatus::WaitingApproval | ThreadStatus::WaitingAgents
            );
            if wake_for_slot {
                thread.status = ThreadStatus::Running;
                run.phase = RunPhase::AwaitingSlot;
                run.holds_slot = false;
                run.run_timeout.pause(now);
            }
            (run_id, step_id, batch_res, wake_for_slot, is_sub)
        };

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Transient,
            thread_id: cmd.thread_id.clone(),
            command_id: Some(cmd.command_id.clone()),
            run_id: Some(run_id),
            step_id: Some(step_id),
            payload: RuntimeEventPayload::SteerQueued,
        });

        output.call_facts.extend(wait_call_facts);
        for payload in wait_event_payloads {
            output.events.push(self.durable_event(
                cmd.thread_id.clone(),
                Some(cmd.command_id.clone()),
                Some(run_id),
                Some(step_id),
                now,
                payload,
            ));
        }

        if let Some(res) = batch_res {
            for approval_op_id in res.cancelled_approval_op_ids {
                if let Some(rec) = self.issued_ops.get_mut(&approval_op_id) {
                    rec.status = IssuedOpStatus::Cancelled;
                }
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
            for (op_id, target_kind) in res.ops_to_cancel {
                self.emit_cancel_operation(
                    CancelOpRequest {
                        thread_id: &cmd.thread_id,
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        target_operation_id: op_id,
                        target_operation_kind: target_kind,
                        target_status: IssuedOpStatus::Cancelled,
                        reason: Some("skipped_by_steer".to_string()),
                    },
                    output,
                );
            }
        }

        if wake_for_slot {
            self.enqueue_slot_waiter(cmd.thread_id, is_sub);
        }
        Ok(())
    }

    pub(super) fn handle_follow_up(
        &mut self,
        cmd: FollowUpCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let (run_id, step_id) = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id.clone(),
                });
            };
            let status = thread.status;
            let Some(run) = thread.active_run.as_mut() else {
                return Err(CoreError::InvalidStateForCommand {
                    thread_id: cmd.thread_id.clone(),
                    status,
                    command: "follow_up".to_string(),
                });
            };
            let run_id = run.run_id;
            let step_id = run.step_id;
            run.pending_follow_ups.push_back(QueuedUserInput {
                command_id: cmd.command_id.clone(),
                content: cmd.content,
            });
            (run_id, step_id)
        };
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Transient,
            thread_id: cmd.thread_id,
            command_id: Some(cmd.command_id),
            run_id: Some(run_id),
            step_id: Some(step_id),
            payload: RuntimeEventPayload::FollowUpQueued,
        });
        Ok(())
    }

    pub(super) fn handle_set_system_prompt(
        &mut self,
        cmd: SetSystemPromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let (next_version, run_id, step_id) = {
            let Some(thread) = self.threads.get(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id.clone(),
                });
            };
            if thread.status == ThreadStatus::Closed {
                return Err(CoreError::ThreadClosed {
                    thread_id: cmd.thread_id.clone(),
                    status: ThreadStatus::Closed,
                });
            }
            let next_version = thread.system_prompt.as_ref().map_or(1, |sp| sp.version + 1);
            (
                next_version,
                thread.active_run.as_ref().map(|r| r.run_id),
                thread.active_run.as_ref().map(|r| r.step_id),
            )
        };
        let system_prompt = SystemPrompt::with_version(cmd.content, next_version);
        let entry_id = self.append_entry(
            &cmd.thread_id,
            run_id,
            step_id,
            TranscriptEntryKind::SystemPrompt {
                system_prompt: system_prompt.clone(),
            },
            now,
            output,
        );
        if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
            thread.system_prompt = Some(system_prompt.clone());
        }
        // `append_entry` only fails when the thread vanished between the two lookups above.
        if let Some(entry_id) = entry_id {
            output.events.push(self.durable_event(
                cmd.thread_id,
                Some(cmd.command_id),
                None,
                None,
                now,
                RuntimeEventPayload::SystemPromptUpdated {
                    version: next_version,
                    content_hash: system_prompt.content_hash,
                    entry_id,
                },
            ));
        }
        Ok(())
    }

    pub(super) fn handle_update_session_surface(
        &mut self,
        cmd: UpdateSessionSurfaceCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let Some(thread) = self.threads.get(&cmd.thread_id) else {
            return Err(CoreError::ThreadNotFound {
                thread_id: cmd.thread_id.clone(),
            });
        };
        if thread.status == ThreadStatus::Closed {
            return Err(CoreError::ThreadClosed {
                thread_id: cmd.thread_id.clone(),
                status: ThreadStatus::Closed,
            });
        }
        let tool_count = cmd.tools.len();
        self.config.tools = cmd.tools;
        self.config.default_system_prompt = cmd.default_system_prompt;
        output.events.push(self.durable_event(
            cmd.thread_id,
            Some(cmd.command_id),
            None,
            None,
            now,
            RuntimeEventPayload::SessionSurfaceUpdated {
                signature: cmd.signature,
                tool_count,
            },
        ));
        Ok(())
    }

    pub(super) fn handle_prompt(
        &mut self,
        cmd: PromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let status = self
            .threads
            .get(&cmd.thread_id)
            .map(|t| t.status)
            .ok_or_else(|| CoreError::ThreadNotFound {
                thread_id: cmd.thread_id.clone(),
            })?;
        match status {
            ThreadStatus::Compacting => {
                if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
                    if let Some(comp) = thread.active_compaction.as_mut() {
                        comp.queued_prompts.push_back(cmd);
                    } else {
                        thread.queued_prompts.push_back(cmd);
                    }
                }
                Ok(())
            }
            ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                // If this Prompt was admitted while the thread was Compacting and the compaction
                // failed, timed out, or was aborted earlier in the SAME step, never blindly start
                // RunModel: settle it with that same explicit terminal outcome.
                if let Some(terminal_outcome) = self
                    .compaction_terminal_this_tick
                    .get(&cmd.thread_id)
                    .cloned()
                {
                    self.settle_unstarted_prompt(
                        &cmd.thread_id,
                        cmd.command_id,
                        terminal_outcome,
                        now,
                        output,
                    );
                    return Ok(());
                }
                self.start_prompt_run(cmd, None, now, output)
            }
            // An accepted Prompt colliding with a same-tick Overflow compaction that resumed its
            // suspended Run into Running stays queued so it is never dropped.
            ThreadStatus::Running => {
                if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
                    thread.queued_prompts.push_back(cmd);
                }
                Ok(())
            }
            ThreadStatus::Closed => Err(CoreError::ThreadClosed {
                thread_id: cmd.thread_id,
                status,
            }),
            ThreadStatus::WaitingApproval | ThreadStatus::WaitingAgents => {
                Err(CoreError::ThreadBusy {
                    thread_id: cmd.thread_id,
                    status,
                })
            }
        }
    }

    pub(super) fn start_prompt_run(
        &mut self,
        cmd: PromptCommand,
        continued_from: Option<RunId>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let is_sub = {
            let Some(thread) = self.threads.get(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id.clone(),
                });
            };
            if !matches!(
                thread.status,
                ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
            ) {
                return Err(CoreError::ThreadBusy {
                    thread_id: cmd.thread_id.clone(),
                    status: thread.status,
                });
            }
            thread.parent_thread_id.is_some()
        };

        let run_id = self.counters.alloc_run_id();
        let step_id = self.counters.alloc_step_id();

        // Drain any queued background child completion notices chronologically BEFORE the new prompt.
        let notice_entry_ids = self.drain_child_notices_to_transcript(
            &cmd.thread_id,
            Some(run_id),
            Some(step_id),
            now,
            output,
        );
        for entry_id in notice_entry_ids {
            output.events.push(self.durable_event(
                cmd.thread_id.clone(),
                None,
                Some(run_id),
                Some(step_id),
                now,
                RuntimeEventPayload::MessageAppended {
                    entry_id,
                    role: MessageRole::User,
                },
            ));
        }

        let user_message = CanonicalMessage {
            role: MessageRole::User,
            content: cmd.content,
            provider_metadata: BTreeMap::new(),
            extra: cmd.metadata,
        };
        let entry_id = self
            .append_entry(
                &cmd.thread_id,
                Some(run_id),
                Some(step_id),
                TranscriptEntryKind::Message {
                    message: user_message,
                },
                now,
                output,
            )
            .ok_or_else(|| CoreError::ThreadNotFound {
                thread_id: cmd.thread_id.clone(),
            })?;

        let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
            return Err(CoreError::ThreadNotFound {
                thread_id: cmd.thread_id.clone(),
            });
        };
        thread.status = ThreadStatus::Running;
        thread.last_run_id = Some(run_id);
        thread.last_run_outcome = None;
        thread.active_run = Some(ActiveRun {
            run_id,
            step_id,
            trigger_command_id: cmd.command_id.clone(),
            phase: RunPhase::AwaitingSlot,
            holds_slot: false,
            attempt: 1,
            overflow_compactions: 0,
            active_model_op_id: None,
            model_deadline: None,
            run_timeout: RunTimeoutState::new_paused(self.config.run_timeout_ms),
            retry_at: None,
            needs_model_dispatch: true,
            tool_batch: None,
            pending_steers: VecDeque::new(),
            pending_follow_ups: VecDeque::new(),
        });
        self.enqueue_slot_waiter(cmd.thread_id.clone(), is_sub);

        output.events.push(self.durable_event(
            cmd.thread_id.clone(),
            Some(cmd.command_id.clone()),
            Some(run_id),
            Some(step_id),
            now,
            RuntimeEventPayload::MessageAppended {
                entry_id,
                role: MessageRole::User,
            },
        ));
        output.events.push(self.durable_event(
            cmd.thread_id,
            Some(cmd.command_id),
            Some(run_id),
            Some(step_id),
            now,
            RuntimeEventPayload::RunStarted {
                prompt_entry_id: entry_id,
                continued_from,
            },
        ));
        Ok(())
    }

    pub(super) fn handle_abort(
        &mut self,
        cmd: AbortCommand,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        self.remove_slot_waiter(&cmd.thread_id);

        // Abort on Compacting: immediately unbind & cancel CompactContext, retain all queued
        // ChildNotices, and settle every queued Prompt (plus any suspended overflow Run) with
        // RunOutcome::Aborted without emitting RunModel.
        let active_compaction = self.threads.get_mut(&cmd.thread_id).and_then(|t| {
            if t.status == ThreadStatus::Compacting {
                t.active_compaction.take()
            } else {
                None
            }
        });
        if let Some(comp) = active_compaction {
            self.abort_active_compaction(
                &cmd.thread_id,
                comp,
                cmd.reason,
                RunAbortOrigin::Command,
                now,
                output,
            );
            return Ok(());
        }

        // Abort on standalone WaitingAgents (initiated by RuntimeCommand::Wait without active_run).
        let standalone_wait = self.threads.get_mut(&cmd.thread_id).and_then(|t| {
            if t.status == ThreadStatus::WaitingAgents && t.active_run.is_none() {
                t.status = ThreadStatus::Idle;
                t.active_wait.take()
            } else {
                None
            }
        });
        if let Some(wait) = standalone_wait {
            self.emit_aborted_wait_event(
                &cmd.thread_id,
                &wait,
                WaitOutcomeStatus::Aborted,
                now,
                output,
            );
            self.on_thread_became_wakeable(&cmd.thread_id, None, now, output);
            return Ok(());
        }

        let (run, active_wait) = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return Err(CoreError::ThreadNotFound {
                    thread_id: cmd.thread_id.clone(),
                });
            };
            if thread.active_run.is_none() {
                return Err(CoreError::InvalidStateForCommand {
                    thread_id: cmd.thread_id.clone(),
                    status: thread.status,
                    command: "abort".to_string(),
                });
            }
            let active_wait = thread.active_wait.take();
            let Some(run) = thread.active_run.take() else {
                thread.active_wait = active_wait;
                return Err(CoreError::InvalidStateForCommand {
                    thread_id: cmd.thread_id.clone(),
                    status: thread.status,
                    command: "abort".to_string(),
                });
            };
            thread.status = ThreadStatus::Idle;
            (run, active_wait)
        };
        if let Some(wait) = active_wait {
            self.emit_aborted_wait_event(
                &cmd.thread_id,
                &wait,
                WaitOutcomeStatus::Aborted,
                now,
                output,
            );
        }

        let (run_id, step_id, trigger_command_id) =
            (run.run_id, run.step_id, run.trigger_command_id.clone());
        let side_effect_status = self.cancel_active_run(
            &cmd.thread_id,
            run,
            "aborted",
            cmd.reason.as_deref().unwrap_or("run aborted"),
            IssuedOpStatus::Cancelled,
            cmd.reason.clone(),
            now,
            proofs,
            output,
        );
        self.settle_run_draining_queue(
            &cmd.thread_id,
            run_id,
            step_id,
            &trigger_command_id,
            RunOutcome::Aborted {
                reason: cmd.reason,
                side_effect_status,
            },
            Some(RunAbortOrigin::Command),
            now,
            output,
        );
        Ok(())
    }
}
