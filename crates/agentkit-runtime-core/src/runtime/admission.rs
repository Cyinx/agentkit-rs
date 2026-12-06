use super::*;

impl Runtime {
    pub(super) fn validate_command_admission(
        &self,
        thread: &ThreadState,
        command: &RuntimeCommand,
    ) -> Result<(), CoreError> {
        let tid = &thread.thread_id;
        match command {
            RuntimeCommand::Prompt(_) => {
                // During Compacting, multiple Prompts may queue cleanly in FIFO order.
                if thread.status == ThreadStatus::Compacting {
                    return Ok(());
                }
                // Reject if another Prompt, Wait, or Compact is already buffered for this thread in the same tick.
                let conflicting_buffered = self.pending_commands.iter().any(|c| {
                    matches!(
                        c,
                        RuntimeCommand::Prompt(p) if &p.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Wait(w) if &w.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Compact(cm) if &cm.thread_id == tid
                    )
                });
                if conflicting_buffered {
                    let compact_buffered = self
                        .pending_commands
                        .iter()
                        .any(|c| matches!(c, RuntimeCommand::Compact(cm) if &cm.thread_id == tid));
                    return Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: if compact_buffered {
                            ThreadStatus::Compacting
                        } else if thread.status == ThreadStatus::PendingCreate {
                            ThreadStatus::PendingCreate
                        } else {
                            ThreadStatus::Running
                        },
                    });
                }
                match thread.status {
                    ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                        Ok(())
                    }
                    ThreadStatus::PendingCreate => {
                        let can_queue = thread.pending_create.as_ref().is_some_and(|pc| {
                            pc.opening_task.is_none() && pc.queued_prompt.is_none()
                        });
                        if can_queue {
                            Ok(())
                        } else {
                            Err(CoreError::ThreadBusy {
                                thread_id: tid.clone(),
                                status: ThreadStatus::PendingCreate,
                            })
                        }
                    }
                    ThreadStatus::Closing
                    | ThreadStatus::Closed
                    | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                        thread_id: tid.clone(),
                        status: thread.status,
                    }),
                    other => Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: other,
                    }),
                }
            }
            RuntimeCommand::Wait(cmd) => {
                let conflicting_buffered = self.pending_commands.iter().any(|c| {
                    matches!(
                        c,
                        RuntimeCommand::Prompt(p) if &p.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Wait(w) if &w.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Compact(cm) if &cm.thread_id == tid
                    )
                });
                if conflicting_buffered {
                    return Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: ThreadStatus::WaitingAgents,
                    });
                }
                match thread.status {
                    ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                        self.validate_and_dedup_wait_targets(tid, &cmd.targets)?;
                        Ok(())
                    }
                    ThreadStatus::Closing
                    | ThreadStatus::Closed
                    | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                        thread_id: tid.clone(),
                        status: thread.status,
                    }),
                    other => Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: other,
                    }),
                }
            }
            RuntimeCommand::SetSystemPrompt(_) => match thread.status {
                ThreadStatus::Closing
                | ThreadStatus::Closed
                | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                    thread_id: tid.clone(),
                    status: thread.status,
                }),
                status if !thread.loaded => Err(CoreError::InvalidStateForCommand {
                    thread_id: tid.clone(),
                    status,
                    command: command.kind_name().to_string(),
                }),
                _ => Ok(()),
            },
            RuntimeCommand::Abort(_) => match thread.status {
                ThreadStatus::Running
                | ThreadStatus::WaitingApproval
                | ThreadStatus::WaitingAgents
                | ThreadStatus::Compacting
                | ThreadStatus::Loading
                | ThreadStatus::PendingCreate => Ok(()),
                other => Err(CoreError::InvalidStateForCommand {
                    thread_id: tid.clone(),
                    status: other,
                    command: command.kind_name().to_string(),
                }),
            },
            RuntimeCommand::Steer(_) | RuntimeCommand::FollowUp(_) => match thread.status {
                ThreadStatus::Running
                | ThreadStatus::WaitingApproval
                | ThreadStatus::WaitingAgents
                    if thread.active_run.is_some() =>
                {
                    Ok(())
                }
                ThreadStatus::Closing
                | ThreadStatus::Closed
                | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                    thread_id: tid.clone(),
                    status: thread.status,
                }),
                other => Err(CoreError::InvalidStateForCommand {
                    thread_id: tid.clone(),
                    status: other,
                    command: command.kind_name().to_string(),
                }),
            },
            RuntimeCommand::ResolveApproval(cmd) => self.validate_resolve_approval(thread, cmd),
            RuntimeCommand::CloseThread(_) => match thread.status {
                ThreadStatus::Closing
                | ThreadStatus::Closed
                | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                    thread_id: tid.clone(),
                    status: thread.status,
                }),
                _ => Ok(()),
            },
            RuntimeCommand::ConvergeClosingThreads(_) => Ok(()),
            RuntimeCommand::Compact(_) => {
                let conflicting_buffered = self.pending_commands.iter().any(|c| {
                    matches!(
                        c,
                        RuntimeCommand::Prompt(p) if &p.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Wait(w) if &w.thread_id == tid
                    ) || matches!(
                        c,
                        RuntimeCommand::Compact(cm) if &cm.thread_id == tid
                    )
                });
                if conflicting_buffered {
                    return Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: ThreadStatus::Compacting,
                    });
                }
                match thread.status {
                    ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                        if !thread.loaded {
                            return Err(CoreError::InvalidStateForCommand {
                                thread_id: tid.clone(),
                                status: thread.status,
                                command: command.kind_name().to_string(),
                            });
                        }
                        let plan = plan_compaction(
                            &thread.transcript,
                            thread.leaf_id,
                            thread.system_prompt.as_ref(),
                            self.config.compaction_policy.keep_recent_messages,
                        )?;
                        if plan.is_none() {
                            return Err(CoreError::InvalidStateForCommand {
                                thread_id: tid.clone(),
                                status: thread.status,
                                command: command.kind_name().to_string(),
                            });
                        }
                        Ok(())
                    }
                    ThreadStatus::Closing
                    | ThreadStatus::Closed
                    | ThreadStatus::OrphanCleanupPending => Err(CoreError::ThreadClosed {
                        thread_id: tid.clone(),
                        status: thread.status,
                    }),
                    other => Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: other,
                    }),
                }
            }
        }
    }

    pub(super) fn validate_resolve_approval(
        &self,
        thread: &ThreadState,
        cmd: &ResolveApprovalCommand,
    ) -> Result<(), CoreError> {
        if cmd.runtime_incarnation > self.runtime_incarnation {
            return Err(CoreError::FutureRuntimeIncarnation {
                current: self.runtime_incarnation,
                provided: cmd.runtime_incarnation,
            });
        }
        if cmd.runtime_incarnation < self.runtime_incarnation {
            return Err(CoreError::StaleRuntimeIncarnation {
                current: self.runtime_incarnation,
                provided: cmd.runtime_incarnation,
            });
        }

        if let Some((item, spec)) = thread
            .active_run
            .as_ref()
            .and_then(|r| r.tool_batch.as_ref())
            .and_then(|b| b.find_pending_approval(cmd.operation_id))
        {
            if item.call_id != cmd.call_id {
                return Err(CoreError::MismatchedCallId {
                    operation_id: cmd.operation_id,
                    expected: Some(item.call_id.clone()),
                    actual: Some(cmd.call_id.clone()),
                });
            }
            if spec.args_hash != cmd.args_hash {
                return Err(CoreError::MismatchedArgsHash {
                    operation_id: cmd.operation_id,
                    expected: spec.args_hash.clone(),
                    actual: cmd.args_hash.clone(),
                });
            }
            if spec.policy_version != cmd.policy_version {
                return Err(CoreError::MismatchedPolicyVersion {
                    operation_id: cmd.operation_id,
                    expected: spec.policy_version.clone(),
                    actual: cmd.policy_version.clone(),
                });
            }
            if self.last_logical_time.is_due(spec.approval_deadline) {
                return Err(CoreError::ApprovalExpired {
                    thread_id: thread.thread_id.clone(),
                    operation_id: cmd.operation_id,
                    deadline: spec.approval_deadline,
                    logical_time: self.last_logical_time,
                });
            }
            let already_buffered = self.pending_commands.iter().any(|c| {
                matches!(
                    c,
                    RuntimeCommand::ResolveApproval(existing)
                        if existing.thread_id == cmd.thread_id
                            && existing.operation_id == cmd.operation_id
                )
            });
            if already_buffered {
                return Err(CoreError::ApprovalAlreadyResolved {
                    thread_id: thread.thread_id.clone(),
                    operation_id: cmd.operation_id,
                });
            }
            return Ok(());
        }

        // Not currently pending on this thread: inspect issued history to return an accurate error.
        if let Some(rec) = self.issued_ops.get(&cmd.operation_id)
            && rec.kind == OperationKind::RequestApproval
            && rec.thread_id == thread.thread_id
        {
            match rec.status {
                IssuedOpStatus::TimedOut => {
                    return Err(CoreError::ApprovalExpired {
                        thread_id: thread.thread_id.clone(),
                        operation_id: cmd.operation_id,
                        deadline: rec.approval_deadline.unwrap_or(self.last_logical_time),
                        logical_time: self.last_logical_time,
                    });
                }
                IssuedOpStatus::Completed => {
                    return Err(CoreError::ApprovalAlreadyResolved {
                        thread_id: thread.thread_id.clone(),
                        operation_id: cmd.operation_id,
                    });
                }
                IssuedOpStatus::Cancelled | IssuedOpStatus::Active => {}
            }
        }

        if thread.has_pending_approval() {
            Err(CoreError::ApprovalNotFound {
                thread_id: thread.thread_id.clone(),
                operation_id: cmd.operation_id,
            })
        } else {
            Err(CoreError::InvalidStateForCommand {
                thread_id: thread.thread_id.clone(),
                status: thread.status,
                command: "resolve_approval".to_string(),
            })
        }
    }

    pub(super) fn apply_command(
        &mut self,
        command: RuntimeCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        match command {
            RuntimeCommand::Prompt(cmd) => self.handle_prompt(cmd, now, output),
            RuntimeCommand::Steer(cmd) => self.handle_steer(cmd, now, output),
            RuntimeCommand::FollowUp(cmd) => self.handle_follow_up(cmd, now, output),
            RuntimeCommand::SetSystemPrompt(cmd) => {
                self.handle_set_system_prompt(cmd, now, output);
            }
            RuntimeCommand::Abort(cmd) => self.handle_abort(cmd, now, output),
            RuntimeCommand::CloseThread(cmd) => self.handle_close_thread(cmd, now, output),
            RuntimeCommand::ConvergeClosingThreads(cmd) => {
                self.handle_converge_closing_threads(cmd, now, output);
            }
            RuntimeCommand::ResolveApproval(cmd) => {
                self.handle_resolve_approval(cmd, now, output);
            }
            RuntimeCommand::Wait(cmd) => self.handle_wait_command(cmd, now, output),
            RuntimeCommand::Compact(cmd) => self.handle_compact(cmd, now, output),
        }
    }

    pub(super) fn handle_steer(
        &mut self,
        cmd: SteerCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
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

        let steer_info = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return;
            };
            let is_sub = thread.parent_thread_id.is_some();
            let Some(run) = thread.active_run.as_mut() else {
                return;
            };
            let run_id = run.run_id;
            let step_id = run.step_id;
            run.pending_steers.push_back(QueuedUserInput {
                command_id: cmd.command_id.clone(),
                content: cmd.content,
            });

            let mut wait_events = Vec::new();
            if let Some((ref wait_res, ref call_info)) = active_wait_snapshot {
                thread.active_wait = None;
                let call_id = call_info.as_ref().map(|(_, cid)| cid.clone());
                wait_events.push(RuntimeEventPayload::WaitCompleted {
                    call_id,
                    result: wait_res.clone(),
                });
                if let Some((call_index, _)) = call_info
                    && let Some(batch) = run.tool_batch.as_mut()
                {
                    let res_json = serde_json::to_value(wait_res).unwrap_or(Value::Null);
                    if let Some(ev) =
                        batch.complete_waiting_agents_interrupted_by_steer(*call_index, res_json)
                    {
                        wait_events.push(ev);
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
            (
                run_id,
                step_id,
                wait_events,
                batch_res,
                wake_for_slot,
                is_sub,
            )
        };

        let (run_id, step_id, wait_events, batch_res, wake_for_slot, is_sub) = steer_info;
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

        for payload in wait_events {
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

        if let Some(res) = batch_res {
            for approval_op_id in res.cancelled_approval_op_ids {
                if let Some(rec) = self.issued_ops.get_mut(&approval_op_id) {
                    rec.status = IssuedOpStatus::Cancelled;
                }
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
    }

    pub(super) fn handle_follow_up(
        &mut self,
        cmd: FollowUpCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
            return;
        };
        let Some(run) = thread.active_run.as_mut() else {
            return;
        };
        let run_id = run.run_id;
        let step_id = run.step_id;
        run.pending_follow_ups.push_back(QueuedUserInput {
            command_id: cmd.command_id.clone(),
            content: cmd.content,
        });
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
    }

    pub(super) fn handle_set_system_prompt(
        &mut self,
        cmd: SetSystemPromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
            return;
        };
        if !thread.loaded
            || matches!(
                thread.status,
                ThreadStatus::Closing | ThreadStatus::Closed | ThreadStatus::OrphanCleanupPending
            )
        {
            return;
        }
        let next_version = thread.system_prompt.as_ref().map_or(1, |sp| sp.version + 1);
        let sp = SystemPrompt::with_version(cmd.content, next_version);
        let entry_id = self.counters.alloc_entry_id();
        let parent_entry_id = thread.leaf_id;
        thread.transcript.push(TranscriptEntry {
            entry_id,
            parent_entry_id,
            logical_time: now,
            run_id: thread.active_run.as_ref().map(|r| r.run_id),
            step_id: thread.active_run.as_ref().map(|r| r.step_id),
            kind: TranscriptEntryKind::SystemPrompt {
                system_prompt: sp.clone(),
            },
        });
        thread.leaf_id = Some(entry_id);
        let content_hash = sp.content_hash.clone();
        thread.system_prompt = Some(sp);

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: cmd.thread_id,
            command_id: Some(cmd.command_id),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::SystemPromptUpdated {
                version: next_version,
                content_hash,
                entry_id,
            },
        });
    }

    pub(super) fn handle_prompt(
        &mut self,
        cmd: PromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        // If this Prompt was admitted while the thread was Compacting and compaction failed,
        // timed out, or was aborted earlier in the SAME step, NEVER blindly start RunModel:
        // immediately settle it with the same explicit terminal outcome!
        if let Some(terminal_outcome) = self
            .compaction_terminal_this_tick
            .get(&cmd.thread_id)
            .cloned()
        {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: cmd.thread_id,
                command_id: Some(cmd.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::RunSettled {
                    outcome: terminal_outcome,
                },
            });
            return;
        }

        let status_and_loaded = {
            let Some(thread) = self.threads.get(&cmd.thread_id) else {
                return;
            };
            (thread.status, thread.loaded)
        };

        if status_and_loaded.0 == ThreadStatus::Compacting {
            if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
                if let Some(comp) = thread.active_compaction.as_mut() {
                    comp.queued_prompts.push_back(cmd);
                } else {
                    thread.queued_prompts.push_back(cmd);
                }
            }
            return;
        }

        if status_and_loaded.0 == ThreadStatus::PendingCreate {
            if let Some(thread) = self.threads.get_mut(&cmd.thread_id)
                && let Some(pc) = thread.pending_create.as_mut()
                && pc.opening_task.is_none()
                && pc.queued_prompt.is_none()
            {
                pc.queued_prompt = Some(cmd);
            }
            return;
        }

        if !matches!(
            status_and_loaded.0,
            ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
        ) {
            // If an accepted Prompt collides in the same tick with an Overflow compaction resuming
            // its suspended run into Running, retain it in queued_prompts so it is never dropped.
            if status_and_loaded.0 == ThreadStatus::Running {
                if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
                    thread.queued_prompts.push_back(cmd);
                }
                return;
            }
            // If an accepted Prompt collides in the same tick with CreateThread failure or
            // CloseThread, guarantee the accepted Prompt still reaches an explicit terminal outcome.
            if matches!(
                status_and_loaded.0,
                ThreadStatus::Closing | ThreadStatus::Closed | ThreadStatus::OrphanCleanupPending
            ) {
                let outcome = match self
                    .threads
                    .get(&cmd.thread_id)
                    .and_then(|t| t.create_failure_error.clone())
                {
                    Some(error) => RunOutcome::Failed { error },
                    None => RunOutcome::Aborted {
                        reason: Some("thread closed before prompt started".to_string()),
                        side_effect_status: SideEffectStatus::None,
                    },
                };
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: cmd.thread_id,
                    command_id: Some(cmd.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::RunSettled { outcome },
                });
            }
            return;
        }

        if !status_and_loaded.1 {
            if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
                thread.status = ThreadStatus::Loading;
                thread.active_load_op_id = None;
                thread.pending_load_prompt = Some(cmd);
            }
            return;
        }

        self.start_prompt_run(cmd, now, output);
    }

    pub(super) fn start_prompt_run(
        &mut self,
        cmd: PromptCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let is_sub = {
            let Some(thread) = self.threads.get(&cmd.thread_id) else {
                return;
            };
            if !matches!(
                thread.status,
                ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
            ) {
                return;
            }
            thread.parent_thread_id.is_some()
        };

        let run_id = self.counters.alloc_run_id();
        let step_id = self.counters.alloc_step_id();

        // Drain any queued background child completion notices chronologically BEFORE the new prompt.
        let notice_entries = self.drain_child_notices_to_transcript(
            &cmd.thread_id,
            Some(run_id),
            Some(step_id),
            now,
        );
        for entry_id in notice_entries {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: cmd.thread_id.clone(),
                command_id: None,
                run_id: Some(run_id),
                step_id: Some(step_id),
                payload: RuntimeEventPayload::MessageAppended {
                    entry_id,
                    role: MessageRole::User,
                },
            });
        }

        let entry_id = self.counters.alloc_entry_id();

        let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
            return;
        };
        let parent_entry_id = thread.leaf_id;

        let user_message = CanonicalMessage {
            role: MessageRole::User,
            content: cmd.content,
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

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: cmd.thread_id.clone(),
            command_id: Some(cmd.command_id.clone()),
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
            thread_id: cmd.thread_id,
            command_id: Some(cmd.command_id),
            run_id: Some(run_id),
            step_id: Some(step_id),
            payload: RuntimeEventPayload::RunStarted {
                prompt_entry_id: entry_id,
            },
        });
    }

    pub(super) fn handle_abort(
        &mut self,
        cmd: AbortCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.remove_slot_waiter(&cmd.thread_id);

        // Handle Abort on Compacting: immediately unbind & cancel CompactContext, retain all
        // queued ChildNotices, and settle every queued Prompt (plus any suspended overflow Run)
        // with RunOutcome::Aborted without emitting RunModel.
        let active_compaction = self.threads.get_mut(&cmd.thread_id).and_then(|t| {
            if t.status == ThreadStatus::Compacting {
                t.active_compaction.take()
            } else {
                None
            }
        });
        if let Some(comp) = active_compaction {
            self.abort_active_compaction(&cmd.thread_id, comp, cmd.reason, now, output);
            return;
        }
        // Defensive fallback if a thread was restored directly into Compacting without an in-memory op.
        let bare_compacting = self.threads.get_mut(&cmd.thread_id).is_some_and(|t| {
            if t.status == ThreadStatus::Compacting {
                t.status = ThreadStatus::Idle;
                true
            } else {
                false
            }
        });
        if bare_compacting {
            self.mark_thread_snapshot_dirty(&cmd.thread_id);
            let outcome = RunOutcome::Aborted {
                reason: cmd.reason,
                side_effect_status: SideEffectStatus::None,
            };
            self.compaction_terminal_this_tick
                .insert(cmd.thread_id.clone(), outcome.clone());
            self.settle_thread_queued_prompts(&cmd.thread_id, outcome, now, output);
            self.on_thread_became_wakeable(&cmd.thread_id, None, now, output);
            return;
        }

        // Handle Abort on PendingCreate: cancel any opening_task or queued Prompt without dropping
        // tracking of the in-flight durable CreateThread/ForkThread operation.
        let pending_create_abort = self.threads.get_mut(&cmd.thread_id).and_then(|t| {
            if t.status == ThreadStatus::PendingCreate {
                if let Some(pc) = t.pending_create.as_mut() {
                    pc.opening_task = None;
                    Some(pc.queued_prompt.take())
                } else {
                    Some(None)
                }
            } else {
                None
            }
        });
        if let Some(queued_prompt) = pending_create_abort {
            self.mark_thread_snapshot_dirty(&cmd.thread_id);
            if let Some(prompt) = queued_prompt {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: cmd.thread_id,
                    command_id: Some(prompt.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: RunOutcome::Aborted {
                            reason: cmd.reason,
                            side_effect_status: SideEffectStatus::None,
                        },
                    },
                });
            }
            return;
        }

        // Handle Abort on standalone WaitingAgents (initiated by RuntimeCommand::Wait without active_run).
        let standalone_wait = self.threads.get_mut(&cmd.thread_id).and_then(|t| {
            if t.status == ThreadStatus::WaitingAgents && t.active_run.is_none() {
                t.status = ThreadStatus::Idle;
                t.active_wait.take()
            } else {
                None
            }
        });
        if let Some(wait) = standalone_wait {
            self.mark_thread_snapshot_dirty(&cmd.thread_id);
            self.emit_aborted_wait_event(
                &cmd.thread_id,
                &wait,
                WaitOutcomeStatus::Aborted,
                now,
                output,
            );
            self.on_thread_became_wakeable(&cmd.thread_id, None, now, output);
            return;
        }

        let loading_cancel = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return;
            };
            if thread.status == ThreadStatus::Loading {
                thread.status = ThreadStatus::Idle;
                Some((
                    thread.active_load_op_id.take(),
                    thread.pending_load_prompt.take(),
                ))
            } else {
                None
            }
        };
        if let Some((load_op_id, pending_prompt)) = loading_cancel {
            self.mark_thread_snapshot_dirty(&cmd.thread_id);
            if let Some(op_id) = load_op_id {
                self.emit_cancel_operation(
                    CancelOpRequest {
                        thread_id: &cmd.thread_id,
                        run_id: None,
                        step_id: None,
                        target_operation_id: op_id,
                        target_operation_kind: OperationKind::LoadThread,
                        target_status: IssuedOpStatus::Cancelled,
                        reason: cmd.reason.clone(),
                    },
                    output,
                );
            }
            if let Some(prompt) = pending_prompt {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: cmd.thread_id.clone(),
                    command_id: Some(prompt.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: RunOutcome::Aborted {
                            reason: cmd.reason,
                            side_effect_status: SideEffectStatus::None,
                        },
                    },
                });
            }
            self.on_thread_became_wakeable(&cmd.thread_id, None, now, output);
            return;
        }

        let (run, active_wait) = {
            let Some(thread) = self.threads.get_mut(&cmd.thread_id) else {
                return;
            };
            let wait = thread.active_wait.take();
            let Some(run) = thread.active_run.take() else {
                return;
            };
            thread.status = ThreadStatus::Idle;
            (run, wait)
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

        let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
        if let Some(op_id) = run.active_model_op_id {
            ops_to_cancel.push((op_id, OperationKind::RunModel));
        }

        let mut side_effect_status = SideEffectStatus::None;
        if let Some(mut batch) = run.tool_batch {
            let abort_reason = cmd.reason.as_deref().unwrap_or("run aborted");
            let cancel_res = batch.settle_for_cancel("aborted", abort_reason);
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
                    thread_id: cmd.thread_id.clone(),
                    command_id: Some(run.trigger_command_id.clone()),
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    payload,
                });
            }
            ops_to_cancel.extend(cancel_res.ops_to_cancel);
            side_effect_status = cancel_res.aggregate_side_effect_status;
            self.append_durable_wal_entry_kinds(
                &cmd.thread_id,
                Some(run.run_id),
                Some(run.step_id),
                cancel_res.wal_entries,
                now,
            );
            let _ = self.commit_tool_batch_to_transcript(
                RunStepContext {
                    thread_id: &cmd.thread_id,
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
                    thread_id: &cmd.thread_id,
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    target_operation_id: op_id,
                    target_operation_kind: target_kind,
                    target_status: IssuedOpStatus::Cancelled,
                    reason: cmd.reason.clone(),
                },
                output,
            );
        }

        let outcome = RunOutcome::Aborted {
            reason: cmd.reason,
            side_effect_status,
        };
        if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
            thread.last_run_id = Some(run.run_id);
            thread.last_run_outcome = Some(outcome.clone());
        }
        self.mark_thread_snapshot_dirty(&cmd.thread_id);
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: cmd.thread_id.clone(),
            command_id: Some(run.trigger_command_id),
            run_id: Some(run.run_id),
            step_id: Some(run.step_id),
            payload: RuntimeEventPayload::RunSettled {
                outcome: outcome.clone(),
            },
        });
        self.settle_thread_queued_prompts(&cmd.thread_id, outcome.clone(), now, output);
        self.on_thread_became_wakeable(&cmd.thread_id, Some((run.run_id, outcome)), now, output);
    }

    pub(super) fn cancel_and_settle_aborted_run(
        &mut self,
        thread_id: &ThreadId,
        run: ActiveRun,
        code: &str,
        reason: Option<String>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
        if let Some(op_id) = run.active_model_op_id {
            ops_to_cancel.push((op_id, OperationKind::RunModel));
        }

        let mut side_effect_status = SideEffectStatus::None;
        if let Some(mut batch) = run.tool_batch {
            let cancel_reason = reason.as_deref().unwrap_or("run aborted");
            let cancel_res = batch.settle_for_cancel(code, cancel_reason);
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
                    reason: reason.clone(),
                },
                output,
            );
        }

        let outcome = RunOutcome::Aborted {
            reason,
            side_effect_status,
        };
        if let Some(thread) = self.threads.get_mut(thread_id) {
            thread.last_run_id = Some(run.run_id);
            thread.last_run_outcome = Some(outcome.clone());
        }
        self.mark_thread_snapshot_dirty(thread_id);
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: thread_id.clone(),
            command_id: Some(run.trigger_command_id),
            run_id: Some(run.run_id),
            step_id: Some(run.step_id),
            payload: RuntimeEventPayload::RunSettled { outcome },
        });
    }
}
