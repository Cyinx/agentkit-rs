//! Phase 5: deterministic per-thread progression — concurrency slots, tool batches, built-in
//! collab tools, and the next `RunModel` dispatch.

use super::*;

impl Runtime {
    /// Grants slots (FIFO) and advances every thread until a full pass makes no progress, so
    /// a slot released by one thread can be taken by another within the same step.
    pub(super) fn phase_advance_threads(
        &mut self,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) {
        self.grant_available_slots(now);
        loop {
            let mut made_progress = false;

            let thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
            for tid in thread_ids {
                // Stage 5a: Advance the active tool batch (AuthorizeTool / RequestApproval /
                // RunTool / built-in collab tools / commit / WaitingInput / WaitingAgents).
                loop {
                    let batch_outcome = {
                        let Some(thread) = self.threads.get_mut(&tid) else {
                            break;
                        };
                        if thread.status != ThreadStatus::Running {
                            break;
                        }
                        let Some(run) = thread.active_run.as_mut() else {
                            break;
                        };
                        if !run.holds_slot {
                            break;
                        }
                        let Some(batch) = run.tool_batch.as_mut() else {
                            break;
                        };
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
                    };

                    let Some((adv, run_id, step_id, trigger_cmd, taken_batch)) = batch_outcome
                    else {
                        break;
                    };

                    output.call_facts.extend(adv.call_facts);
                    for payload in adv.events {
                        output.events.push(self.durable_event(
                            tid.clone(),
                            Some(trigger_cmd.clone()),
                            Some(run_id),
                            Some(step_id),
                            now,
                            payload,
                        ));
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

                    let step_ctx = RunStepContext {
                        thread_id: &tid,
                        run_id,
                        step_id,
                        trigger_cmd: &trigger_cmd,
                        now,
                    };

                    if let Some(collab_action) = adv.pending_collab_action {
                        match self.execute_collab_action(step_ctx, collab_action, proofs, output) {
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

                        if let Some(reason) = adv.write_paused_reason {
                            // A proven pre-start write interception paused this batch: every
                            // started call has now settled, so the blocked run ends with a
                            // machine-readable reason instead of dispatching another model turn.
                            if let Some(thread) = self.threads.get_mut(&tid) {
                                thread.status = ThreadStatus::Errored;
                                thread.active_run = None;
                            }
                            let error = OperationError::write_paused(reason)
                                .with_side_effect_status(adv.aggregate_side_effect_status);
                            self.settle_run_draining_queue(
                                &tid,
                                run_id,
                                step_id,
                                &trigger_cmd,
                                RunOutcome::Failed { error },
                                None,
                                now,
                                output,
                            );
                            made_progress = true;
                        } else if adv.interrupted_run && !has_pending_steers {
                            // A RunInterruptingTool completed cleanly: the run ends in
                            // WaitingInput and trailing queued prompts may start now.
                            let outcome = RunOutcome::InputRequired {
                                final_entry_id: last_entry_id,
                            };
                            if let Some(thread) = self.threads.get_mut(&tid) {
                                thread.active_run = None;
                                thread.status = ThreadStatus::WaitingInput;
                            }
                            self.settle_run_keeping_queue(
                                &tid,
                                run_id,
                                step_id,
                                &trigger_cmd,
                                outcome,
                                now,
                                output,
                            );
                            made_progress = true;
                            if let Some(next_prompt) = self
                                .threads
                                .get_mut(&tid)
                                .and_then(|t| t.queued_prompts.pop_front())
                            {
                                self.start_or_settle_prompt(next_prompt, now, output);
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
                    let (run_id, step_id, notices, steers) = {
                        let Some(run) = thread.active_run.as_mut() else {
                            continue;
                        };
                        if !run.holds_slot
                            || run.phase != RunPhase::AwaitModel
                            || !run.needs_model_dispatch
                        {
                            continue;
                        }
                        (
                            run.run_id,
                            run.step_id,
                            thread.pending_child_notices.drain(..).collect::<Vec<_>>(),
                            run.pending_steers.drain(..).collect::<Vec<_>>(),
                        )
                    };

                    let mut notice_entry_ids = Vec::new();
                    for notice in notices {
                        let entry_id = self.append_entry(
                            &tid,
                            Some(run_id),
                            Some(step_id),
                            TranscriptEntryKind::Message {
                                message: notice.to_canonical_message(),
                            },
                            now,
                            output,
                        );
                        if let Some(entry_id) = entry_id {
                            notice_entry_ids.push(entry_id);
                        }
                    }

                    let mut steer_events = Vec::new();
                    for steer in steers {
                        let user_message = CanonicalMessage {
                            role: MessageRole::User,
                            content: steer.content,
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        };
                        let steer_command_id = steer.command_id;
                        if let Some(entry_id) = self.append_entry(
                            &tid,
                            Some(run_id),
                            Some(step_id),
                            TranscriptEntryKind::Message {
                                message: user_message,
                            },
                            now,
                            output,
                        ) {
                            steer_events.push((steer_command_id, entry_id));
                        }
                    }

                    // Build the exact candidate RunModel payload first without touching run
                    // dispatch bookkeeping; pressure compaction inspects this exact payload.
                    let model_dispatch = 'model_op: {
                        let Some(thread) = self.threads.get(&tid) else {
                            break 'model_op None;
                        };
                        let Some(run) = thread.active_run.as_ref() else {
                            break 'model_op None;
                        };
                        let attempt = run.attempt;
                        let trigger_command_id = run.trigger_command_id.clone();
                        let op_id = self.counters.alloc_operation_id();
                        let model_deadline = self
                            .config
                            .model_timeout_ms
                            .map(|ms| now.saturating_add_millis(ms));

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

                        let should_pressure_compact = self
                            .config
                            .compaction_policy
                            .pressure_trigger_tokens
                            .is_some_and(|trigger_tokens| {
                                estimate_input_tokens(&op) >= trigger_tokens
                            })
                            && has_new_entries_since_last_compaction(&thread.transcript)
                            && plan_compaction(
                                &thread.transcript,
                                thread.leaf_id,
                                thread.system_prompt.as_ref(),
                                self.config.compaction_policy.keep_recent_messages,
                            )
                            .ok()
                            .flatten()
                            .is_some();

                        if should_pressure_compact {
                            // Context Pressure Compaction: suspend this Run before issuing
                            // the model call, using the same suspend/resume machinery as
                            // overflow compaction (with CompactionReason::Threshold).
                            // Shutdown finalization never reaches phase_advance_threads.
                            let detached = self
                                .threads
                                .get_mut(&tid)
                                .and_then(|t| t.active_run.take())
                                .map(|mut run| {
                                    run.holds_slot = false;
                                    run.run_timeout.pause(now);
                                    run.needs_model_dispatch = false;
                                    run
                                });
                            if let Some(suspended_run) = detached {
                                let mut suspended = Some(suspended_run);
                                if self.start_compaction(
                                    tid.clone(),
                                    CompactionReason::Threshold,
                                    None,
                                    &mut suspended,
                                    now,
                                    output,
                                ) {
                                    made_progress = true;
                                    break 'model_op None;
                                }
                                // `plan_compaction` precheck above guarantees a plan exists;
                                // restore defensively without touching timeout/deadline state.
                                if let Some(t) = self.threads.get_mut(&tid)
                                    && let Some(mut run) = suspended
                                {
                                    run.holds_slot = true;
                                    run.needs_model_dispatch = true;
                                    t.active_run = Some(run);
                                }
                            }
                        }

                        let Some(thread) = self.threads.get_mut(&tid) else {
                            break 'model_op None;
                        };
                        let Some(run) = thread.active_run.as_mut() else {
                            break 'model_op None;
                        };
                        run.active_model_op_id = Some(op_id);
                        run.model_deadline = model_deadline;
                        run.needs_model_dispatch = false;
                        break 'model_op Some((op, trigger_command_id, attempt));
                    };
                    Some((
                        run_id,
                        step_id,
                        notice_entry_ids,
                        steer_events,
                        model_dispatch,
                    ))
                };

                let Some((run_id, step_id, notice_entry_ids, steer_events, model_dispatch)) =
                    dispatch
                else {
                    continue;
                };

                // Emit durable events for notices/steers already appended above even when
                // pressure compaction suspended the Run before RunModel dispatch.
                for entry_id in notice_entry_ids {
                    output.events.push(self.durable_event(
                        tid.clone(),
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
                for (steer_command_id, entry_id) in steer_events {
                    output.events.push(self.durable_event(
                        tid.clone(),
                        Some(steer_command_id.clone()),
                        Some(run_id),
                        Some(step_id),
                        now,
                        RuntimeEventPayload::MessageAppended {
                            entry_id,
                            role: MessageRole::User,
                        },
                    ));
                    output.events.push(self.durable_event(
                        tid.clone(),
                        Some(steer_command_id),
                        Some(run_id),
                        Some(step_id),
                        now,
                        RuntimeEventPayload::SteerApplied { entry_id },
                    ));
                }
                let Some((op, trigger_command_id, attempt)) = model_dispatch else {
                    continue;
                };
                let operation_id = op.operation_id;
                self.record_issued_op(
                    operation_id,
                    IssuedOperationRecord::active(OperationKind::RunModel, tid.clone())
                        .with_run_step(Some(run_id), Some(step_id))
                        .with_attempt(Some(attempt)),
                );
                if attempt == 1 {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Transient,
                        thread_id: tid.clone(),
                        command_id: Some(trigger_command_id),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload: RuntimeEventPayload::StepStarted,
                    });
                }
                output.operations.push(Operation::RunModel(op));
            }

            // A wait can complete after its parent was visited, even when no slot
            // was released. Grant against the current queues before deciding to stop.
            let granted = self.grant_available_slots(now);
            if !made_progress && !granted {
                break;
            }
        }
    }
}
