//! Command admission: eager validation in `ingest_command`, re-validation when `step()`
//! evaluates a buffered command, and the exactly-one-`CommandOutcome` dispatch.

use super::*;

impl Runtime {
    /// Validates `command` against the current state of `thread`.
    ///
    /// Called twice for every buffered command: eagerly by `ingest_command`, and again by
    /// `step()` right before the command is applied. The second call is what turns a same-step
    /// preemption (an `Abort` / `CloseThread` / expired deadline evaluated earlier in the step)
    /// into an explicit `CommandOutcome::Rejected` instead of a silent drop.
    pub(super) fn validate_command_admission(
        &self,
        thread: &ThreadState,
        command: &RuntimeCommand,
    ) -> Result<(), CoreError> {
        let tid = &thread.thread_id;
        // Never reinterpret an expired control as a command for the next Run on this Thread.
        if let Some(target) = command.control_target()
            && thread
                .control_target(&self.config.session_id, self.runtime_incarnation)
                .as_ref()
                != Some(target)
        {
            return Err(CoreError::ControlTargetChanged {
                thread_id: tid.clone(),
            });
        }
        // Only one immediate start per Thread can be buffered in the same step.
        let conflicts_with_buffered = |c: &RuntimeCommand| {
            c.thread_id() == tid
                && matches!(
                    c,
                    RuntimeCommand::Prompt(_)
                        | RuntimeCommand::ContinueRun(_)
                        | RuntimeCommand::Wait(_)
                        | RuntimeCommand::Compact(_)
                )
        };
        let closed = || CoreError::ThreadClosed {
            thread_id: tid.clone(),
            status: ThreadStatus::Closed,
        };
        let invalid_state = |status: ThreadStatus| CoreError::InvalidStateForCommand {
            thread_id: tid.clone(),
            status,
            command: command.kind_name().to_string(),
        };

        match command {
            // Only ordinary Prompts may queue during Compaction.
            RuntimeCommand::Prompt(_) if thread.status == ThreadStatus::Compacting => Ok(()),
            RuntimeCommand::BackgroundNotice(_) => Ok(()),
            RuntimeCommand::Prompt(_) | RuntimeCommand::ContinueRun(_) => {
                if self.pending_commands.iter().any(conflicts_with_buffered) {
                    let compact_buffered = self
                        .pending_commands
                        .iter()
                        .any(|c| matches!(c, RuntimeCommand::Compact(cm) if &cm.thread_id == tid));
                    return Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: if compact_buffered {
                            ThreadStatus::Compacting
                        } else {
                            ThreadStatus::Running
                        },
                    });
                }
                match thread.status {
                    ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {}
                    ThreadStatus::Closed => return Err(closed()),
                    status => {
                        return Err(CoreError::ThreadBusy {
                            thread_id: tid.clone(),
                            status,
                        });
                    }
                }
                if let RuntimeCommand::ContinueRun(cmd) = command {
                    if thread.has_pending_work() {
                        return Err(CoreError::ThreadBusy {
                            thread_id: tid.clone(),
                            status: thread.status,
                        });
                    }
                    // Standalone Compaction can replace last_run_outcome without starting
                    // a Run. Check the identity here; the Host checks interruption provenance.
                    if thread.last_run_id != Some(cmd.predecessor_run_id)
                        || cmd.text.trim().is_empty()
                    {
                        return Err(invalid_state(thread.status));
                    }
                }
                Ok(())
            }
            RuntimeCommand::Wait(cmd) => {
                if self.pending_commands.iter().any(conflicts_with_buffered) {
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
                    ThreadStatus::Closed => Err(closed()),
                    other => Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: other,
                    }),
                }
            }
            RuntimeCommand::SetSystemPrompt(_) | RuntimeCommand::UpdateSessionSurface(_) => {
                match thread.status {
                    ThreadStatus::Closed => Err(closed()),
                    _ => Ok(()),
                }
            }
            // Abort can address any matching target, but a suspended Run or standalone
            // operation cannot receive new user input.
            RuntimeCommand::Abort(_) => Ok(()),
            RuntimeCommand::Steer(_) | RuntimeCommand::FollowUp(_) => {
                if thread.active_run.is_some() {
                    Ok(())
                } else {
                    Err(invalid_state(thread.status))
                }
            }
            RuntimeCommand::ResolveApproval(cmd) => self.validate_resolve_approval(thread, cmd),
            RuntimeCommand::CloseThread(_) => match thread.status {
                ThreadStatus::Closed => Err(closed()),
                _ => Ok(()),
            },
            RuntimeCommand::Compact(_) => {
                if self.pending_commands.iter().any(conflicts_with_buffered) {
                    return Err(CoreError::ThreadBusy {
                        thread_id: tid.clone(),
                        status: ThreadStatus::Compacting,
                    });
                }
                match thread.status {
                    ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {
                        let plan = plan_compaction(
                            &thread.transcript,
                            thread.leaf_id,
                            thread.system_prompt.as_ref(),
                            self.config.compaction_policy.keep_recent_messages,
                        )?;
                        if plan.is_none() {
                            return Err(invalid_state(thread.status));
                        }
                        Ok(())
                    }
                    ThreadStatus::Closed => Err(closed()),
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

        Err(self.resolve_approval_rejection_error(thread, cmd))
    }

    /// Explains why `cmd` does not address a currently pending approval on `thread`.
    pub(super) fn resolve_approval_rejection_error(
        &self,
        thread: &ThreadState,
        cmd: &ResolveApprovalCommand,
    ) -> CoreError {
        if let Some(rec) = self.issued_ops.get(&cmd.operation_id)
            && rec.kind == OperationKind::RequestApproval
            && rec.thread_id == thread.thread_id
        {
            match rec.status {
                IssuedOpStatus::TimedOut => {
                    return CoreError::ApprovalExpired {
                        thread_id: thread.thread_id.clone(),
                        operation_id: cmd.operation_id,
                        deadline: rec.approval_deadline.unwrap_or(self.last_logical_time),
                        logical_time: self.last_logical_time,
                    };
                }
                IssuedOpStatus::Completed => {
                    return CoreError::ApprovalAlreadyResolved {
                        thread_id: thread.thread_id.clone(),
                        operation_id: cmd.operation_id,
                    };
                }
                IssuedOpStatus::Cancelled | IssuedOpStatus::Active => {}
            }
        }

        if thread.has_pending_approval() {
            CoreError::ApprovalNotFound {
                thread_id: thread.thread_id.clone(),
                operation_id: cmd.operation_id,
            }
        } else {
            CoreError::InvalidStateForCommand {
                thread_id: thread.thread_id.clone(),
                status: thread.status,
                command: "resolve_approval".to_string(),
            }
        }
    }

    /// Applies one buffered command and records exactly one [`CommandOutcome`] for it.
    pub(super) fn apply_command(
        &mut self,
        command: RuntimeCommand,
        now: LogicalTime,
        finalize: Option<&str>,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) {
        let command_id = command.command_id().clone();
        let thread_id = command.thread_id().clone();
        let compaction_queued_prompt = if let RuntimeCommand::Prompt(prompt) = &command {
            self.compaction_accepted_prompts.remove(&prompt.command_id)
        } else {
            false
        };

        // Re-validate against the post-preemption state of this step. Two commands decide for
        // themselves inside their handler instead: a Prompt accepted while the thread was
        // Compacting must stay admitted even when a same-step Compaction result already
        // resumed the thread's Run into `Running`, and a ResolveApproval preempted by a
        // same-step expiry or Abort reports its own `ApprovalResolutionRejected` diagnostic.
        let decides_itself = matches!(
            command,
            RuntimeCommand::Prompt(_) | RuntimeCommand::ResolveApproval(_)
        );
        let rejection = match self.threads.get(&thread_id) {
            None => Some(CoreError::ThreadNotFound {
                thread_id: thread_id.clone(),
            }),
            Some(_) if decides_itself => None,
            Some(thread) => self.validate_command_admission(thread, &command).err(),
        };

        let error = match rejection {
            Some(error) => Some(error),
            None => match command {
                RuntimeCommand::Prompt(cmd) => {
                    // A Prompt accepted while Compacting stays a queued input if a same-step
                    // compaction completion made the thread idle again during finalization.
                    if let Some(reason) = finalize
                        && compaction_queued_prompt
                        && !self
                            .compaction_terminal_this_tick
                            .contains_key(&cmd.thread_id)
                        && self
                            .threads
                            .get(&cmd.thread_id)
                            .is_some_and(|thread| thread.status != ThreadStatus::Compacting)
                    {
                        self.settle_unstarted_prompt(
                            &cmd.thread_id,
                            cmd.command_id,
                            RunOutcome::Aborted {
                                reason: Some(reason.to_string()),
                                side_effect_status: SideEffectStatus::None,
                            },
                            now,
                            output,
                        );
                        Ok(())
                    } else {
                        self.handle_prompt(cmd, now, output)
                    }
                    .err()
                }
                RuntimeCommand::BackgroundNotice(cmd) => {
                    self.handle_background_notice(cmd, now, output).err()
                }
                // After generic re-validation, a continuation must create a Run or reject,
                // never take handle_prompt's queue or unstarted-settlement paths.
                RuntimeCommand::ContinueRun(cmd) => self
                    .start_prompt_run(
                        PromptCommand::text(cmd.command_id, cmd.thread_id, cmd.text),
                        Some(cmd.predecessor_run_id),
                        now,
                        output,
                    )
                    .err(),
                RuntimeCommand::Steer(cmd) => self.handle_steer(cmd, now, output).err(),
                RuntimeCommand::FollowUp(cmd) => self.handle_follow_up(cmd, now, output).err(),
                RuntimeCommand::SetSystemPrompt(cmd) => {
                    self.handle_set_system_prompt(cmd, now, output).err()
                }
                RuntimeCommand::UpdateSessionSurface(cmd) => {
                    self.handle_update_session_surface(cmd, now, output).err()
                }
                RuntimeCommand::Abort(cmd) => self.handle_abort(cmd, now, proofs, output).err(),
                RuntimeCommand::CloseThread(cmd) => {
                    self.handle_close_thread(cmd, now, proofs, output).err()
                }
                RuntimeCommand::ResolveApproval(cmd) => {
                    self.handle_resolve_approval(cmd, now, proofs, output).err()
                }
                RuntimeCommand::Wait(cmd) => self.handle_wait_command(cmd, now, output).err(),
                // Finalization must not start new compaction work.
                RuntimeCommand::Compact(_) if finalize.is_some() => Some(CoreError::Finalizing {
                    command: "compact".to_string(),
                }),
                RuntimeCommand::Compact(cmd) => self.handle_compact(cmd, now, output).err(),
            },
        };

        output.command_outcomes.push(match error {
            None => CommandOutcome::Admitted {
                command_id,
                thread_id,
            },
            Some(error) => CommandOutcome::Rejected { command_id, error },
        });
    }
}
