use super::*;

impl Runtime {
    pub(super) fn thread_depth(&self, thread_id: &ThreadId) -> usize {
        self.threads.get(thread_id).map_or(0, |t| t.depth as usize)
    }

    pub(super) fn live_child_count(&self, parent_id: &ThreadId) -> usize {
        self.threads
            .values()
            .filter(|t| {
                t.parent_thread_id.as_ref() == Some(parent_id) && t.status != ThreadStatus::Closed
            })
            .count()
    }

    pub(super) fn alloc_unique_child_thread_id(&mut self, parent: &ThreadId) -> ThreadId {
        loop {
            let candidate = self.counters.alloc_child_thread_id(parent);
            if !self.known_thread_ids.contains(&candidate) {
                return candidate;
            }
        }
    }

    pub(super) fn is_descendant_of(&self, target: &ThreadId, ancestor: &ThreadId) -> bool {
        if target == ancestor {
            return false;
        }
        let mut cursor = self
            .threads
            .get(target)
            .and_then(|t| t.parent_thread_id.as_ref());
        while let Some(parent) = cursor {
            if parent == ancestor {
                return true;
            }
            cursor = self
                .threads
                .get(parent)
                .and_then(|t| t.parent_thread_id.as_ref());
        }
        false
    }

    pub(super) fn validate_and_dedup_wait_targets(
        &self,
        waiter_id: &ThreadId,
        targets: &[ThreadId],
    ) -> Result<Vec<ThreadId>, CoreError> {
        if targets.is_empty() {
            return Err(CoreError::EmptyWaitTargets {
                thread_id: waiter_id.clone(),
            });
        }
        let mut seen = BTreeSet::new();
        let mut deduped = Vec::with_capacity(targets.len());
        for target in targets {
            if !self.threads.contains_key(target) {
                return Err(CoreError::ThreadNotFound {
                    thread_id: target.clone(),
                });
            }
            if !self.is_descendant_of(target, waiter_id) {
                return Err(CoreError::NonDescendantWaitTarget {
                    thread_id: waiter_id.clone(),
                    target_thread_id: target.clone(),
                });
            }
            if seen.insert(target.clone()) {
                deduped.push(target.clone());
            }
        }
        Ok(deduped)
    }

    pub(super) fn is_wait_satisfied(&self, targets: &[ThreadId], mode: WaitMode) -> bool {
        match mode {
            WaitMode::Any => targets.iter().any(|tid| {
                self.threads
                    .get(tid)
                    .is_some_and(|t| is_wakeable_for_wait(t.status))
            }),
            WaitMode::All => targets.iter().all(|tid| {
                self.threads
                    .get(tid)
                    .is_some_and(|t| is_wakeable_for_wait(t.status))
            }),
        }
    }

    pub(super) fn build_wait_result(
        &self,
        wait: &ActiveWait,
        status: WaitOutcomeStatus,
    ) -> WaitResult {
        self.build_wait_result_from_targets(&wait.targets, wait.mode, status)
    }

    pub(super) fn build_wait_result_from_targets(
        &self,
        targets: &[ThreadId],
        mode: WaitMode,
        status: WaitOutcomeStatus,
    ) -> WaitResult {
        let mut completed_targets = Vec::new();
        let mut snapshots = Vec::with_capacity(targets.len());

        for tid in targets {
            if let Some(t) = self.threads.get(tid) {
                let ready = is_wakeable_for_wait(t.status);
                if ready {
                    completed_targets.push(tid.clone());
                }
                let final_text = if t.last_run_outcome.is_some() {
                    extract_final_assistant_text(&t.transcript, t.last_run_id)
                } else {
                    None
                };
                snapshots.push(WaitTargetSnapshot {
                    thread_id: tid.clone(),
                    status: t.status,
                    ready,
                    last_run_outcome: t.last_run_outcome.clone(),
                    final_text,
                    leaf_id: t.leaf_id,
                });
            } else {
                completed_targets.push(tid.clone());
                snapshots.push(WaitTargetSnapshot {
                    thread_id: tid.clone(),
                    status: ThreadStatus::Closed,
                    ready: true,
                    last_run_outcome: None,
                    final_text: None,
                    leaf_id: None,
                });
            }
        }

        WaitResult {
            mode,
            status,
            timed_out: status == WaitOutcomeStatus::TimedOut,
            targets: targets.to_vec(),
            completed_targets,
            snapshots,
        }
    }

    pub(super) fn emit_aborted_wait_event(
        &self,
        waiter_id: &ThreadId,
        wait: &ActiveWait,
        status: WaitOutcomeStatus,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let result = self.build_wait_result(wait, status);
        let (command_id, run_id, step_id, call_id) = match &wait.source {
            WaitSource::ToolCall {
                call_id,
                run_id,
                step_id,
                trigger_command_id,
                ..
            } => (
                Some(trigger_command_id.clone()),
                Some(*run_id),
                Some(*step_id),
                Some(call_id.clone()),
            ),
            WaitSource::Command { command_id } => (Some(command_id.clone()), None, None, None),
        };
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: waiter_id.clone(),
            command_id,
            run_id,
            step_id,
            payload: RuntimeEventPayload::WaitCompleted { call_id, result },
        });
    }

    pub(super) fn handle_wait_command(
        &mut self,
        cmd: WaitCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let can_wait = self.threads.get(&cmd.thread_id).is_some_and(|t| {
            matches!(
                t.status,
                ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
            )
        });
        if !can_wait {
            let status = self
                .threads
                .get(&cmd.thread_id)
                .map_or(ThreadStatus::Closed, |t| t.status);
            return Err(CoreError::ThreadBusy {
                thread_id: cmd.thread_id,
                status,
            });
        }
        let deduped_targets = self.validate_and_dedup_wait_targets(&cmd.thread_id, &cmd.targets)?;

        let deadline = cmd
            .timeout_ms
            .or(self.config.default_wait_timeout_ms)
            .map(|ms| now.saturating_add_millis(ms));

        if self.is_wait_satisfied(&deduped_targets, cmd.mode) {
            let result = self.build_wait_result_from_targets(
                &deduped_targets,
                cmd.mode,
                WaitOutcomeStatus::Completed,
            );
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: cmd.thread_id,
                command_id: Some(cmd.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::WaitCompleted {
                    call_id: None,
                    result,
                },
            });
            return Ok(());
        }

        if deadline.is_some_and(|dl| now.is_due(dl)) {
            let result = self.build_wait_result_from_targets(
                &deduped_targets,
                cmd.mode,
                WaitOutcomeStatus::TimedOut,
            );
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: cmd.thread_id,
                command_id: Some(cmd.command_id),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::WaitCompleted {
                    call_id: None,
                    result,
                },
            });
            return Ok(());
        }

        if let Some(thread) = self.threads.get_mut(&cmd.thread_id) {
            thread.status = ThreadStatus::WaitingAgents;
            thread.active_wait = Some(ActiveWait {
                source: WaitSource::Command {
                    command_id: cmd.command_id.clone(),
                },
                targets: deduped_targets.clone(),
                mode: cmd.mode,
                deadline,
            });
        }
        // The thread entered WaitingAgents; only a Transient event announces it.
        self.unobserved_mutation = true;
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Transient,
            thread_id: cmd.thread_id,
            command_id: Some(cmd.command_id),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::WaitStarted {
                call_id: None,
                mode: cmd.mode,
                targets: deduped_targets,
                deadline,
            },
        });
        Ok(())
    }

    pub(super) fn settle_active_wait(
        &mut self,
        waiter_id: &ThreadId,
        status: WaitOutcomeStatus,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(wait) = self
            .threads
            .get_mut(waiter_id)
            .and_then(|t| t.active_wait.take())
        else {
            return;
        };
        let result = self.build_wait_result(&wait, status);
        match wait.source {
            WaitSource::Command { command_id } => {
                if let Some(thread) = self.threads.get_mut(waiter_id)
                    && thread.status == ThreadStatus::WaitingAgents
                {
                    thread.status = ThreadStatus::Idle;
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: waiter_id.clone(),
                    command_id: Some(command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::WaitCompleted {
                        call_id: None,
                        result,
                    },
                });
                self.on_thread_became_wakeable(waiter_id, None, now, output);
            }
            WaitSource::ToolCall {
                call_index,
                call_id,
                run_id,
                step_id,
                trigger_command_id,
            } => {
                let result_json = serde_json::to_value(&result).unwrap_or(Value::Null);
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: waiter_id.clone(),
                    command_id: Some(trigger_command_id.clone()),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::WaitCompleted {
                        call_id: Some(call_id),
                        result,
                    },
                });

                let wake_info = {
                    let Some(thread) = self.threads.get_mut(waiter_id) else {
                        return;
                    };
                    let is_sub = thread.parent_thread_id.is_some();
                    let completion_ev = thread
                        .active_run
                        .as_mut()
                        .and_then(|r| r.tool_batch.as_mut())
                        .and_then(|b| {
                            b.complete_collab_ok(call_index, result_json, SideEffectStatus::None)
                        });
                    let wake_for_slot =
                        thread.status == ThreadStatus::WaitingAgents && thread.active_run.is_some();
                    if wake_for_slot {
                        thread.status = ThreadStatus::Running;
                        if let Some(run) = thread.active_run.as_mut() {
                            run.phase = RunPhase::AwaitingSlot;
                            run.holds_slot = false;
                            run.run_timeout.pause(now);
                        }
                    }
                    (completion_ev, wake_for_slot, is_sub)
                };

                if let Some(ev_payload) = wake_info.0 {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: waiter_id.clone(),
                        command_id: Some(trigger_command_id),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload: ev_payload,
                    });
                }
                if wake_info.1 {
                    self.enqueue_slot_waiter(waiter_id.clone(), wake_info.2);
                }
            }
        }
    }

    pub(super) fn on_thread_became_wakeable(
        &mut self,
        child_id: &ThreadId,
        completed_run: Option<(RunId, RunOutcome)>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some((child_status, parent_opt, suppress_notify, final_text)) =
            self.threads.get(child_id).map(|t| {
                let text = if let Some((run_id, _)) = &completed_run {
                    extract_final_assistant_text(&t.transcript, Some(*run_id))
                } else {
                    None
                };
                (
                    t.status,
                    t.parent_thread_id.clone(),
                    t.suppress_parent_notify,
                    text,
                )
            })
        else {
            return;
        };

        if !is_wakeable_for_wait(child_status) {
            return;
        }

        // Check whether direct parent is currently watching this child in WaitingAgents
        // BEFORE settling waiters (so direct parent does not also get a redundant background notice).
        let direct_parent_watching = parent_opt.as_ref().is_some_and(|parent_id| {
            self.threads.get(parent_id).is_some_and(|p| {
                p.status == ThreadStatus::WaitingAgents
                    && p.active_wait
                        .as_ref()
                        .is_some_and(|w| w.targets.iter().any(|target| target == child_id))
            })
        });

        // Wake all WaitingAgents waiters whose wait condition is now satisfied (in deterministic ThreadId order).
        let satisfied_waiters: Vec<ThreadId> = self
            .threads
            .iter()
            .filter_map(|(tid, t)| {
                if t.status == ThreadStatus::WaitingAgents
                    && let Some(wait) = &t.active_wait
                    && wait.targets.iter().any(|target| target == child_id)
                    && self.is_wait_satisfied(&wait.targets, wait.mode)
                {
                    Some(tid.clone())
                } else {
                    None
                }
            })
            .collect();

        for waiter_id in satisfied_waiters {
            self.settle_active_wait(&waiter_id, WaitOutcomeStatus::Completed, now, output);
        }

        // Deliver background `subagent_completed` notice to direct parent when a child Run completes
        // outside an active parent wait covering that child (e.g., after wait_timeout or unawaited spawn).
        if let Some((child_run_id, outcome)) = completed_run
            && let Some(parent_id) = parent_opt
            && !suppress_notify
            && !direct_parent_watching
        {
            let parent_can_receive = self
                .threads
                .get(&parent_id)
                .is_some_and(|p| p.status != ThreadStatus::Closed);
            if parent_can_receive {
                let notice = ChildNotice {
                    child_thread_id: child_id.clone(),
                    child_status,
                    run_id: Some(child_run_id),
                    outcome: Some(outcome.clone()),
                    final_text: final_text.clone(),
                    completed_at: now,
                };
                if let Some(parent) = self.threads.get_mut(&parent_id) {
                    parent.pending_child_notices.push_back(notice);
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: parent_id,
                    command_id: None,
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::SubagentCompleted {
                        child_thread_id: child_id.clone(),
                        child_status,
                        child_run_id: Some(child_run_id),
                        outcome: Some(outcome),
                        final_text,
                    },
                });
            }
        }
    }

    /// Appends every queued child-completion notice of `thread_id` as a `User` notification
    /// message, in arrival order, and returns their entry ids.
    pub(super) fn drain_child_notices_to_transcript(
        &mut self,
        thread_id: &ThreadId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> Vec<EntryId> {
        let notices: Vec<ChildNotice> = self
            .threads
            .get_mut(thread_id)
            .map(|t| t.pending_child_notices.drain(..).collect())
            .unwrap_or_default();
        let mut entry_ids = Vec::with_capacity(notices.len());
        for notice in notices {
            if let Some(entry_id) = self.append_entry(
                thread_id,
                run_id,
                step_id,
                TranscriptEntryKind::Message {
                    message: notice.to_canonical_message(),
                },
                now,
                output,
            ) {
                entry_ids.push(entry_id);
            }
        }
        entry_ids
    }
}
