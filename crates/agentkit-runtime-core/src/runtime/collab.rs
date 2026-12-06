use super::*;

impl Runtime {
    pub(super) fn thread_depth(&self, thread_id: &ThreadId) -> usize {
        let mut depth = 0usize;
        let mut cursor = self
            .threads
            .get(thread_id)
            .and_then(|t| t.parent_thread_id.as_ref());
        while let Some(parent) = cursor {
            depth += 1;
            cursor = self
                .threads
                .get(parent)
                .and_then(|t| t.parent_thread_id.as_ref());
        }
        depth
    }

    pub(super) fn live_child_count(&self, parent_id: &ThreadId) -> usize {
        self.threads
            .values()
            .filter(|t| {
                t.parent_thread_id.as_ref() == Some(parent_id)
                    && !matches!(
                        t.status,
                        ThreadStatus::Closed | ThreadStatus::OrphanCleanupPending
                    )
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
    ) {
        let can_wait = self.threads.get(&cmd.thread_id).is_some_and(|t| {
            matches!(
                t.status,
                ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored
            )
        });
        if !can_wait {
            return;
        }
        let Ok(deduped_targets) =
            self.validate_and_dedup_wait_targets(&cmd.thread_id, &cmd.targets)
        else {
            return;
        };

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
            return;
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
            return;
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
        self.mark_thread_snapshot_dirty(&cmd.thread_id);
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
                self.mark_thread_snapshot_dirty(waiter_id);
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
            let parent_can_receive = self.threads.get(&parent_id).is_some_and(|p| {
                !matches!(
                    p.status,
                    ThreadStatus::Closing
                        | ThreadStatus::Closed
                        | ThreadStatus::OrphanCleanupPending
                )
            });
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

    pub(super) fn drain_child_notices_to_transcript(
        &mut self,
        thread_id: &ThreadId,
        run_id: Option<RunId>,
        step_id: Option<StepId>,
        now: LogicalTime,
    ) -> Vec<EntryId> {
        let notices: Vec<ChildNotice> = self
            .threads
            .get_mut(thread_id)
            .map(|t| t.pending_child_notices.drain(..).collect())
            .unwrap_or_default();
        if notices.is_empty() {
            return Vec::new();
        }
        let mut entry_ids = Vec::with_capacity(notices.len());
        for notice in notices {
            let entry_id = self.counters.alloc_entry_id();
            if let Some(thread) = self.threads.get_mut(thread_id) {
                let parent_entry_id = thread.leaf_id;
                thread.transcript.push(TranscriptEntry {
                    entry_id,
                    parent_entry_id,
                    logical_time: now,
                    run_id,
                    step_id,
                    kind: TranscriptEntryKind::Message {
                        message: notice.to_canonical_message(),
                    },
                });
                thread.leaf_id = Some(entry_id);
            }
            entry_ids.push(entry_id);
        }
        entry_ids
    }

    pub(super) fn handle_create_or_fork_thread_result(
        &mut self,
        child_id: ThreadId,
        operation_id: OperationId,
        outcome: Result<(), OperationError>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        // Check OrphanCleanupPending first: parent (or child itself) closed while CreateThread or
        // ForkThread was still in flight. Any same-tick or cross-tick success MUST emit DeleteThread;
        // any failure settles directly to Closed without DeleteThread.
        let matches_orphan_create = self.threads.get(&child_id).is_some_and(|t| {
            t.status == ThreadStatus::OrphanCleanupPending
                && matches!(
                    t.orphan_cleanup.as_ref(),
                    Some(OrphanCleanupPhase::AwaitingCreateCompletion { create_op_id })
                        if *create_op_id == operation_id
                )
        });
        if matches_orphan_create {
            match outcome {
                Ok(()) => {
                    if self.owner_fenced {
                        self.settle_orphan_closed(&child_id, now, output);
                    } else {
                        self.emit_orphan_delete_thread(&child_id, 0, output);
                    }
                }
                Err(error) => {
                    if matches!(
                        error.kind,
                        OperationErrorKind::Storage {
                            failure_kind: StorageFailureKind::StaleOwnerEpoch
                        }
                    ) {
                        self.enter_owner_fenced(child_id, error.message, now, output);
                        return;
                    }
                    self.settle_orphan_closed(&child_id, now, output);
                }
            }
            return;
        }

        let pc_opt = self.threads.get_mut(&child_id).and_then(|t| {
            if t.status == ThreadStatus::PendingCreate
                && t.pending_create
                    .as_ref()
                    .is_some_and(|pc| pc.operation_id == operation_id)
            {
                t.pending_create.take()
            } else {
                None
            }
        });

        let Some(pc) = pc_opt else {
            return;
        };

        match outcome {
            Ok(()) => {
                let seed_leaf = pc.seed_entries.last().map(|e| e.entry_id);
                if let Some(child) = self.threads.get_mut(&child_id) {
                    child.transcript = pc.seed_entries;
                    child.leaf_id = seed_leaf;
                    child.persisted_watermark = seed_leaf;
                    child.system_prompt = pc.seed_system_prompt;
                    child.loaded = true;
                    child.status = ThreadStatus::Idle;
                }

                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: child_id.clone(),
                    command_id: None,
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadSpawned {
                        parent_thread_id: pc.parent_thread_id.clone(),
                        child_thread_id: child_id.clone(),
                        mode: pc.spawn_mode,
                        persistence_mode: PersistenceMode::Durable,
                    },
                });

                // Start opening_task (or queued Prompt admitted during PendingCreate), else stay Idle.
                if let Some(task_text) = pc.opening_task {
                    let cmd = PromptCommand::text(
                        CommandId::new(format!(
                            "spawn:{}:{}",
                            pc.parent_thread_id, pc.parent_call_id
                        )),
                        child_id.clone(),
                        task_text,
                    );
                    self.start_prompt_run(cmd, now, output);
                } else if let Some(queued_prompt) = pc.queued_prompt {
                    self.start_prompt_run(queued_prompt, now, output);
                } else {
                    self.on_thread_became_wakeable(&child_id, None, now, output);
                }

                let (child_status, child_run_id) = self
                    .threads
                    .get(&child_id)
                    .map(|t| (t.status, t.active_run.as_ref().map(|r| r.run_id)))
                    .unwrap_or((ThreadStatus::Idle, None));

                let tool_payload = json!({
                    "thread_id": child_id.as_str(),
                    "parent_thread_id": pc.parent_thread_id.as_str(),
                    "mode": pc.spawn_mode,
                    "persistence_mode": PersistenceMode::Durable,
                    "status": child_status,
                    "run_id": child_run_id.map(|r| r.0),
                });

                let parent_ev = self.threads.get_mut(&pc.parent_thread_id).and_then(|p| {
                    let run = p.active_run.as_mut()?;
                    if run.run_id != pc.parent_run_id || run.step_id != pc.parent_step_id {
                        return None;
                    }
                    let trigger_cmd = run.trigger_command_id.clone();
                    let ev = run
                        .tool_batch
                        .as_mut()?
                        .complete_pending_child_create(operation_id, Ok(tool_payload))?;
                    Some((trigger_cmd, run.run_id, run.step_id, ev))
                });
                if let Some((trigger_cmd, run_id, step_id, payload)) = parent_ev {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: pc.parent_thread_id,
                        command_id: Some(trigger_cmd),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload,
                    });
                }
            }
            Err(error) => {
                if matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::StaleOwnerEpoch
                    }
                ) {
                    self.enter_owner_fenced(child_id, error.message, now, output);
                    return;
                }

                if let Some(child) = self.threads.get_mut(&child_id) {
                    child.status = ThreadStatus::Closed;
                    child.loaded = true;
                    child.create_failure_error = Some(error.clone());
                }
                if let Some(queued_prompt) = pc.queued_prompt {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: child_id.clone(),
                        command_id: Some(queued_prompt.command_id),
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Failed {
                                error: error.clone(),
                            },
                        },
                    });
                }

                let parent_ev = self.threads.get_mut(&pc.parent_thread_id).and_then(|p| {
                    let run = p.active_run.as_mut()?;
                    if run.run_id != pc.parent_run_id || run.step_id != pc.parent_step_id {
                        return None;
                    }
                    let trigger_cmd = run.trigger_command_id.clone();
                    let ev = run.tool_batch.as_mut()?.complete_pending_child_create(
                        operation_id,
                        Err((error.code, error.message, error.side_effect_status)),
                    )?;
                    Some((trigger_cmd, run.run_id, run.step_id, ev))
                });
                if let Some((trigger_cmd, run_id, step_id, payload)) = parent_ev {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: pc.parent_thread_id,
                        command_id: Some(trigger_cmd),
                        run_id: Some(run_id),
                        step_id: Some(step_id),
                        payload,
                    });
                }
                self.on_thread_became_wakeable(&child_id, None, now, output);
            }
        }
    }

    pub(super) fn execute_collab_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        output: &mut StepOutput,
    ) -> CollabActionProgress {
        match action.kind {
            BuiltInCollabKind::SpawnAgent => self.execute_spawn_agent_action(ctx, action, output),
            BuiltInCollabKind::WaitAgents => self.execute_wait_agents_action(ctx, action, output),
            BuiltInCollabKind::CloseAgent => self.execute_close_agent_action(ctx, action, output),
        }
    }

    fn execute_close_agent_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        output: &mut StepOutput,
    ) -> CollabActionProgress {
        let caller_id = ctx.thread_id;
        let args: CloseAgentArgs = match serde_json::from_value(action.canonical_arguments) {
            Ok(a) => a,
            Err(err) => {
                self.finish_collab_tool_err(
                    ctx,
                    action.call_index,
                    "malformed_arguments",
                    format!("invalid close_agent arguments: {err}"),
                    SideEffectStatus::None,
                    output,
                );
                return CollabActionProgress::ReAdvance { spawned_run: false };
            }
        };

        let Some(target_status) = self.threads.get(&args.thread_id).map(|t| t.status) else {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "thread_not_found",
                format!("thread not found: {}", args.thread_id),
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        };

        if !self.is_descendant_of(&args.thread_id, caller_id) {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "non_descendant_close_target",
                format!(
                    "close target {} is not a descendant of thread {}",
                    args.thread_id, caller_id
                ),
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        if matches!(
            target_status,
            ThreadStatus::Closing | ThreadStatus::Closed | ThreadStatus::OrphanCleanupPending
        ) {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "thread_closed",
                format!(
                    "thread {} is already closed or closing ({:?})",
                    args.thread_id, target_status
                ),
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        let (affected_ids, released_slot) = self.close_subtree_parent_before_child(
            &args.thread_id,
            Some(ctx.trigger_cmd.clone()),
            args.reason,
            ctx.now,
            output,
        );
        let post_status = self
            .threads
            .get(&args.thread_id)
            .map(|t| t.status)
            .unwrap_or(ThreadStatus::Closed);

        let tool_payload = json!({
            "thread_id": args.thread_id.as_str(),
            "status": post_status,
            "affected_thread_ids": affected_ids
                .iter()
                .map(|id| id.as_str())
                .collect::<Vec<_>>(),
        });
        self.finish_collab_tool_ok(
            ctx,
            action.call_index,
            tool_payload,
            SideEffectStatus::Committed,
            output,
        );
        CollabActionProgress::ReAdvance {
            spawned_run: released_slot,
        }
    }

    fn execute_spawn_agent_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        output: &mut StepOutput,
    ) -> CollabActionProgress {
        let parent_id = ctx.thread_id;
        let args: SpawnAgentArgs = match serde_json::from_value(action.canonical_arguments.clone())
        {
            Ok(a) => a,
            Err(err) => {
                self.finish_collab_tool_err(
                    ctx,
                    action.call_index,
                    "malformed_arguments",
                    format!("invalid spawn_agent arguments: {err}"),
                    SideEffectStatus::None,
                    output,
                );
                return CollabActionProgress::ReAdvance { spawned_run: false };
            }
        };

        // Core quota guards: max_depth and max_children_per_parent.
        let child_depth = self.thread_depth(parent_id) + 1;
        if child_depth > self.config.max_depth {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "max_depth_exceeded",
                format!(
                    "spawn depth {child_depth} exceeds max_depth ({})",
                    self.config.max_depth
                ),
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        let live_children = self.live_child_count(parent_id);
        if live_children >= self.config.max_children_per_parent {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "max_children_exceeded",
                format!(
                    "parent {parent_id} already has {live_children} active children (max_children_per_parent = {})",
                    self.config.max_children_per_parent
                ),
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        // Optional human approval gate for spawn_agent (routes cleanly through WaitingApproval + ResolveApproval).
        if self.config.require_approval_for_spawn && !action.already_approved {
            let timeout_ms = self
                .config
                .default_approval_timeout_ms
                .unwrap_or(DEFAULT_APPROVAL_TIMEOUT_MS);
            let spec = FrozenApprovalSpec {
                canonical_arguments: action.canonical_arguments,
                args_hash: action.args_hash,
                target_scope: Some(format!("spawn:{parent_id}")),
                policy_version: SPAWN_APPROVAL_POLICY_VERSION.to_string(),
                approval_deadline: ctx.now.saturating_add_millis(timeout_ms),
                on_reject: ApprovalRejectionAction::ReturnToModel,
                metadata: BTreeMap::new(),
            };
            if let Some(batch) = self
                .threads
                .get_mut(parent_id)
                .and_then(|t| t.active_run.as_mut())
                .and_then(|r| r.tool_batch.as_mut())
            {
                batch.request_collab_approval(action.call_index, spec);
            }
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        let Some((
            parent_persistence,
            parent_system_prompt,
            parent_persisted_wm,
            parent_leaf_id,
            fork_seed_base,
        )) = self.threads.get(parent_id).map(|p| {
            let assistant_entry_id = p
                .active_run
                .as_ref()
                .and_then(|r| r.tool_batch.as_ref())
                .and_then(|b| b.assistant_entry_id);
            let seed = if args.mode == SpawnMode::Fork {
                extract_safe_fork_seed(&p.transcript, assistant_entry_id)
            } else {
                Vec::new()
            };
            (
                p.persistence_mode,
                p.system_prompt.clone(),
                p.persisted_watermark,
                p.leaf_id,
                seed,
            )
        })
        else {
            return CollabActionProgress::Suspended {
                released_slot: false,
            };
        };

        let child_persistence = args.persistence_mode.unwrap_or(parent_persistence);

        // If Durable Fork from a Durable parent, ensure the parent exists in Store up to the fork
        // seed watermark before emitting Operation::ForkThread so Store::fork_thread never races
        // with the parent's initial CommitBatch.
        if child_persistence == PersistenceMode::Durable
            && args.mode == SpawnMode::Fork
            && parent_persistence == PersistenceMode::Durable
        {
            let required_wm = fork_seed_base.last().map(|e| e.entry_id).or(parent_leaf_id);
            let wal_ready = match (parent_persisted_wm, required_wm) {
                (Some(wm), Some(req)) => wm >= req,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => true,
            };
            if !wal_ready && let Some(req_wm) = required_wm {
                if let Some(thread) = self.threads.get_mut(parent_id)
                    && let Some(run) = thread.active_run.as_mut()
                {
                    run.phase = RunPhase::AwaitingWal;
                    if let Some(batch) = run.tool_batch.as_mut() {
                        batch.set_collab_awaiting_wal_for_fork(
                            action.call_index,
                            req_wm,
                            action.canonical_arguments,
                            action.args_hash,
                            action.already_approved,
                        );
                    }
                }
                return CollabActionProgress::Suspended {
                    released_slot: false,
                };
            }
        }

        let mut seed_entries = fork_seed_base;
        let child_system_prompt = match args.system_prompt {
            Some(sp_text) => {
                let next_ver = if args.mode == SpawnMode::Fork {
                    parent_system_prompt.as_ref().map_or(1, |sp| sp.version + 1)
                } else {
                    1
                };
                let sp = SystemPrompt::with_version(sp_text, next_ver);
                let sp_entry_id = self.counters.alloc_entry_id();
                let sp_parent = seed_entries.last().map(|e| e.entry_id);
                seed_entries.push(TranscriptEntry {
                    entry_id: sp_entry_id,
                    parent_entry_id: sp_parent,
                    logical_time: ctx.now,
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::SystemPrompt {
                        system_prompt: sp.clone(),
                    },
                });
                Some(sp)
            }
            None => {
                if args.mode == SpawnMode::Fork {
                    parent_system_prompt
                } else {
                    self.config.default_system_prompt.clone()
                }
            }
        };

        let child_id = self.alloc_unique_child_thread_id(parent_id);
        let suppress_notify = args
            .suppress_parent_notify
            .unwrap_or(self.config.suppress_parent_notify);

        match child_persistence {
            PersistenceMode::Ephemeral => {
                let seed_leaf = seed_entries.last().map(|e| e.entry_id);
                self.known_thread_ids.insert(child_id.clone());
                self.threads.insert(
                    child_id.clone(),
                    ThreadState {
                        thread_id: child_id.clone(),
                        parent_thread_id: Some(parent_id.clone()),
                        persistence_mode: PersistenceMode::Ephemeral,
                        status: ThreadStatus::Idle,
                        system_prompt: child_system_prompt,
                        transcript: seed_entries,
                        leaf_id: seed_leaf,
                        persisted_watermark: None,
                        loaded: true,
                        active_load_op_id: None,
                        pending_load_prompt: None,
                        pending_create: None,
                        orphan_cleanup: None,
                        closing_deadline: None,
                        create_failure_error: None,
                        active_wait: None,
                        pending_child_notices: VecDeque::new(),
                        suppress_parent_notify: suppress_notify,
                        last_run_id: None,
                        last_run_outcome: None,
                        active_run: None,
                        active_compaction: None,
                        queued_prompts: VecDeque::new(),
                    },
                );

                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: ctx.now,
                    durability: DurabilityClass::Durable,
                    thread_id: child_id.clone(),
                    command_id: Some(ctx.trigger_cmd.clone()),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadSpawned {
                        parent_thread_id: parent_id.clone(),
                        child_thread_id: child_id.clone(),
                        mode: args.mode,
                        persistence_mode: PersistenceMode::Ephemeral,
                    },
                });

                let spawned_run = if let Some(task_text) = args.task {
                    let cmd = PromptCommand::text(
                        CommandId::new(format!("spawn:{parent_id}:{}", action.call_id)),
                        child_id.clone(),
                        task_text,
                    );
                    self.start_prompt_run(cmd, ctx.now, output);
                    true
                } else {
                    false
                };

                let (child_status, child_run_id) = self
                    .threads
                    .get(&child_id)
                    .map(|t| (t.status, t.active_run.as_ref().map(|r| r.run_id)))
                    .unwrap_or((ThreadStatus::Idle, None));

                let tool_payload = json!({
                    "thread_id": child_id.as_str(),
                    "parent_thread_id": parent_id.as_str(),
                    "mode": args.mode,
                    "persistence_mode": PersistenceMode::Ephemeral,
                    "status": child_status,
                    "run_id": child_run_id.map(|r| r.0),
                });
                self.finish_collab_tool_ok(
                    ctx,
                    action.call_index,
                    tool_payload,
                    SideEffectStatus::Committed,
                    output,
                );
                CollabActionProgress::ReAdvance { spawned_run }
            }
            PersistenceMode::Durable => {
                let op_id = self.counters.alloc_operation_id();
                let use_fork_op =
                    args.mode == SpawnMode::Fork && parent_persistence == PersistenceMode::Durable;
                let op_kind = if use_fork_op {
                    OperationKind::ForkThread
                } else {
                    OperationKind::CreateThread
                };

                let op = if use_fork_op {
                    Operation::ForkThread(ForkThreadOperation {
                        runtime_incarnation: self.runtime_incarnation,
                        operation_id: op_id,
                        thread_id: child_id.clone(),
                        source_thread_id: parent_id.clone(),
                        parent_thread_id: Some(parent_id.clone()),
                        seed_entries: seed_entries.clone(),
                    })
                } else {
                    Operation::CreateThread(CreateThreadOperation {
                        runtime_incarnation: self.runtime_incarnation,
                        operation_id: op_id,
                        thread_id: child_id.clone(),
                        parent_thread_id: Some(parent_id.clone()),
                        initial_entries: seed_entries.clone(),
                    })
                };

                self.known_thread_ids.insert(child_id.clone());
                self.threads.insert(
                    child_id.clone(),
                    ThreadState {
                        thread_id: child_id.clone(),
                        parent_thread_id: Some(parent_id.clone()),
                        persistence_mode: PersistenceMode::Durable,
                        status: ThreadStatus::PendingCreate,
                        system_prompt: child_system_prompt.clone(),
                        transcript: Vec::new(),
                        leaf_id: None,
                        persisted_watermark: None,
                        loaded: false,
                        active_load_op_id: None,
                        pending_load_prompt: None,
                        pending_create: Some(PendingCreateState {
                            operation_id: op_id,
                            parent_thread_id: parent_id.clone(),
                            parent_run_id: ctx.run_id,
                            parent_step_id: ctx.step_id,
                            parent_call_id: action.call_id,
                            spawn_mode: args.mode,
                            seed_entries,
                            seed_system_prompt: child_system_prompt,
                            opening_task: args.task,
                            queued_prompt: None,
                        }),
                        orphan_cleanup: None,
                        closing_deadline: None,
                        create_failure_error: None,
                        active_wait: None,
                        pending_child_notices: VecDeque::new(),
                        suppress_parent_notify: suppress_notify,
                        last_run_id: None,
                        last_run_outcome: None,
                        active_run: None,
                        active_compaction: None,
                        queued_prompts: VecDeque::new(),
                    },
                );

                self.record_issued_op(
                    op_id,
                    IssuedOperationRecord::active(op_kind, child_id.clone()),
                );
                output.operations.push(op);

                if let Some(thread) = self.threads.get_mut(parent_id)
                    && let Some(run) = thread.active_run.as_mut()
                {
                    run.phase = RunPhase::AwaitTools;
                    if let Some(batch) = run.tool_batch.as_mut() {
                        batch.set_collab_pending_create(action.call_index, op_id, child_id);
                    }
                }
                CollabActionProgress::Suspended {
                    released_slot: false,
                }
            }
        }
    }

    fn execute_wait_agents_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        output: &mut StepOutput,
    ) -> CollabActionProgress {
        let waiter_id = ctx.thread_id;
        let args: WaitAgentsArgs = match serde_json::from_value(action.canonical_arguments) {
            Ok(a) => a,
            Err(err) => {
                self.finish_collab_tool_err(
                    ctx,
                    action.call_index,
                    "malformed_arguments",
                    format!("invalid wait_agents arguments: {err}"),
                    SideEffectStatus::None,
                    output,
                );
                return CollabActionProgress::ReAdvance { spawned_run: false };
            }
        };

        let deduped_targets = match self.validate_and_dedup_wait_targets(waiter_id, &args.targets) {
            Ok(t) => t,
            Err(core_err) => {
                self.finish_collab_tool_err(
                    ctx,
                    action.call_index,
                    core_err.code(),
                    core_err.to_string(),
                    SideEffectStatus::None,
                    output,
                );
                return CollabActionProgress::ReAdvance { spawned_run: false };
            }
        };

        let deadline = args
            .timeout_ms
            .or(self.config.default_wait_timeout_ms)
            .map(|ms| ctx.now.saturating_add_millis(ms));

        // Immediately return snapshot if already satisfied (e.g. never-started Idle child).
        if self.is_wait_satisfied(&deduped_targets, args.mode) {
            let result = self.build_wait_result_from_targets(
                &deduped_targets,
                args.mode,
                WaitOutcomeStatus::Completed,
            );
            let result_json = serde_json::to_value(&result).unwrap_or(Value::Null);
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: ctx.now,
                durability: DurabilityClass::Durable,
                thread_id: waiter_id.clone(),
                command_id: Some(ctx.trigger_cmd.clone()),
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                payload: RuntimeEventPayload::WaitCompleted {
                    call_id: Some(action.call_id),
                    result,
                },
            });
            self.finish_collab_tool_ok(
                ctx,
                action.call_index,
                result_json,
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        // Handle timeout_ms == Some(0) (now == deadline is immediately due).
        if deadline.is_some_and(|dl| ctx.now.is_due(dl)) {
            let result = self.build_wait_result_from_targets(
                &deduped_targets,
                args.mode,
                WaitOutcomeStatus::TimedOut,
            );
            let result_json = serde_json::to_value(&result).unwrap_or(Value::Null);
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: ctx.now,
                durability: DurabilityClass::Durable,
                thread_id: waiter_id.clone(),
                command_id: Some(ctx.trigger_cmd.clone()),
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                payload: RuntimeEventPayload::WaitCompleted {
                    call_id: Some(action.call_id),
                    result,
                },
            });
            self.finish_collab_tool_ok(
                ctx,
                action.call_index,
                result_json,
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        // Suspend parent into WaitingAgents and release concurrency slot so subagents never deadlock.
        if let Some(thread) = self.threads.get_mut(waiter_id) {
            thread.status = ThreadStatus::WaitingAgents;
            thread.active_wait = Some(ActiveWait {
                source: WaitSource::ToolCall {
                    call_index: action.call_index,
                    call_id: action.call_id.clone(),
                    run_id: ctx.run_id,
                    step_id: ctx.step_id,
                    trigger_command_id: ctx.trigger_cmd.clone(),
                },
                targets: deduped_targets.clone(),
                mode: args.mode,
                deadline,
            });
            if let Some(run) = thread.active_run.as_mut() {
                run.holds_slot = false;
                if let Some(batch) = run.tool_batch.as_mut() {
                    batch.set_collab_waiting_agents(action.call_index);
                }
            }
        }
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: ctx.now,
            durability: DurabilityClass::Transient,
            thread_id: waiter_id.clone(),
            command_id: Some(ctx.trigger_cmd.clone()),
            run_id: Some(ctx.run_id),
            step_id: Some(ctx.step_id),
            payload: RuntimeEventPayload::WaitStarted {
                call_id: Some(action.call_id),
                mode: args.mode,
                targets: deduped_targets,
                deadline,
            },
        });
        CollabActionProgress::Suspended {
            released_slot: true,
        }
    }

    fn finish_collab_tool_ok(
        &mut self,
        ctx: RunStepContext<'_>,
        call_index: usize,
        content: Value,
        side_effect_status: SideEffectStatus,
        output: &mut StepOutput,
    ) {
        let ev = self
            .threads
            .get_mut(ctx.thread_id)
            .and_then(|t| t.active_run.as_mut())
            .and_then(|r| r.tool_batch.as_mut())
            .and_then(|b| b.complete_collab_ok(call_index, content, side_effect_status));
        if let Some(payload) = ev {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: ctx.now,
                durability: DurabilityClass::Durable,
                thread_id: ctx.thread_id.clone(),
                command_id: Some(ctx.trigger_cmd.clone()),
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                payload,
            });
        }
    }

    fn finish_collab_tool_err(
        &mut self,
        ctx: RunStepContext<'_>,
        call_index: usize,
        code: impl Into<String>,
        message: impl Into<String>,
        side_effect_status: SideEffectStatus,
        output: &mut StepOutput,
    ) {
        let ev = self
            .threads
            .get_mut(ctx.thread_id)
            .and_then(|t| t.active_run.as_mut())
            .and_then(|r| r.tool_batch.as_mut())
            .and_then(|b| b.complete_collab_err(call_index, code, message, side_effect_status));
        if let Some(payload) = ev {
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: ctx.now,
                durability: DurabilityClass::Durable,
                thread_id: ctx.thread_id.clone(),
                command_id: Some(ctx.trigger_cmd.clone()),
                run_id: Some(ctx.run_id),
                step_id: Some(ctx.step_id),
                payload,
            });
        }
    }
}
