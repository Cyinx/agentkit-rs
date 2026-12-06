use super::*;

impl Runtime {
    pub(super) fn collect_subtree_parent_first(&self, root: &ThreadId) -> Vec<ThreadId> {
        let mut children_map: BTreeMap<&ThreadId, Vec<ThreadId>> = BTreeMap::new();
        for thread in self.threads.values() {
            if let Some(parent) = &thread.parent_thread_id {
                children_map
                    .entry(parent)
                    .or_default()
                    .push(thread.thread_id.clone());
            }
        }
        let mut order = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(root.clone());
        while let Some(curr) = queue.pop_front() {
            if let Some(children) = children_map.get(&curr) {
                for child in children {
                    queue.push_back(child.clone());
                }
            }
            order.push(curr);
        }
        order
    }

    pub(super) fn handle_close_thread(
        &mut self,
        cmd: CloseThreadCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let _ = self.close_subtree_parent_before_child(
            &cmd.thread_id,
            Some(cmd.command_id),
            Some("thread closed".to_string()),
            now,
            output,
        );
    }

    pub(super) fn handle_converge_closing_threads(
        &mut self,
        cmd: ConvergeClosingThreadsCommand,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let mut closing_ids: Vec<ThreadId> = self
            .threads
            .iter()
            .filter(|(_, t)| t.status == ThreadStatus::Closing)
            .map(|(tid, _)| tid.clone())
            .collect();
        closing_ids.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });

        let mut newly_closed = Vec::new();
        for tid in closing_ids {
            let leaf_for_exhaust = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                if thread.status != ThreadStatus::Closing {
                    continue;
                }
                thread.closing_deadline = None;
                thread.status = ThreadStatus::Closed;
                if thread.dirty_cut().is_some() {
                    Some(thread.leaf_id)
                } else {
                    None
                }
            };
            if let Some(leaf) = leaf_for_exhaust {
                self.persist_exhausted_leaves.insert(tid.clone(), leaf);
            }
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: tid.clone(),
                command_id: Some(cmd.command_id.clone()),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::ThreadClosed,
            });
            newly_closed.push(tid);
        }
        for tid in newly_closed {
            self.on_thread_became_wakeable(&tid, None, now, output);
        }
    }

    /// Single authoritative parent-before-child close workflow shared by `RuntimeCommand::CloseThread`
    /// and core-intercepted `close_agent`.
    ///
    /// Strictly follows parent-before-child BFS order across the target subtree:
    /// 1. Stop admission and clear pending waits / queued prompts / child notices
    /// 2. Abort active runs and cancel active operations (parent before child before grandchild)
    /// 3. Transition dirty Durable threads to `Closing` (for final `PersistCommitBatch`), clean /
    ///    Ephemeral threads to `Closed` (never deleting Durable history!)
    /// 4. Wake surviving ancestor waiters only after the entire closing subtree has transitioned
    ///    so `WaitTargetSnapshot`s observe consistent post-close statuses.
    ///
    /// Returns `(affected_thread_ids_in_pbc_order, released_any_slot)`.
    pub(super) fn close_subtree_parent_before_child(
        &mut self,
        root_target: &ThreadId,
        command_id: Option<CommandId>,
        reason: Option<String>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) -> (Vec<ThreadId>, bool) {
        let targets = self.collect_subtree_parent_first(root_target);
        let close_reason = reason.unwrap_or_else(|| "thread closed".to_string());
        let mut affected = Vec::new();
        let mut newly_closed = Vec::new();
        let mut released_any_slot = false;

        for tid in targets {
            let should_skip = self.threads.get(&tid).is_none_or(|t| {
                matches!(
                    t.status,
                    ThreadStatus::Closing
                        | ThreadStatus::Closed
                        | ThreadStatus::OrphanCleanupPending
                )
            });
            if should_skip {
                continue;
            }
            affected.push(tid.clone());

            self.remove_slot_waiter(&tid);
            if let Some(thread) = self.threads.get_mut(&tid) {
                thread.pending_child_notices.clear();
            }
            let active_wait = self
                .threads
                .get_mut(&tid)
                .and_then(|t| t.active_wait.take());
            if let Some(wait) = active_wait {
                self.emit_aborted_wait_event(&tid, &wait, WaitOutcomeStatus::Aborted, now, output);
            }
            let pending_create_state = self.threads.get_mut(&tid).and_then(|t| {
                if t.status == ThreadStatus::PendingCreate {
                    t.pending_create.take()
                } else {
                    None
                }
            });
            if let Some(mut pc) = pending_create_state {
                if let Some(prompt) = pc.queued_prompt.take() {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: Some(prompt.command_id),
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Aborted {
                                reason: Some(close_reason.clone()),
                                side_effect_status: SideEffectStatus::None,
                            },
                        },
                    });
                }
                // If this child was closed directly while its parent is still alive awaiting
                // PendingChildCreate, settle the parent's spawn_agent call immediately so the
                // surviving parent never deadlocks waiting for a slow/hung disk creation.
                let parent_ev = self.threads.get_mut(&pc.parent_thread_id).and_then(|p| {
                    let run = p.active_run.as_mut()?;
                    if run.run_id != pc.parent_run_id || run.step_id != pc.parent_step_id {
                        return None;
                    }
                    let trigger_cmd = run.trigger_command_id.clone();
                    let ev = run.tool_batch.as_mut()?.complete_pending_child_create(
                        pc.operation_id,
                        Err((
                            "thread_closed".to_string(),
                            format!(
                                "spawned child thread {tid} was closed before creation completed"
                            ),
                            SideEffectStatus::Unknown,
                        )),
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
                // CRITICAL SEAM: Do NOT emit Operation::Cancel or deregister `pc.operation_id`!
                // Retain `(RuntimeIncarnation, OperationId)` active in `OrphanCleanupPending` so
                // any same-tick or cross-tick CreateThread/ForkThread success triggers DeleteThread.
                if let Some(thread) = self.threads.get_mut(&tid) {
                    thread.status = ThreadStatus::OrphanCleanupPending;
                    thread.orphan_cleanup = Some(OrphanCleanupPhase::AwaitingCreateCompletion {
                        create_op_id: pc.operation_id,
                    });
                }
                self.mark_thread_snapshot_dirty(&tid);
                continue;
            }
            let loading_cancel = self.threads.get_mut(&tid).and_then(|t| {
                if t.status == ThreadStatus::Loading {
                    Some((t.active_load_op_id.take(), t.pending_load_prompt.take()))
                } else {
                    None
                }
            });
            if let Some((load_op_id, pending_prompt)) = loading_cancel {
                if let Some(op_id) = load_op_id {
                    self.emit_cancel_operation(
                        CancelOpRequest {
                            thread_id: &tid,
                            run_id: None,
                            step_id: None,
                            target_operation_id: op_id,
                            target_operation_kind: OperationKind::LoadThread,
                            target_status: IssuedOpStatus::Cancelled,
                            reason: Some(close_reason.clone()),
                        },
                        output,
                    );
                }
                if let Some(prompt) = pending_prompt {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: Some(prompt.command_id),
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Aborted {
                                reason: Some(close_reason.clone()),
                                side_effect_status: SideEffectStatus::None,
                            },
                        },
                    });
                }
            }
            let active_compaction = self
                .threads
                .get_mut(&tid)
                .and_then(|t| t.active_compaction.take());
            if let Some(comp) = active_compaction {
                self.cancel_compaction_for_close(&tid, comp, &close_reason, now, output);
            }
            let active_run = self.threads.get_mut(&tid).and_then(|t| t.active_run.take());
            if let Some(run) = active_run {
                if run.holds_slot {
                    released_any_slot = true;
                }
                self.cancel_and_settle_aborted_run(
                    &tid,
                    run,
                    "aborted",
                    Some(close_reason.clone()),
                    now,
                    output,
                );
            }
            self.settle_thread_queued_prompts(
                &tid,
                RunOutcome::Aborted {
                    reason: Some(close_reason.clone()),
                    side_effect_status: SideEffectStatus::None,
                },
                now,
                output,
            );

            let (transition_to_closed, should_mark_snapshot_dirty) = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                let is_durable = thread.persistence_mode == PersistenceMode::Durable;
                let has_dirty = is_durable && thread.dirty_cut().is_some();
                let already_exhausted =
                    self.persist_exhausted_leaves.get(&tid) == Some(&thread.leaf_id);
                let closing_deadline = self
                    .config
                    .closing_persist_timeout_ms
                    .map(|ms| now.saturating_add_millis(ms));
                let immediately_expired = closing_deadline.is_some_and(|dl| now.is_due(dl));
                if has_dirty && !self.owner_fenced && !already_exhausted && !immediately_expired {
                    thread.status = ThreadStatus::Closing;
                    thread.closing_deadline = closing_deadline;
                    (false, false)
                } else {
                    thread.closing_deadline = None;
                    thread.status = ThreadStatus::Closed;
                    if has_dirty && immediately_expired {
                        self.persist_exhausted_leaves
                            .insert(tid.clone(), thread.leaf_id);
                    }
                    let mark_dirty =
                        is_durable && !has_dirty && !already_exhausted && !self.owner_fenced;
                    (true, mark_dirty)
                }
            };

            if should_mark_snapshot_dirty {
                self.mark_thread_snapshot_dirty(&tid);
            }
            if transition_to_closed {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: command_id.clone(),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadClosed,
                });
                newly_closed.push(tid);
            }
        }

        for tid in newly_closed {
            self.on_thread_became_wakeable(&tid, None, now, output);
        }

        (affected, released_any_slot)
    }

    pub(super) fn emit_orphan_delete_thread(
        &mut self,
        child_id: &ThreadId,
        failed_attempts: u32,
        output: &mut StepOutput,
    ) {
        let delete_op_id = self.counters.alloc_operation_id();
        self.record_issued_op(
            delete_op_id,
            IssuedOperationRecord::active(OperationKind::DeleteThread, child_id.clone()),
        );
        if let Some(child) = self.threads.get_mut(child_id) {
            child.status = ThreadStatus::OrphanCleanupPending;
            child.orphan_cleanup = Some(OrphanCleanupPhase::AwaitingDeleteCompletion {
                delete_op_id,
                failed_attempts,
            });
        }
        output
            .operations
            .push(Operation::DeleteThread(DeleteThreadOperation {
                runtime_incarnation: self.runtime_incarnation,
                operation_id: delete_op_id,
                thread_id: child_id.clone(),
            }));
    }

    pub(super) fn settle_orphan_closed(
        &mut self,
        child_id: &ThreadId,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        if let Some(child) = self.threads.get_mut(child_id) {
            child.orphan_cleanup = None;
            child.status = ThreadStatus::Closed;
        }
        self.mark_thread_snapshot_dirty(child_id);
        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: child_id.clone(),
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::ThreadClosed,
        });
        self.on_thread_became_wakeable(child_id, None, now, output);
    }

    pub(super) fn emit_disk_orphan_delete_thread(
        &mut self,
        orphan_id: &ThreadId,
        failed_attempts: u32,
        output: &mut StepOutput,
    ) {
        let delete_op_id = self.counters.alloc_operation_id();
        self.record_issued_op(
            delete_op_id,
            IssuedOperationRecord::active(OperationKind::DeleteThread, orphan_id.clone()),
        );
        self.disk_orphan_cleanups.insert(
            orphan_id.clone(),
            OrphanCleanupPhase::AwaitingDeleteCompletion {
                delete_op_id,
                failed_attempts,
            },
        );
        output
            .operations
            .push(Operation::DeleteThread(DeleteThreadOperation {
                runtime_incarnation: self.runtime_incarnation,
                operation_id: delete_op_id,
                thread_id: orphan_id.clone(),
            }));
    }

    pub(super) fn handle_delete_thread_result(
        &mut self,
        thread_id: ThreadId,
        operation_id: OperationId,
        outcome: Result<(), OperationError>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        if let Some(failed_attempts) =
            self.disk_orphan_cleanups
                .get(&thread_id)
                .and_then(|phase| match phase {
                    OrphanCleanupPhase::AwaitingDeleteCompletion {
                        delete_op_id,
                        failed_attempts,
                    } if *delete_op_id == operation_id => Some(*failed_attempts),
                    _ => None,
                })
        {
            match outcome {
                Ok(()) => {
                    self.disk_orphan_cleanups.remove(&thread_id);
                    self.mark_durable_snapshot_dirty();
                }
                Err(error) => {
                    if matches!(
                        error.kind,
                        OperationErrorKind::Storage {
                            failure_kind: StorageFailureKind::StaleOwnerEpoch
                        }
                    ) {
                        self.enter_owner_fenced(thread_id, error.message, now, output);
                        return;
                    }
                    if matches!(
                        error.kind,
                        OperationErrorKind::Storage {
                            failure_kind: StorageFailureKind::NotFound
                        }
                    ) {
                        self.disk_orphan_cleanups.remove(&thread_id);
                        return;
                    }
                    let is_transient = matches!(
                        error.kind,
                        OperationErrorKind::Storage {
                            failure_kind: StorageFailureKind::Transient
                        } | OperationErrorKind::Timeout
                    );
                    let next_failed = failed_attempts.saturating_add(1);
                    if is_transient
                        && !self.owner_fenced
                        && next_failed <= self.config.max_persist_retries
                    {
                        let delay_ms = self
                            .config
                            .compute_persist_backoff_ms(next_failed, error.retry_after_ms);
                        let retry_at = now.saturating_add_millis(delay_ms);
                        self.disk_orphan_cleanups.insert(
                            thread_id,
                            OrphanCleanupPhase::RetryDeleteWait {
                                failed_attempts: next_failed,
                                retry_at,
                            },
                        );
                    } else {
                        self.disk_orphan_cleanups.remove(&thread_id);
                    }
                }
            }
            return;
        }

        let failed_attempts = {
            let Some(thread) = self.threads.get(&thread_id) else {
                return;
            };
            if thread.status != ThreadStatus::OrphanCleanupPending {
                return;
            }
            match thread.orphan_cleanup.as_ref() {
                Some(OrphanCleanupPhase::AwaitingDeleteCompletion {
                    delete_op_id,
                    failed_attempts,
                }) if *delete_op_id == operation_id => *failed_attempts,
                _ => return,
            }
        };

        match outcome {
            Ok(()) => {
                self.settle_orphan_closed(&thread_id, now, output);
            }
            Err(error) => {
                if matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::StaleOwnerEpoch
                    }
                ) {
                    self.enter_owner_fenced(thread_id, error.message, now, output);
                    return;
                }
                if matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::NotFound
                    }
                ) {
                    self.settle_orphan_closed(&thread_id, now, output);
                    return;
                }
                let is_transient = matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::Transient
                    } | OperationErrorKind::Timeout
                );
                let next_failed = failed_attempts.saturating_add(1);
                if is_transient
                    && !self.owner_fenced
                    && next_failed <= self.config.max_persist_retries
                {
                    let delay_ms = self
                        .config
                        .compute_persist_backoff_ms(next_failed, error.retry_after_ms);
                    let retry_at = now.saturating_add_millis(delay_ms);
                    if let Some(thread) = self.threads.get_mut(&thread_id) {
                        thread.orphan_cleanup = Some(OrphanCleanupPhase::RetryDeleteWait {
                            failed_attempts: next_failed,
                            retry_at,
                        });
                    }
                } else {
                    // Bounded fallback: never remain stuck forever in OrphanCleanupPending;
                    // future restore + scan_orphan_threads remains as secondary disk scrubber.
                    self.settle_orphan_closed(&thread_id, now, output);
                }
            }
        }
    }
}
