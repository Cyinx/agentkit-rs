use super::*;

impl Runtime {
    pub(super) fn handle_persist_result(
        &mut self,
        operation_id: OperationId,
        checkpoint_id: CheckpointId,
        outcome: Result<(), OperationError>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some(in_flight) = self.in_flight_persist.take() else {
            return;
        };
        if in_flight.operation_id != operation_id || in_flight.checkpoint_id != checkpoint_id {
            self.in_flight_persist = Some(in_flight);
            return;
        }

        match outcome {
            Ok(()) => {
                self.persist_retry = None;
                self.snapshot_persist_exhausted = false;
                let mut watermarks = in_flight.watermarks;
                if watermarks.is_empty() {
                    let wm = self
                        .threads
                        .get(&in_flight.primary_tid)
                        .and_then(|t| t.persisted_watermark);
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: in_flight.primary_tid,
                        command_id: None,
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::CommitPersisted {
                            checkpoint_id,
                            persisted_watermark: wm,
                        },
                    });
                    return;
                }
                watermarks.sort_by(|(a, _), (b, _)| {
                    self.thread_depth(a)
                        .cmp(&self.thread_depth(b))
                        .then_with(|| a.cmp(b))
                });
                let mut newly_closed = Vec::new();
                for (tid, watermark) in watermarks {
                    self.persist_exhausted_leaves.remove(&tid);
                    let mut closed_now = false;
                    if let Some(thread) = self.threads.get_mut(&tid) {
                        thread.persisted_watermark = watermark;
                        if thread.status == ThreadStatus::Closing && thread.dirty_cut().is_none() {
                            thread.closing_deadline = None;
                            thread.status = ThreadStatus::Closed;
                            closed_now = true;
                        }
                    }
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: None,
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::CommitPersisted {
                            checkpoint_id,
                            persisted_watermark: watermark,
                        },
                    });
                    if closed_now {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: None,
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
            }
            Err(error) => {
                if matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::StaleOwnerEpoch
                    }
                ) {
                    self.enter_owner_fenced(in_flight.primary_tid, error.message, now, output);
                    return;
                }

                let mut affected_threads: BTreeSet<ThreadId> = self
                    .persist_retry
                    .as_ref()
                    .map(|r| r.affected_threads.clone())
                    .unwrap_or_default();
                for (tid, _) in &in_flight.watermarks {
                    affected_threads.insert(tid.clone());
                }
                if affected_threads.is_empty() && self.threads.contains_key(&in_flight.primary_tid)
                {
                    affected_threads.insert(in_flight.primary_tid.clone());
                }

                let is_transient = matches!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::Transient
                    } | OperationErrorKind::Timeout
                );
                let failed_attempts = self
                    .persist_retry
                    .as_ref()
                    .map_or(1, |r| r.failed_attempts.saturating_add(1));

                if is_transient && failed_attempts <= self.config.max_persist_retries {
                    if in_flight.had_snapshot_dirty {
                        self.snapshot_dirty = true;
                    }
                    let delay_ms = self
                        .config
                        .compute_persist_backoff_ms(failed_attempts, error.retry_after_ms);
                    let retry_at = now.saturating_add_millis(delay_ms);

                    self.persist_retry = Some(PersistRetryState {
                        failed_attempts,
                        retry_at: Some(retry_at),
                        affected_threads,
                    });

                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Transient,
                        thread_id: in_flight.primary_tid,
                        command_id: None,
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::PersistRetryScheduled {
                            checkpoint_id,
                            failed_operation_id: operation_id,
                            failed_attempt: failed_attempts,
                            next_attempt: failed_attempts + 1,
                            retry_at,
                            failure_kind: StorageFailureKind::Transient,
                        },
                    });
                } else {
                    if in_flight.had_snapshot_dirty || self.snapshot_dirty {
                        self.snapshot_persist_exhausted = true;
                    }
                    self.snapshot_dirty = false;
                    self.exhaust_persist_failure(affected_threads, error.message, now, output);
                }
            }
        }
    }

    pub(super) fn enter_owner_fenced(
        &mut self,
        primary_tid: ThreadId,
        message: String,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.owner_fenced = true;
        self.persist_retry = None;
        self.snapshot_dirty = false;
        self.disk_orphan_cleanups.clear();
        self.main_slot_queue.clear();
        self.sub_slot_queue.clear();

        output.events.push(RuntimeEvent {
            runtime_incarnation: self.runtime_incarnation,
            logical_time: now,
            durability: DurabilityClass::Durable,
            thread_id: primary_tid,
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::OwnerFenced {
                message: message.clone(),
            },
        });

        let mut thread_ids: Vec<ThreadId> = self.threads.keys().cloned().collect();
        thread_ids.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });
        for tid in thread_ids {
            let mut ops_to_cancel: Vec<(
                OperationId,
                OperationKind,
                Option<RunId>,
                Option<StepId>,
            )> = Vec::new();
            let mut closed_now = false;

            if let Some(thread) = self.threads.get_mut(&tid) {
                thread.active_wait = None;
                if matches!(
                    thread.status,
                    ThreadStatus::Closing | ThreadStatus::OrphanCleanupPending
                ) {
                    thread.closing_deadline = None;
                    thread.orphan_cleanup = None;
                    thread.status = ThreadStatus::Closed;
                    closed_now = true;
                }
                if let Some(load_op_id) = thread.active_load_op_id.take() {
                    ops_to_cancel.push((load_op_id, OperationKind::LoadThread, None, None));
                }
                if let Some(comp) = thread.active_compaction.as_ref() {
                    ops_to_cancel.push((
                        comp.operation_id,
                        OperationKind::CompactContext,
                        None,
                        None,
                    ));
                }
                if thread.status == ThreadStatus::Running
                    && let Some(run) = thread.active_run.as_mut()
                {
                    if let Some(op_id) = run.active_model_op_id.take() {
                        ops_to_cancel.push((
                            op_id,
                            OperationKind::RunModel,
                            Some(run.run_id),
                            Some(run.step_id),
                        ));
                    }
                    if let Some(batch) = run.tool_batch.as_ref() {
                        for (op_id, kind) in batch.active_in_flight_ops() {
                            ops_to_cancel.push((op_id, kind, Some(run.run_id), Some(run.step_id)));
                        }
                    }
                    run.holds_slot = false;
                }
            }

            for (op_id, target_kind, run_id, step_id) in ops_to_cancel {
                self.emit_cancel_operation(
                    CancelOpRequest {
                        thread_id: &tid,
                        run_id,
                        step_id,
                        target_operation_id: op_id,
                        target_operation_kind: target_kind,
                        target_status: IssuedOpStatus::Cancelled,
                        reason: Some(message.clone()),
                    },
                    output,
                );
            }

            if closed_now {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid,
                    command_id: None,
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::ThreadClosed,
                });
            }
        }
    }

    pub(super) fn exhaust_persist_failure(
        &mut self,
        mut affected_threads: BTreeSet<ThreadId>,
        reason: String,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        self.persist_retry = None;
        self.snapshot_dirty = false;

        // Also cover any Durable thread with uncommitted cuts or waiting on WAL.
        for thread in self.threads.values() {
            if thread.persistence_mode == PersistenceMode::Durable
                && (thread.dirty_cut().is_some()
                    || thread
                        .active_run
                        .as_ref()
                        .is_some_and(|r| r.phase == RunPhase::AwaitingWal))
            {
                affected_threads.insert(thread.thread_id.clone());
            }
        }

        let mut ordered_affected: Vec<ThreadId> = affected_threads.into_iter().collect();
        ordered_affected.sort_by(|a, b| {
            self.thread_depth(a)
                .cmp(&self.thread_depth(b))
                .then_with(|| a.cmp(b))
        });

        for tid in ordered_affected {
            self.remove_slot_waiter(&tid);
            let active_wait = self
                .threads
                .get_mut(&tid)
                .and_then(|t| t.active_wait.take());
            if let Some(wait) = active_wait {
                self.emit_aborted_wait_event(&tid, &wait, WaitOutcomeStatus::Aborted, now, output);
            }
            let active_compaction = self
                .threads
                .get_mut(&tid)
                .and_then(|t| t.active_compaction.take());
            if let Some(comp) = active_compaction {
                self.emit_cancel_operation(
                    CancelOpRequest {
                        thread_id: &tid,
                        run_id: None,
                        step_id: None,
                        target_operation_id: comp.operation_id,
                        target_operation_kind: OperationKind::CompactContext,
                        target_status: IssuedOpStatus::Cancelled,
                        reason: Some(reason.clone()),
                    },
                    output,
                );
                let err = OperationError::compaction_failed(format!(
                    "persistence failed during compaction: {reason}"
                ));
                self.fail_active_compaction(&tid, comp, err, now, output);
                if let Some(thread) = self.threads.get(&tid)
                    && thread.dirty_cut().is_some()
                {
                    self.persist_exhausted_leaves.insert(tid, thread.leaf_id);
                }
                continue;
            }
            let active_run = self.threads.get_mut(&tid).and_then(|t| t.active_run.take());

            if let Some(run) = active_run {
                if let Some(thread) = self.threads.get_mut(&tid) {
                    thread.status = ThreadStatus::Errored;
                }
                let mut ops_to_cancel: Vec<(OperationId, OperationKind)> = Vec::new();
                if let Some(op_id) = run.active_model_op_id {
                    ops_to_cancel.push((op_id, OperationKind::RunModel));
                }

                let mut side_effect_status = SideEffectStatus::None;
                if let Some(mut batch) = run.tool_batch {
                    let cancel_res = batch.settle_for_cancel("persistence_failed", &reason);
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
                            thread_id: tid.clone(),
                            command_id: Some(run.trigger_command_id.clone()),
                            run_id: Some(run.run_id),
                            step_id: Some(run.step_id),
                            payload,
                        });
                    }
                    ops_to_cancel.extend(cancel_res.ops_to_cancel);
                    side_effect_status = cancel_res.aggregate_side_effect_status;
                    self.append_durable_wal_entry_kinds(
                        &tid,
                        Some(run.run_id),
                        Some(run.step_id),
                        cancel_res.wal_entries,
                        now,
                    );
                    let _ = self.commit_tool_batch_to_transcript(
                        RunStepContext {
                            thread_id: &tid,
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
                            thread_id: &tid,
                            run_id: Some(run.run_id),
                            step_id: Some(run.step_id),
                            target_operation_id: op_id,
                            target_operation_kind: target_kind,
                            target_status: IssuedOpStatus::Cancelled,
                            reason: Some(reason.clone()),
                        },
                        output,
                    );
                }

                let outcome = RunOutcome::Failed {
                    error: OperationError::persistence_failed(reason.clone(), side_effect_status),
                };
                if let Some(thread) = self.threads.get_mut(&tid) {
                    thread.last_run_id = Some(run.run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(run.trigger_command_id),
                    run_id: Some(run.run_id),
                    step_id: Some(run.step_id),
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: outcome.clone(),
                    },
                });
                self.settle_thread_queued_prompts(&tid, outcome.clone(), now, output);
                self.on_thread_became_wakeable(&tid, Some((run.run_id, outcome)), now, output);
            } else if let Some(thread) = self.threads.get_mut(&tid) {
                if thread.status == ThreadStatus::Closing {
                    thread.closing_deadline = None;
                    thread.status = ThreadStatus::Closed;
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: None,
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::ThreadClosed,
                    });
                    self.on_thread_became_wakeable(&tid, None, now, output);
                } else if thread.status != ThreadStatus::Closed && thread.dirty_cut().is_some() {
                    thread.status = ThreadStatus::Errored;
                    self.on_thread_became_wakeable(&tid, None, now, output);
                }
            }

            if let Some(thread) = self.threads.get(&tid)
                && thread.dirty_cut().is_some()
            {
                self.persist_exhausted_leaves.insert(tid, thread.leaf_id);
            }
        }
    }

    pub(super) fn is_thread_paused_for_persist(&self, thread_id: &ThreadId) -> bool {
        self.persist_retry
            .as_ref()
            .is_some_and(|retry| retry.affected_threads.contains(thread_id))
    }

    pub(super) fn phase_assemble_persist_and_wakeup(&mut self, output: &mut StepOutput) {
        if self.owner_fenced {
            output.next_wakeup = None;
            return;
        }
        // Coalesce dirty Durable threads into a single atomic CommitBatch when no persist is in flight
        // and persist retry backoff is not currently waiting.
        if self.in_flight_persist.is_none() {
            let in_retry_backoff = self
                .persist_retry
                .as_ref()
                .is_some_and(|r| r.retry_at.is_some());

            if !in_retry_backoff {
                let dirty_cuts = self.uncommitted_dirty_cuts();
                let has_unexhausted_dirty_cut = dirty_cuts.iter().any(|cut| {
                    self.persist_exhausted_leaves.get(&cut.thread_id) != Some(&cut.leaf_id)
                });
                let wants_snapshot_only = self.snapshot_dirty
                    && (self.has_durable_threads() || !self.disk_orphan_cleanups.is_empty());
                let should_emit = if self.persist_retry.is_some() {
                    if dirty_cuts.is_empty() && !wants_snapshot_only {
                        self.persist_retry = None;
                        false
                    } else {
                        true
                    }
                } else {
                    has_unexhausted_dirty_cut || wants_snapshot_only
                };

                if should_emit && (!dirty_cuts.is_empty() || wants_snapshot_only) {
                    let had_snapshot_dirty = self.snapshot_dirty;
                    self.snapshot_dirty = false;
                    self.snapshot_persist_exhausted = false;
                    for cut in &dirty_cuts {
                        self.persist_exhausted_leaves.remove(&cut.thread_id);
                    }
                    let primary_tid = if let Some(first_cut) = dirty_cuts.first() {
                        first_cut.thread_id.clone()
                    } else {
                        self.threads
                            .values()
                            .find(|t| t.persistence_mode == PersistenceMode::Durable)
                            .map(|t| t.thread_id.clone())
                            .unwrap_or_else(|| ThreadId::new("runtime"))
                    };
                    let watermarks: Vec<(ThreadId, Option<EntryId>)> = dirty_cuts
                        .iter()
                        .map(|c| (c.thread_id.clone(), c.new_watermark))
                        .collect();
                    let checkpoint_id = self.counters.alloc_checkpoint_id();
                    let operation_id = self.counters.alloc_operation_id();
                    let mut snapshot = self.snapshot();
                    for (tid, wm) in &watermarks {
                        if let Some(t_snap) =
                            snapshot.threads.iter_mut().find(|t| &t.thread_id == tid)
                        {
                            t_snap.persisted_watermark = *wm;
                            if t_snap.status == ThreadStatus::Closing
                                && t_snap.persisted_watermark == t_snap.leaf_id
                            {
                                t_snap.status = ThreadStatus::Closed;
                            }
                        }
                    }

                    self.record_issued_op(
                        operation_id,
                        IssuedOperationRecord::active(
                            OperationKind::PersistCommitBatch,
                            primary_tid.clone(),
                        ),
                    );
                    self.in_flight_persist = Some(InFlightPersist {
                        operation_id,
                        checkpoint_id,
                        primary_tid: primary_tid.clone(),
                        watermarks,
                        had_snapshot_dirty,
                    });

                    output.operations.push(Operation::PersistCommitBatch(
                        PersistCommitBatchOperation {
                            runtime_incarnation: self.runtime_incarnation,
                            operation_id,
                            thread_id: primary_tid,
                            batch: CommitBatch {
                                checkpoint_id,
                                dirty_cuts,
                                snapshot,
                            },
                        },
                    ));
                }
            }
        }

        // Compute earliest pending wakeup across all threads (including approval deadlines,
        // wait timeouts, and persist retry backoff; paused run_timeouts contribute None).
        let mut earliest: Option<LogicalTime> =
            self.persist_retry.as_ref().and_then(|r| r.retry_at);
        for phase in self.disk_orphan_cleanups.values() {
            if let OrphanCleanupPhase::RetryDeleteWait { retry_at, .. } = phase {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(*retry_at),
                    None => *retry_at,
                });
            }
        }
        for thread in self.threads.values() {
            if let Some(comp_dl) = thread.active_compaction.as_ref().and_then(|c| c.deadline) {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(comp_dl),
                    None => comp_dl,
                });
            }
            if thread.status == ThreadStatus::Closing
                && let Some(dl) = thread.closing_deadline
            {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(dl),
                    None => dl,
                });
            }
            if thread.status == ThreadStatus::OrphanCleanupPending
                && let Some(OrphanCleanupPhase::RetryDeleteWait { retry_at, .. }) =
                    thread.orphan_cleanup.as_ref()
            {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(*retry_at),
                    None => *retry_at,
                });
            }
            if let Some(wait_dl) = thread.active_wait.as_ref().and_then(|w| w.deadline) {
                earliest = Some(match earliest {
                    Some(curr) => curr.min(wait_dl),
                    None => wait_dl,
                });
            }
            if let Some(run) = &thread.active_run {
                let approval_dl = run
                    .tool_batch
                    .as_ref()
                    .and_then(ToolBatch::earliest_approval_deadline);
                for candidate in [
                    run.retry_at,
                    run.model_deadline,
                    run.run_timeout.active_deadline(),
                    approval_dl,
                ]
                .into_iter()
                .flatten()
                {
                    earliest = Some(match earliest {
                        Some(curr) => curr.min(candidate),
                        None => candidate,
                    });
                }
            }
        }
        output.next_wakeup = earliest;
    }
}
