use super::*;

struct RestorePayload {
    original_status: ThreadStatus,
    active_run: Option<ActiveRunSnapshot>,
    active_wait: Option<ActiveWaitSnapshot>,
    active_compaction: Option<ActiveCompactionSnapshot>,
    pending_create: Option<PendingCreateSnapshot>,
    pending_load_prompt: Option<PromptCommand>,
}

impl Runtime {
    /// Restores a `Runtime` from a validated `RuntimeSnapshot` and attached durable thread
    /// transcripts, bumping `RuntimeIncarnation`, preserving all monotonic ID counters, and
    /// returning `(Runtime, StepOutput)` containing all synthesized recovery events & operations.
    ///
    /// Strictly NEVER auto-replays `RunModel`, `AuthorizeTool`, or `RunTool` during restore.
    pub fn restore(
        config: RuntimeConfig,
        snapshot: RuntimeSnapshot,
        attached_transcripts: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
        logical_time: LogicalTime,
        restore_policy: RestorePolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        Self::restore_with_orphans(
            config,
            snapshot,
            attached_transcripts,
            Vec::new(),
            logical_time,
            restore_policy,
        )
    }

    /// Restores a `Runtime` from a validated `RuntimeSnapshot`, attached durable thread
    /// transcripts, and unattached disk orphan thread IDs discovered via `Store::scan_orphan_threads()`.
    pub fn restore_with_orphans(
        config: RuntimeConfig,
        snapshot: RuntimeSnapshot,
        attached_transcripts: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
        orphan_thread_ids: Vec<ThreadId>,
        logical_time: LogicalTime,
        restore_policy: RestorePolicy,
    ) -> Result<(Self, StepOutput), CoreError> {
        validate_config(&config)?;
        snapshot.validate()?;
        if snapshot.session_id != config.session_id {
            return Err(CoreError::CorruptedSnapshot {
                message: format!(
                    "snapshot session_id `{}` does not match config session_id `{}`",
                    snapshot.session_id, config.session_id
                ),
            });
        }
        if logical_time < snapshot.last_logical_time {
            return Err(CoreError::NonMonotonicTime {
                previous: snapshot.last_logical_time,
                provided: logical_time,
            });
        }
        for orphan_id in &orphan_thread_ids {
            validate_thread_id(orphan_id)?;
        }

        let thread_ids_in_snapshot: BTreeSet<&ThreadId> =
            snapshot.threads.iter().map(|t| &t.thread_id).collect();
        for (tid, entries) in &attached_transcripts {
            validate_thread_id(tid)?;
            if !thread_ids_in_snapshot.contains(tid) {
                return Err(CoreError::CorruptedSnapshot {
                    message: format!(
                        "attached_transcripts references thread `{tid}` absent from snapshot"
                    ),
                });
            }
            let mut prev_id: Option<EntryId> = None;
            for entry in entries {
                if let Some(prev) = prev_id
                    && entry.entry_id <= prev
                {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "attached transcript for thread `{tid}` has non-increasing entry_id ({} after {prev})",
                            entry.entry_id
                        ),
                    });
                }
                if entry.entry_id.0 >= snapshot.counters.next_entry_id {
                    return Err(CoreError::CorruptedSnapshot {
                        message: format!(
                            "attached transcript for thread `{tid}` has entry_id ({}) >= counters.next_entry_id ({})",
                            entry.entry_id, snapshot.counters.next_entry_id
                        ),
                    });
                }
                prev_id = Some(entry.entry_id);
            }
        }

        let mut threads = BTreeMap::new();
        let mut restore_payloads: BTreeMap<ThreadId, RestorePayload> = BTreeMap::new();

        for t in snapshot.threads {
            let has_attached = attached_transcripts.contains_key(&t.thread_id);
            let transcript = attached_transcripts
                .get(&t.thread_id)
                .cloned()
                .unwrap_or_default();
            let loaded = if has_attached {
                true
            } else if t.persistence_mode == PersistenceMode::Durable
                && t.leaf_id.is_some()
                && t.active_run.is_none()
                && t.active_compaction.is_none()
                && t.active_wait.is_none()
                && t.status != ThreadStatus::WaitingApproval
            {
                false
            } else {
                t.loaded
            };

            let tid = t.thread_id.clone();
            restore_payloads.insert(
                tid.clone(),
                RestorePayload {
                    original_status: t.status,
                    active_run: t.active_run,
                    active_wait: t.active_wait,
                    active_compaction: t.active_compaction,
                    pending_create: t.pending_create,
                    pending_load_prompt: t.pending_load_prompt,
                },
            );

            threads.insert(
                tid,
                ThreadState {
                    thread_id: t.thread_id,
                    parent_thread_id: t.parent_thread_id,
                    persistence_mode: t.persistence_mode,
                    status: t.status,
                    system_prompt: t.system_prompt,
                    transcript,
                    leaf_id: t.leaf_id,
                    persisted_watermark: t.persisted_watermark,
                    loaded,
                    active_load_op_id: None,
                    pending_load_prompt: None,
                    pending_create: None,
                    orphan_cleanup: None,
                    closing_deadline: None,
                    create_failure_error: None,
                    active_wait: None,
                    pending_child_notices: t.pending_child_notices.into(),
                    suppress_parent_notify: t.suppress_parent_notify,
                    last_run_id: t.last_run_id,
                    last_run_outcome: t.last_run_outcome,
                    active_run: None,
                    active_compaction: None,
                    queued_prompts: t.queued_prompts.into(),
                },
            );
        }

        let mut known_thread_ids = snapshot.known_thread_ids;
        let mut all_disk_orphans: BTreeSet<ThreadId> = BTreeSet::new();
        for tid in snapshot.pending_orphan_deletions {
            known_thread_ids.insert(tid.clone());
            all_disk_orphans.insert(tid);
        }
        for tid in orphan_thread_ids {
            known_thread_ids.insert(tid.clone());
            all_disk_orphans.insert(tid);
        }

        let mut runtime = Self {
            config,
            runtime_incarnation: snapshot.runtime_incarnation.next(),
            last_logical_time: logical_time,
            counters: snapshot.counters,
            known_thread_ids,
            threads,
            disk_orphan_cleanups: BTreeMap::new(),
            issued_ops: BTreeMap::new(),
            in_flight_persist: None,
            persist_retry: None,
            persist_exhausted_leaves: BTreeMap::new(),
            snapshot_dirty: false,
            snapshot_persist_exhausted: false,
            main_slot_queue: VecDeque::new(),
            sub_slot_queue: VecDeque::new(),
            pending_commands: VecDeque::new(),
            pending_results: VecDeque::new(),
            compaction_terminal_this_tick: BTreeMap::new(),
            owner_fenced: snapshot.owner_fenced,
        };

        let mut output = StepOutput::default();

        // Bottom-up deterministic traversal (deepest descendants first, tie-broken by ThreadId)
        // guarantees every child has its final recovered status BEFORE any parent recovers WaitingAgents.
        let mut bottom_up_ids: Vec<ThreadId> = runtime.threads.keys().cloned().collect();
        bottom_up_ids.sort_by(|a, b| {
            runtime
                .thread_depth(b)
                .cmp(&runtime.thread_depth(a))
                .then_with(|| a.cmp(b))
        });

        let mut deferred_waiters: Vec<(
            ThreadId,
            Option<ActiveWaitSnapshot>,
            Option<ActiveRunSnapshot>,
        )> = Vec::new();

        // Pass A: Recover every non-waiter thread in deterministic bottom-up order.
        for tid in &bottom_up_ids {
            let Some(payload) = restore_payloads.remove(tid) else {
                continue;
            };
            if payload.original_status == ThreadStatus::WaitingAgents
                || payload.active_wait.is_some()
            {
                deferred_waiters.push((tid.clone(), payload.active_wait, payload.active_run));
                continue;
            }
            runtime.recover_thread_non_wait(
                tid,
                payload,
                logical_time,
                restore_policy,
                &mut output,
            );
        }

        // Pass B: Recover WaitingAgents threads now that all descendant statuses are finalized.
        for (tid, wait_snap, run_snap) in deferred_waiters {
            runtime.recover_thread_wait(&tid, wait_snap, run_snap, logical_time, &mut output);
        }

        // Pass C: Emit DeleteThread for any unattached disk orphans reported by scan_orphan_threads().
        for orphan_tid in all_disk_orphans {
            if runtime.threads.contains_key(&orphan_tid) || runtime.owner_fenced {
                continue;
            }
            runtime.emit_disk_orphan_delete_thread(&orphan_tid, 0, &mut output);
        }

        // Pass D: Immediately mark durable snapshot dirty so the bumped RuntimeIncarnation,
        // updated IdCounters, recovered thread statuses, and any re-emitted RequestApproval
        // OperationIds are persisted atomically on restore (preventing duplicate incarnations
        // or OperationIds if a second crash occurs right after restore). Pure Ephemeral restores
        // emit zero storage operations.
        if !runtime.owner_fenced {
            runtime.mark_durable_snapshot_dirty();
        }
        runtime.phase_assemble_persist_and_wakeup(&mut output);

        Ok((runtime, output))
    }

    fn recover_thread_non_wait(
        &mut self,
        tid: &ThreadId,
        payload: RestorePayload,
        now: LogicalTime,
        restore_policy: RestorePolicy,
        output: &mut StepOutput,
    ) {
        let RestorePayload {
            original_status,
            active_run: active_run_snap,
            active_compaction: active_compaction_snap,
            pending_create: pending_create_snap,
            pending_load_prompt,
            ..
        } = payload;
        let Some((persistence_mode, is_child, persisted_watermark)) =
            self.threads.get(tid).map(|t| {
                (
                    t.persistence_mode,
                    t.parent_thread_id.is_some(),
                    t.persisted_watermark,
                )
            })
        else {
            return;
        };
        let ephemeral_child = persistence_mode == PersistenceMode::Ephemeral && is_child;

        // 1. Interrupted Compaction: stale summary invalidated, queued Prompts settled terminally
        //    with Failed(CompactionFailed), pending ChildNotices strictly retained!
        if original_status == ThreadStatus::Compacting || active_compaction_snap.is_some() {
            let err =
                OperationError::compaction_failed("compaction interrupted during runtime restore");
            let outcome = RunOutcome::Failed { error: err.clone() };

            if let Some(comp) = active_compaction_snap {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: comp.trigger_command_id,
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::CompactionFailed {
                        operation_id: comp.operation_id,
                        source_leaf_id: comp.source_leaf_id,
                        context_hash: comp.context_hash,
                        reason: comp.reason,
                        error: err,
                    },
                });
                if let Some(srun) = comp.suspended_run {
                    if let Some(thread) = self.threads.get_mut(tid) {
                        thread.last_run_id = Some(srun.run_id);
                    }
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: Some(srun.trigger_command_id),
                        run_id: Some(srun.run_id),
                        step_id: Some(srun.step_id),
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
                        thread_id: tid.clone(),
                        command_id: Some(prompt.command_id),
                        run_id: None,
                        step_id: None,
                        payload: RuntimeEventPayload::RunSettled {
                            outcome: outcome.clone(),
                        },
                    });
                }
            }

            if let Some(thread) = self.threads.get_mut(tid) {
                thread.last_run_outcome = Some(outcome.clone());
                thread.status = if ephemeral_child {
                    ThreadStatus::Closed
                } else {
                    ThreadStatus::Errored
                };
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if ephemeral_child {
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
            }
            return;
        }

        // 2. Interrupted PendingCreate: Durable child creation may have landed on disk ->
        //    emit idempotent DeleteThread via OrphanCleanupPending; Ephemeral child -> Closed.
        if original_status == ThreadStatus::PendingCreate {
            let outcome = RunOutcome::Interrupted {
                reason: "thread creation interrupted during runtime restore".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            if let Some(pc) = pending_create_snap
                && let Some(prompt) = pc.queued_prompt
            {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(prompt.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: outcome.clone(),
                    },
                });
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);

            if persistence_mode == PersistenceMode::Durable && !self.owner_fenced {
                self.emit_orphan_delete_thread(tid, 0, output);
            } else {
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = ThreadStatus::Closed;
                }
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
            }
            return;
        }

        // 3. OrphanCleanupPending: immediately emit DeleteThread to scrub disk orphan.
        if original_status == ThreadStatus::OrphanCleanupPending {
            let outcome = RunOutcome::Interrupted {
                reason: "orphan cleanup interrupted during runtime restore".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if persistence_mode == PersistenceMode::Durable && !self.owner_fenced {
                self.emit_orphan_delete_thread(tid, 0, output);
            } else {
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = ThreadStatus::Closed;
                }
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
            }
            return;
        }

        // 4. Closing: converge deterministically to Closed (preserving honest watermarks).
        if original_status == ThreadStatus::Closing {
            let outcome = RunOutcome::Interrupted {
                reason: "thread closed during runtime restore".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.status = ThreadStatus::Closed;
            }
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
            return;
        }

        // 5. Loading: never auto-replay LoadThread; settle pending prompt as Interrupted(None).
        if original_status == ThreadStatus::Loading {
            let outcome = RunOutcome::Interrupted {
                reason: "thread load interrupted during runtime restore".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            if let Some(prompt) = pending_load_prompt {
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(prompt.command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: outcome.clone(),
                    },
                });
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if let Some(thread) = self.threads.get_mut(tid) {
                if ephemeral_child {
                    thread.status = ThreadStatus::Closed;
                } else {
                    thread.status = ThreadStatus::Idle;
                    thread.loaded = false;
                }
            }
            if ephemeral_child {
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
            }
            return;
        }

        // 6. Active Run / WaitingApproval (dual branch):
        if let Some(run_snap) = active_run_snap {
            let mut batch_opt = run_snap.tool_batch.map(ToolBatch::from_snapshot);
            let is_quiescent_approval = !ephemeral_child
                && !self.owner_fenced
                && batch_opt.as_ref().is_some_and(|b| {
                    b.is_purely_quiescent_waiting_approval(
                        persisted_watermark,
                        run_snap.has_in_flight_model,
                    )
                });

            if is_quiescent_approval {
                let mut batch = batch_opt.take().expect("quiescent approval batch");
                let recovery = batch.recover_quiescent_approvals(
                    crate::tool_batch::BatchExecContext {
                        runtime_incarnation: self.runtime_incarnation,
                        thread_id: tid,
                        run_id: run_snap.run_id,
                        step_id: run_snap.step_id,
                    },
                    now,
                    restore_policy,
                    &mut self.counters,
                );
                match recovery {
                    QuiescentApprovalRecovery::Preserved {
                        dispatches,
                        events,
                        wal_entries,
                    } => {
                        self.append_durable_wal_entry_kinds(
                            tid,
                            Some(run_snap.run_id),
                            Some(run_snap.step_id),
                            wal_entries,
                            now,
                        );
                        for payload in events {
                            output.events.push(RuntimeEvent {
                                runtime_incarnation: self.runtime_incarnation,
                                logical_time: now,
                                durability: DurabilityClass::Durable,
                                thread_id: tid.clone(),
                                command_id: Some(run_snap.trigger_command_id.clone()),
                                run_id: Some(run_snap.run_id),
                                step_id: Some(run_snap.step_id),
                                payload,
                            });
                        }
                        for dispatched in dispatches {
                            let op_id = dispatched.operation.operation_id();
                            let kind = dispatched.operation.kind();
                            self.record_issued_op(
                                op_id,
                                IssuedOperationRecord::active(kind, tid.clone())
                                    .with_run_step(Some(run_snap.run_id), Some(run_snap.step_id))
                                    .with_call_id(Some(dispatched.call_id))
                                    .with_approval_deadline(dispatched.approval_deadline),
                            );
                            output.operations.push(dispatched.operation);
                        }
                        let restored_run = ActiveRun {
                            run_id: run_snap.run_id,
                            step_id: run_snap.step_id,
                            trigger_command_id: run_snap.trigger_command_id,
                            phase: RunPhase::AwaitTools,
                            holds_slot: false,
                            attempt: run_snap.attempt,
                            overflow_compactions: run_snap.overflow_compactions,
                            active_model_op_id: None,
                            model_deadline: None,
                            run_timeout: match run_snap.run_timeout_remaining_ms {
                                Some(remaining_ms) => RunTimeoutState::Paused { remaining_ms },
                                None => RunTimeoutState::None,
                            },
                            retry_at: None,
                            needs_model_dispatch: false,
                            tool_batch: Some(batch),
                            pending_steers: run_snap
                                .pending_steers
                                .into_iter()
                                .map(|q| QueuedUserInput {
                                    command_id: q.command_id,
                                    content: q.content,
                                })
                                .collect(),
                            pending_follow_ups: run_snap
                                .pending_follow_ups
                                .into_iter()
                                .map(|q| QueuedUserInput {
                                    command_id: q.command_id,
                                    content: q.content,
                                })
                                .collect(),
                        };
                        if let Some(thread) = self.threads.get_mut(tid) {
                            thread.status = ThreadStatus::WaitingApproval;
                            thread.active_run = Some(restored_run);
                        }
                    }
                    QuiescentApprovalRecovery::ExpiredAndSettled {
                        events,
                        wal_entries,
                        reason,
                    } => {
                        self.append_durable_wal_entry_kinds(
                            tid,
                            Some(run_snap.run_id),
                            Some(run_snap.step_id),
                            wal_entries,
                            now,
                        );
                        for payload in events {
                            output.events.push(RuntimeEvent {
                                runtime_incarnation: self.runtime_incarnation,
                                logical_time: now,
                                durability: DurabilityClass::Durable,
                                thread_id: tid.clone(),
                                command_id: Some(run_snap.trigger_command_id.clone()),
                                run_id: Some(run_snap.run_id),
                                step_id: Some(run_snap.step_id),
                                payload,
                            });
                        }
                        let _ = self.commit_tool_batch_to_transcript(
                            RunStepContext {
                                thread_id: tid,
                                run_id: run_snap.run_id,
                                step_id: run_snap.step_id,
                                trigger_cmd: &run_snap.trigger_command_id,
                                now,
                            },
                            batch,
                            output,
                        );
                        let outcome = RunOutcome::Interrupted {
                            reason,
                            side_effect_status: SideEffectStatus::None,
                        };
                        if let Some(thread) = self.threads.get_mut(tid) {
                            thread.status = ThreadStatus::Errored;
                            thread.last_run_id = Some(run_snap.run_id);
                            thread.last_run_outcome = Some(outcome.clone());
                        }
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(run_snap.trigger_command_id),
                            run_id: Some(run_snap.run_id),
                            step_id: Some(run_snap.step_id),
                            payload: RuntimeEventPayload::RunSettled {
                                outcome: outcome.clone(),
                            },
                        });
                        self.settle_thread_queued_prompts(tid, outcome, now, output);
                    }
                }
                return;
            }

            // Non-quiescent crash / half-crashed mixed shared batch / Ephemeral child crash:
            // settle unfinished work honestly with zero replay.
            let reason = "interrupted during runtime restore";
            let mut aggregate_se = SideEffectStatus::None;
            if let Some(mut batch) = batch_opt {
                let settle = batch.settle_for_restore(persisted_watermark, reason);
                self.append_durable_wal_entry_kinds(
                    tid,
                    Some(run_snap.run_id),
                    Some(run_snap.step_id),
                    settle.wal_entries,
                    now,
                );
                for payload in settle.events {
                    output.events.push(RuntimeEvent {
                        runtime_incarnation: self.runtime_incarnation,
                        logical_time: now,
                        durability: DurabilityClass::Durable,
                        thread_id: tid.clone(),
                        command_id: Some(run_snap.trigger_command_id.clone()),
                        run_id: Some(run_snap.run_id),
                        step_id: Some(run_snap.step_id),
                        payload,
                    });
                }
                aggregate_se = settle.aggregate_side_effect_status;
                let _ = self.commit_tool_batch_to_transcript(
                    RunStepContext {
                        thread_id: tid,
                        run_id: run_snap.run_id,
                        step_id: run_snap.step_id,
                        trigger_cmd: &run_snap.trigger_command_id,
                        now,
                    },
                    batch,
                    output,
                );
            }
            let outcome = RunOutcome::Interrupted {
                reason: reason.to_string(),
                side_effect_status: aggregate_se,
            };
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.status = if ephemeral_child {
                    ThreadStatus::Closed
                } else {
                    ThreadStatus::Errored
                };
                thread.last_run_id = Some(run_snap.run_id);
                thread.last_run_outcome = Some(outcome.clone());
            }
            output.events.push(RuntimeEvent {
                runtime_incarnation: self.runtime_incarnation,
                logical_time: now,
                durability: DurabilityClass::Durable,
                thread_id: tid.clone(),
                command_id: Some(run_snap.trigger_command_id),
                run_id: Some(run_snap.run_id),
                step_id: Some(run_snap.step_id),
                payload: RuntimeEventPayload::RunSettled {
                    outcome: outcome.clone(),
                },
            });
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if ephemeral_child {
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
            }
            return;
        }

        // 7. Legacy/synthetic snapshots without active_run payload:
        match original_status {
            ThreadStatus::Running => {
                let outcome = RunOutcome::Interrupted {
                    reason: "interrupted during runtime restore".to_string(),
                    side_effect_status: SideEffectStatus::None,
                };
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = if ephemeral_child {
                        ThreadStatus::Closed
                    } else {
                        ThreadStatus::Errored
                    };
                    thread.last_run_outcome = Some(outcome.clone());
                }
                self.settle_thread_queued_prompts(tid, outcome, now, output);
                if ephemeral_child {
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
                }
            }
            ThreadStatus::WaitingApproval => {
                if ephemeral_child {
                    if let Some(thread) = self.threads.get_mut(tid) {
                        thread.status = ThreadStatus::Closed;
                    }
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
                } else if restore_policy == RestorePolicy::ExpireApprovals {
                    if let Some(thread) = self.threads.get_mut(tid) {
                        thread.status = ThreadStatus::Errored;
                    }
                }
            }
            ThreadStatus::Closed => {
                let outcome = RunOutcome::Interrupted {
                    reason: "thread closed during runtime restore".to_string(),
                    side_effect_status: SideEffectStatus::None,
                };
                self.settle_thread_queued_prompts(tid, outcome, now, output);
            }
            ThreadStatus::Idle | ThreadStatus::WaitingInput | ThreadStatus::Errored => {}
            ThreadStatus::PendingCreate
            | ThreadStatus::Loading
            | ThreadStatus::WaitingAgents
            | ThreadStatus::Compacting
            | ThreadStatus::Closing
            | ThreadStatus::OrphanCleanupPending => {}
        }
    }

    pub(super) fn recover_thread_wait(
        &mut self,
        tid: &ThreadId,
        wait_snap: Option<ActiveWaitSnapshot>,
        run_snap: Option<ActiveRunSnapshot>,
        now: LogicalTime,
        output: &mut StepOutput,
    ) {
        let Some((persistence_mode, is_child, persisted_watermark)) =
            self.threads.get(tid).map(|t| {
                (
                    t.persistence_mode,
                    t.parent_thread_id.is_some(),
                    t.persisted_watermark,
                )
            })
        else {
            return;
        };
        let ephemeral_child = persistence_mode == PersistenceMode::Ephemeral && is_child;

        let Some(wait) = wait_snap else {
            let outcome = RunOutcome::Interrupted {
                reason: "wait interrupted during runtime restore".to_string(),
                side_effect_status: SideEffectStatus::None,
            };
            if let Some(thread) = self.threads.get_mut(tid) {
                thread.status = if ephemeral_child {
                    ThreadStatus::Closed
                } else if run_snap.is_some() {
                    ThreadStatus::Errored
                } else {
                    ThreadStatus::Idle
                };
            }
            self.settle_thread_queued_prompts(tid, outcome, now, output);
            if ephemeral_child {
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
            }
            return;
        };

        let result = self.build_wait_result_from_targets(
            &wait.targets,
            wait.mode,
            WaitOutcomeStatus::Recovered,
        );
        match wait.source {
            WaitSourceSnapshot::Command { command_id } => {
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = if ephemeral_child {
                        ThreadStatus::Closed
                    } else {
                        ThreadStatus::Idle
                    };
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(command_id),
                    run_id: None,
                    step_id: None,
                    payload: RuntimeEventPayload::WaitCompleted {
                        call_id: None,
                        result,
                    },
                });
                if ephemeral_child {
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
                }
            }
            WaitSourceSnapshot::ToolCall {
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
                    thread_id: tid.clone(),
                    command_id: Some(trigger_command_id.clone()),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::WaitCompleted {
                        call_id: Some(call_id),
                        result,
                    },
                });

                let mut aggregate_se = SideEffectStatus::None;
                if let Some(batch_snap) = run_snap.and_then(|r| r.tool_batch) {
                    let mut batch = ToolBatch::from_snapshot(batch_snap);
                    if let Some(wait_ev) =
                        batch.complete_collab_ok(call_index, result_json, SideEffectStatus::None)
                    {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(trigger_command_id.clone()),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload: wait_ev,
                        });
                    }
                    let settle = batch.settle_for_restore(
                        persisted_watermark,
                        "interrupted during runtime restore",
                    );
                    self.append_durable_wal_entry_kinds(
                        tid,
                        Some(run_id),
                        Some(step_id),
                        settle.wal_entries,
                        now,
                    );
                    for payload in settle.events {
                        output.events.push(RuntimeEvent {
                            runtime_incarnation: self.runtime_incarnation,
                            logical_time: now,
                            durability: DurabilityClass::Durable,
                            thread_id: tid.clone(),
                            command_id: Some(trigger_command_id.clone()),
                            run_id: Some(run_id),
                            step_id: Some(step_id),
                            payload,
                        });
                    }
                    aggregate_se = settle.aggregate_side_effect_status;
                    let _ = self.commit_tool_batch_to_transcript(
                        RunStepContext {
                            thread_id: tid,
                            run_id,
                            step_id,
                            trigger_cmd: &trigger_command_id,
                            now,
                        },
                        batch,
                        output,
                    );
                }

                let outcome = RunOutcome::Interrupted {
                    reason: "interrupted during runtime restore (wait recovered)".to_string(),
                    side_effect_status: aggregate_se,
                };
                if let Some(thread) = self.threads.get_mut(tid) {
                    thread.status = if ephemeral_child {
                        ThreadStatus::Closed
                    } else {
                        ThreadStatus::Errored
                    };
                    thread.last_run_id = Some(run_id);
                    thread.last_run_outcome = Some(outcome.clone());
                }
                output.events.push(RuntimeEvent {
                    runtime_incarnation: self.runtime_incarnation,
                    logical_time: now,
                    durability: DurabilityClass::Durable,
                    thread_id: tid.clone(),
                    command_id: Some(trigger_command_id),
                    run_id: Some(run_id),
                    step_id: Some(step_id),
                    payload: RuntimeEventPayload::RunSettled {
                        outcome: outcome.clone(),
                    },
                });
                self.settle_thread_queued_prompts(tid, outcome, now, output);
                if ephemeral_child {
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
                }
            }
        }
    }
}
