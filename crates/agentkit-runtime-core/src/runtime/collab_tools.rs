//! Execution of the built-in sequential collab tools: `spawn_agent`, `wait_agents`, and
//! `close_agent`.
//!
//! `spawn_agent` creates its child `Thread` synchronously inside the same `step()`: the
//! `ThreadHeader` goes to `StepOutput::new_threads` and every seed entry to
//! `StepOutput::new_entries`, so the caller commits child creation atomically with the parent
//! step and no half-created thread can survive a crash.

use super::*;

impl Runtime {
    pub(super) fn execute_collab_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> CollabActionProgress {
        match action.kind {
            BuiltInCollabKind::SpawnAgent => self.execute_spawn_agent_action(ctx, action, output),
            BuiltInCollabKind::WaitAgents => self.execute_wait_agents_action(ctx, action, output),
            BuiltInCollabKind::CloseAgent => {
                self.execute_close_agent_action(ctx, action, proofs, output)
            }
        }
    }

    fn execute_close_agent_action(
        &mut self,
        ctx: RunStepContext<'_>,
        action: PendingCollabAction,
        proofs: NeverStartedProofs<'_>,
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

        if target_status == ThreadStatus::Closed {
            self.finish_collab_tool_err(
                ctx,
                action.call_index,
                "thread_closed",
                format!("thread {} is already closed", args.thread_id),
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
            proofs,
            output,
        );

        let tool_payload = json!({
            "thread_id": args.thread_id.as_str(),
            "status": ThreadStatus::Closed,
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
        let parent_id = ctx.thread_id.clone();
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
        let parent_depth = self.threads.get(&parent_id).map_or(0, |t| t.depth);
        let child_depth = parent_depth.saturating_add(1);
        if usize::try_from(child_depth).unwrap_or(usize::MAX) > self.config.max_depth {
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

        let live_children = self.live_child_count(&parent_id);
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
                .get_mut(&parent_id)
                .and_then(|t| t.active_run.as_mut())
                .and_then(|r| r.tool_batch.as_mut())
            {
                batch.request_collab_approval(action.call_index, spec);
            }
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        // Fork copies the parent's in-memory active context window (already trimmed to the
        // latest Compaction barrier), cut back to complete atomic assistant-tool groups.
        let spawn_plan = self.threads.get(&parent_id).map(|p| {
            let assistant_entry_id = p
                .active_run
                .as_ref()
                .and_then(|r| r.tool_batch.as_ref())
                .and_then(|b| b.assistant_entry_id);
            let (seed, fork_leaf_id) = if args.mode == SpawnMode::Fork {
                let seed = extract_safe_fork_seed(&p.transcript, assistant_entry_id);
                let pre_assistant_leaf = assistant_entry_id.and_then(|stop| {
                    p.transcript
                        .iter()
                        .position(|e| e.entry_id >= stop)
                        .and_then(|idx| idx.checked_sub(1))
                        .and_then(|idx| p.transcript.get(idx))
                        .map(|e| e.entry_id)
                });
                let fork_leaf_id = seed.last().map(|e| e.entry_id).or(pre_assistant_leaf);
                (seed, fork_leaf_id)
            } else {
                (Vec::new(), None)
            };
            (p.system_prompt.clone(), seed, fork_leaf_id)
        });
        let Some((parent_system_prompt, mut seed_entries, fork_leaf_id)) = spawn_plan else {
            return CollabActionProgress::Suspended {
                released_slot: false,
            };
        };
        let forked_from = fork_leaf_id.map(|leaf| (parent_id.clone(), leaf));

        let child_system_prompt = match args.system_prompt {
            Some(sp_text) => {
                let next_ver = if args.mode == SpawnMode::Fork {
                    parent_system_prompt.as_ref().map_or(1, |sp| sp.version + 1)
                } else {
                    1
                };
                let system_prompt = SystemPrompt::with_version(sp_text, next_ver);
                let entry_id = self.counters.alloc_entry_id();
                let parent_entry_id = seed_entries.last().map(|e| e.entry_id);
                seed_entries.push(TranscriptEntry {
                    entry_id,
                    parent_entry_id,
                    logical_time: ctx.now,
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::SystemPrompt {
                        system_prompt: system_prompt.clone(),
                    },
                });
                Some(system_prompt)
            }
            None => {
                if args.mode == SpawnMode::Fork {
                    parent_system_prompt
                } else {
                    self.config.default_system_prompt.clone()
                }
            }
        };
        // Copied entries keep their original `entry_id`s under the child's id. A Fork seed
        // explicitly retains its window start so recovery can prove the first copied entry
        // was not dropped; a parent window compacted before the copy keeps that compacted
        // start here even if the parent compacts again later.
        let fork_window_start = if args.mode == SpawnMode::Fork {
            seed_entries.first().map(|e| e.entry_id)
        } else {
            None
        };
        let child_id = self.alloc_unique_child_thread_id(&parent_id);
        let suppress_notify = args
            .suppress_parent_notify
            .unwrap_or(self.config.suppress_parent_notify);
        for entry in &seed_entries {
            output.new_entries.push(ThreadEntryDelta {
                thread_id: child_id.clone(),
                entry: entry.clone(),
            });
        }
        self.known_thread_ids.insert(child_id.clone());
        let mut child_state = ThreadState::new(
            child_id.clone(),
            Some(parent_id.clone()),
            forked_from.clone(),
            child_depth,
            ctx.now,
            child_system_prompt,
            seed_entries,
            suppress_notify,
        );
        child_state.active_from_entry_id = fork_window_start;
        self.threads.insert(child_id.clone(), child_state);
        output.new_threads.push(ThreadHeader {
            thread_id: child_id.clone(),
            parent_thread_id: Some(parent_id.clone()),
            forked_from,
            depth: child_depth,
            created_at: ctx.now,
        });
        output.events.push(self.durable_event(
            child_id.clone(),
            Some(ctx.trigger_cmd.clone()),
            None,
            None,
            ctx.now,
            RuntimeEventPayload::ThreadSpawned {
                parent_thread_id: parent_id.clone(),
                child_thread_id: child_id.clone(),
                mode: args.mode,
            },
        ));

        // Start the opening task (a Runtime-synthesized Prompt, never a client command).
        let spawned_run = if let Some(task_text) = args.task {
            let cmd = PromptCommand::text(
                CommandId::new(format!("spawn:{parent_id}:{}", action.call_id)),
                child_id.clone(),
                task_text,
            );
            self.start_or_settle_prompt(cmd, ctx.now, output);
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
            output.events.push(self.durable_event(
                waiter_id.clone(),
                Some(ctx.trigger_cmd.clone()),
                Some(ctx.run_id),
                Some(ctx.step_id),
                ctx.now,
                RuntimeEventPayload::WaitCompleted {
                    call_id: Some(action.call_id.clone()),
                    result,
                },
            ));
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
            output.events.push(self.durable_event(
                waiter_id.clone(),
                Some(ctx.trigger_cmd.clone()),
                Some(ctx.run_id),
                Some(ctx.step_id),
                ctx.now,
                RuntimeEventPayload::WaitCompleted {
                    call_id: Some(action.call_id.clone()),
                    result,
                },
            ));
            self.finish_collab_tool_ok(
                ctx,
                action.call_index,
                result_json,
                SideEffectStatus::None,
                output,
            );
            return CollabActionProgress::ReAdvance { spawned_run: false };
        }

        // Suspend parent into WaitingAgents and release the concurrency slot so subagents never deadlock.
        let released_slot = {
            let Some(thread) = self.threads.get_mut(waiter_id) else {
                return CollabActionProgress::Suspended {
                    released_slot: false,
                };
            };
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
            let Some(run) = thread.active_run.as_mut() else {
                return CollabActionProgress::Suspended {
                    released_slot: false,
                };
            };
            let released_slot = run.holds_slot;
            run.holds_slot = false;
            if let Some(batch) = run.tool_batch.as_mut() {
                batch.set_collab_waiting_agents(action.call_index);
            }
            released_slot
        };
        // The waiter's status, wait, and slot ownership moved; only a Transient event announces it.
        self.unobserved_mutation = true;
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
        CollabActionProgress::Suspended { released_slot }
    }

    fn finish_collab_tool_ok(
        &mut self,
        ctx: RunStepContext<'_>,
        call_index: usize,
        content: Value,
        side_effect_status: SideEffectStatus,
        output: &mut StepOutput,
    ) {
        let settlement = self
            .threads
            .get_mut(ctx.thread_id)
            .and_then(|t| t.active_run.as_mut())
            .and_then(|r| r.tool_batch.as_mut())
            .and_then(|b| b.complete_collab_ok(call_index, content, side_effect_status));
        if let Some(settlement) = settlement {
            output.call_facts.push(settlement.fact);
            output.events.push(self.durable_event(
                ctx.thread_id.clone(),
                Some(ctx.trigger_cmd.clone()),
                Some(ctx.run_id),
                Some(ctx.step_id),
                ctx.now,
                settlement.event,
            ));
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
        let settlement = self
            .threads
            .get_mut(ctx.thread_id)
            .and_then(|t| t.active_run.as_mut())
            .and_then(|r| r.tool_batch.as_mut())
            .and_then(|b| b.complete_collab_err(call_index, code, message, side_effect_status));
        if let Some(settlement) = settlement {
            output.call_facts.push(settlement.fact);
            output.events.push(self.durable_event(
                ctx.thread_id.clone(),
                Some(ctx.trigger_cmd.clone()),
                Some(ctx.run_id),
                Some(ctx.step_id),
                ctx.now,
                settlement.event,
            ));
        }
    }
}
