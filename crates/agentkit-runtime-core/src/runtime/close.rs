//! `RuntimeCommand::CloseThread` and the `close_agent` tool: strict parent-before-child
//! teardown that lands every affected `Thread` directly in `ThreadStatus::Closed` within the
//! same `step()`.

use super::*;

impl Runtime {
    /// BFS order over `root` and all of its descendants: every parent precedes its children,
    /// siblings ordered deterministically by `ThreadId`.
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
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> Result<(), CoreError> {
        let (affected, _) = self.close_subtree_parent_before_child(
            &cmd.thread_id,
            Some(cmd.command_id.clone()),
            Some("thread closed".to_string()),
            now,
            proofs,
            output,
        );
        if affected.is_empty() {
            return Err(CoreError::ThreadClosed {
                thread_id: cmd.thread_id,
                status: ThreadStatus::Closed,
            });
        }
        Ok(())
    }

    /// Single authoritative parent-before-child close workflow shared by `RuntimeCommand::CloseThread`
    /// and core-intercepted `close_agent`.
    ///
    /// Strictly follows parent-before-child BFS order across the target subtree:
    /// 1. Stop admission and clear pending waits / queued prompts / child notices
    /// 2. Abort active runs and cancel active operations (parent before child before grandchild)
    /// 3. Transition each `Thread` directly to `Closed`, emitting `ThreadClosed`
    /// 4. Wake surviving ancestor waiters only after the entire subtree has transitioned so
    ///    `WaitTargetSnapshot`s observe consistent post-close statuses.
    ///
    /// Closed `Thread`s stay in the graph forever (their IDs are never reused). Returns
    /// `(affected_thread_ids_in_parent_before_child_order, released_any_slot)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn close_subtree_parent_before_child(
        &mut self,
        root_target: &ThreadId,
        command_id: Option<CommandId>,
        reason: Option<String>,
        now: LogicalTime,
        proofs: NeverStartedProofs<'_>,
        output: &mut StepOutput,
    ) -> (Vec<ThreadId>, bool) {
        let targets = self.collect_subtree_parent_first(root_target);
        let close_reason = reason.unwrap_or_else(|| "thread closed".to_string());
        let mut affected = Vec::new();
        let mut newly_closed = Vec::new();
        let mut released_any_slot = false;

        for tid in targets {
            let already_closed = self
                .threads
                .get(&tid)
                .is_none_or(|t| t.status == ThreadStatus::Closed);
            if already_closed {
                continue;
            }
            affected.push(tid.clone());

            self.remove_slot_waiter(&tid);
            let (active_wait, active_compaction, active_run) = {
                let Some(thread) = self.threads.get_mut(&tid) else {
                    continue;
                };
                thread.pending_child_notices.clear();
                let active_wait = thread.active_wait.take();
                let active_compaction = thread.active_compaction.take();
                let active_run = thread.active_run.take();
                thread.status = ThreadStatus::Closed;
                (active_wait, active_compaction, active_run)
            };

            if let Some(wait) = active_wait {
                self.emit_aborted_wait_event(&tid, &wait, WaitOutcomeStatus::Aborted, now, output);
            }
            if let Some(comp) = active_compaction {
                self.cancel_compaction_for_close(&tid, comp, &close_reason, now, output);
            }
            if let Some(run) = active_run {
                if run.holds_slot {
                    released_any_slot = true;
                }
                self.cancel_and_settle_aborted_run(
                    &tid,
                    run,
                    Some(close_reason.clone()),
                    now,
                    proofs,
                    output,
                );
            }
            // Prompts queued on this thread were reported `Admitted` when they were queued.
            self.settle_thread_queued_prompts(
                &tid,
                RunOutcome::Aborted {
                    reason: Some(close_reason.clone()),
                    side_effect_status: SideEffectStatus::None,
                },
                now,
                output,
            );

            output.events.push(self.durable_event(
                tid.clone(),
                command_id.clone(),
                None,
                None,
                now,
                RuntimeEventPayload::ThreadClosed,
            ));
            newly_closed.push(tid);
        }

        for tid in newly_closed {
            self.on_thread_became_wakeable(&tid, None, now, output);
        }

        (affected, released_any_slot)
    }
}
