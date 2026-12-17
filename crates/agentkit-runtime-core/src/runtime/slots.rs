//! Main and sub-agent run concurrency-slot bookkeeping (FIFO wait queues).

use super::*;

impl Runtime {
    pub(super) fn enqueue_slot_waiter(&mut self, thread_id: ThreadId, is_sub: bool) {
        let queue = if is_sub {
            &mut self.sub_slot_queue
        } else {
            &mut self.main_slot_queue
        };
        if !queue.iter().any(|existing| existing == &thread_id) {
            queue.push_back(thread_id);
        }
    }

    pub(super) fn remove_slot_waiter(&mut self, thread_id: &ThreadId) {
        self.main_slot_queue.retain(|id| id != thread_id);
        self.sub_slot_queue.retain(|id| id != thread_id);
    }

    pub(super) fn active_slot_counts(&self) -> (usize, usize) {
        let mut active_main = 0usize;
        let mut active_sub = 0usize;
        for thread in self.threads.values() {
            if thread.status == ThreadStatus::Running
                && thread.active_run.as_ref().is_some_and(|r| r.holds_slot)
            {
                if thread.parent_thread_id.is_none() {
                    active_main += 1;
                } else {
                    active_sub += 1;
                }
            }
        }
        (active_main, active_sub)
    }

    /// Grants free concurrency slots to FIFO waiters. Returns `true` when at least one slot
    /// was granted (which moves phase, slot ownership, and the run-timeout deadline without
    /// emitting anything by itself). Also marks `unobserved_mutation` whenever any stale entry
    /// is popped from either queue so `StepOutput::state_changed` never under-reports.
    pub(super) fn grant_available_slots(&mut self, now: LogicalTime) -> bool {
        let (active_main, active_sub) = self.active_slot_counts();
        let (main_granted, main_popped) = drain_slot_queue(
            &mut self.main_slot_queue,
            &mut self.threads,
            false,
            active_main,
            self.config.max_active_main_runs,
            now,
        );
        let (sub_granted, sub_popped) = drain_slot_queue(
            &mut self.sub_slot_queue,
            &mut self.threads,
            true,
            active_sub,
            self.config.max_active_sub_runs,
            now,
        );

        let granted_any = main_granted || sub_granted;
        if main_popped || sub_popped || granted_any {
            self.unobserved_mutation = true;
        }
        granted_any
    }
}

fn drain_slot_queue(
    queue: &mut VecDeque<ThreadId>,
    threads: &mut BTreeMap<ThreadId, ThreadState>,
    expect_sub: bool,
    mut active: usize,
    limit: usize,
    now: LogicalTime,
) -> (bool, bool) {
    let mut granted_any = false;
    let mut popped_any = false;

    while let Some(tid) = queue.front() {
        let waiting = threads
            .get_mut(tid)
            .filter(|thread| {
                thread.parent_thread_id.is_some() == expect_sub
                    && thread.status == ThreadStatus::Running
            })
            .and_then(|thread| thread.active_run.as_mut())
            .filter(|run| !run.holds_slot && run.phase == RunPhase::AwaitingSlot);
        // Discard stale heads even at capacity, but never skip a valid FIFO waiter.
        if let Some(run) = waiting {
            if active >= limit {
                break;
            }
            grant_slot(run, now);
            active += 1;
            granted_any = true;
        }
        queue.pop_front();
        popped_any = true;
    }

    (granted_any, popped_any)
}

fn grant_slot(run: &mut ActiveRun, now: LogicalTime) {
    run.holds_slot = true;
    run.run_timeout.resume(now);
    if run.tool_batch.is_none() {
        run.phase = RunPhase::AwaitModel;
        run.needs_model_dispatch = true;
    } else {
        run.phase = RunPhase::AwaitTools;
    }
}
