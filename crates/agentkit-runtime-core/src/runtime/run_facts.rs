//! Bounded per-Run fact accumulation across steps, batches, checkpoints, and recovery.
//!
//! Live facts are kept in a small map keyed by `(ThreadId, RunId)` and pruned at the end of
//! every step to at most one entry per active, compaction-suspended, or last-settled Run. A
//! finished call therefore contributes only to fixed-width counters, never to a growing list of
//! call identities in the checkpoint.

use super::*;
use crate::checkpoint::{CheckpointRunFacts, RunFactScope, ThreadCheckpoint};

impl Runtime {
    /// Applies this step's first-settlement `CallFact`s, attaches the cumulative facts to every
    /// `RunSettled` event, emits one `RunFactUpdate` per touched Run, and drops stale entries.
    pub(super) fn finalize_run_facts(&mut self, output: &mut StepOutput) {
        let mut touched: BTreeSet<(ThreadId, RunId)> = BTreeSet::new();
        let mut terminal: BTreeSet<(ThreadId, RunId)> = BTreeSet::new();

        // Runs that start and settle in the same step (for example finalization) have no
        // CallFact, but still need an explicit empty complete summary.
        for event in &output.events {
            match &event.payload {
                RuntimeEventPayload::RunStarted { .. } => {
                    if let Some(run_id) = event.run_id {
                        let key = (event.thread_id.clone(), run_id);
                        self.run_facts
                            .entry(key.clone())
                            .or_insert_with(RunFacts::complete);
                        touched.insert(key);
                    }
                }
                RuntimeEventPayload::RunSettled { .. } => {
                    if let Some(run_id) = event.run_id {
                        let key = (event.thread_id.clone(), run_id);
                        touched.insert(key.clone());
                        terminal.insert(key);
                    }
                }
                _ => {}
            }
        }

        // Each CallFact is a first-settlement fact emitted once by the tool batch. Count it in
        // the Run named by its stable CallRef; an entry restored without history starts legacy.
        for fact in &output.call_facts {
            let Ok(run_num) = fact.call.run_id.parse::<u64>() else {
                continue;
            };
            let key = (ThreadId::new(fact.call.thread_id.clone()), RunId(run_num));
            let facts = self
                .run_facts
                .entry(key.clone())
                .or_insert_with(RunFacts::legacy_partial);
            facts.record_call_fact(fact);
            touched.insert(key);
        }

        // Fill every RunSettled event whose Run has facts available. Events for unstarted
        // queued Prompts carry `run_id = None` and keep `run_facts = None`.
        for event in &mut output.events {
            if let RuntimeEventPayload::RunSettled { run_facts, .. } = &mut event.payload
                && run_facts.is_none()
                && let Some(run_id) = event.run_id
                && let Some(facts) = self
                    .run_facts
                    .get(&(event.thread_id.clone(), run_id))
            {
                *run_facts = Some(*facts);
            }
        }

        output.run_fact_updates = touched
            .into_iter()
            .filter_map(|key| {
                self.run_facts.get(&key).map(|facts| RunFactUpdate {
                    thread_id: key.0.clone(),
                    run_id: key.1,
                    terminal: terminal.contains(&key),
                    facts: *facts,
                })
            })
            .collect();

        // Bound stored facts to what the views and checkpoints can reference.
        let mut keep: BTreeSet<(ThreadId, RunId)> = BTreeSet::new();
        for (thread_id, thread) in &self.threads {
            if let Some(run) = &thread.active_run {
                keep.insert((thread_id.clone(), run.run_id));
            }
            if let Some(run) = thread
                .active_compaction
                .as_ref()
                .and_then(|compaction| compaction.suspended_run.as_ref())
            {
                keep.insert((thread_id.clone(), run.run_id));
            }
            if thread.last_run_outcome.is_some()
                && let Some(run_id) = thread.last_run_id
            {
                keep.insert((thread_id.clone(), run_id));
            }
        }
        self.run_facts.retain(|key, _| keep.contains(key));
    }

    /// Restores live facts from a v3 sidecar. Runs without a saved summary (legacy v2 bodies or
    /// older v3 checkpoints) start marked `legacy_partial` instead of pretending completeness.
    pub(super) fn seed_recovered_run_facts(
        thread_checkpoints: &[ThreadCheckpoint],
        saved: &[CheckpointRunFacts],
    ) -> BTreeMap<(ThreadId, RunId), RunFacts> {
        let mut map = BTreeMap::new();
        for thread in thread_checkpoints {
            let mut runs = Vec::new();
            if let Some(run) = &thread.active_run {
                runs.push((run.run_id, RunFactScope::Active));
            }
            if let Some(run) = thread
                .active_compaction
                .as_ref()
                .and_then(|compaction| compaction.suspended_run.as_ref())
            {
                runs.push((run.run_id, RunFactScope::CompactionSuspended));
            }
            if thread.last_run_outcome.is_some()
                && let Some(run_id) = thread.last_run_id
            {
                runs.push((run_id, RunFactScope::LastTerminal));
            }
            for (run_id, scope) in runs {
                let facts = saved
                    .iter()
                    .find(|entry| {
                        entry.thread_id == thread.thread_id
                            && entry.run_id == run_id
                            && entry.scope == scope
                    })
                    .map(|entry| entry.facts)
                    .unwrap_or_else(RunFacts::legacy_partial);
                map.insert((thread.thread_id.clone(), run_id), facts);
            }
        }
        map
    }

    /// Collects the bounded active/suspended/last-terminal facts for a v3 checkpoint sidecar.
    pub(super) fn collect_checkpoint_run_facts(&self) -> Vec<CheckpointRunFacts> {
        let mut out = Vec::new();
        for (thread_id, thread) in &self.threads {
            let mut push = |run_id: RunId, scope: RunFactScope| {
                let facts = self
                    .run_facts
                    .get(&(thread_id.clone(), run_id))
                    .copied()
                    .unwrap_or_else(RunFacts::legacy_partial);
                out.push(CheckpointRunFacts {
                    thread_id: thread_id.clone(),
                    run_id,
                    scope,
                    facts,
                });
            };
            if let Some(run) = &thread.active_run {
                push(run.run_id, RunFactScope::Active);
            }
            if let Some(run) = thread
                .active_compaction
                .as_ref()
                .and_then(|compaction| compaction.suspended_run.as_ref())
            {
                push(run.run_id, RunFactScope::CompactionSuspended);
            }
            if thread.last_run_outcome.is_some()
                && let Some(run_id) = thread.last_run_id
            {
                push(run_id, RunFactScope::LastTerminal);
            }
        }
        out
    }

    /// `(last_terminal, active, compaction_suspended)` facts used to project a `ThreadView`.
    pub(super) fn thread_run_facts(
        &self,
        thread_id: &ThreadId,
    ) -> (Option<RunFacts>, Option<RunFacts>, Option<RunFacts>) {
        let Some(thread) = self.threads.get(thread_id) else {
            return (None, None, None);
        };
        let active = thread.active_run.as_ref().and_then(|run| {
            self.run_facts
                .get(&(thread_id.clone(), run.run_id))
                .copied()
        });
        let suspended = thread
            .active_compaction
            .as_ref()
            .and_then(|compaction| compaction.suspended_run.as_ref())
            .and_then(|run| {
                self.run_facts
                    .get(&(thread_id.clone(), run.run_id))
                    .copied()
            });
        let last = if thread.last_run_outcome.is_some() {
            thread.last_run_id.and_then(|run_id| {
                self.run_facts
                    .get(&(thread_id.clone(), run_id))
                    .copied()
            })
        } else {
            None
        };
        (last, active, suspended)
    }
}
