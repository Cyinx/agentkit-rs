//! In-memory per-`Thread` state and its read-only / checkpoint projections.

use super::*;
use crate::checkpoint::{
    ActiveCompactionCheckpoint, ActiveRunCheckpoint, ActiveWaitCheckpoint,
    QueuedUserInputCheckpoint, RunTimeoutCheckpoint, ThreadCheckpoint, WaitSourceCheckpoint,
};

/// Identifies the `(thread, run, step)` a tool-batch helper is advancing.
#[derive(Clone, Copy)]
pub(super) struct RunStepContext<'a> {
    pub(super) thread_id: &'a ThreadId,
    pub(super) run_id: RunId,
    pub(super) step_id: StepId,
    pub(super) trigger_cmd: &'a CommandId,
    pub(super) now: LogicalTime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunTimeoutState {
    None,
    Active { deadline: LogicalTime },
    Paused { remaining_ms: u64 },
}

impl RunTimeoutState {
    pub(super) fn new_paused(run_timeout_ms: Option<u64>) -> Self {
        match run_timeout_ms {
            Some(ms) => Self::Paused { remaining_ms: ms },
            None => Self::None,
        }
    }

    pub(super) fn active_deadline(self) -> Option<LogicalTime> {
        match self {
            Self::Active { deadline } => Some(deadline),
            Self::None | Self::Paused { .. } => None,
        }
    }

    pub(super) fn pause(&mut self, now: LogicalTime) {
        if let Self::Active { deadline } = *self {
            let remaining_ms = deadline.as_millis().saturating_sub(now.as_millis());
            *self = Self::Paused { remaining_ms };
        }
    }

    pub(super) fn resume(&mut self, now: LogicalTime) {
        if let Self::Paused { remaining_ms } = *self {
            *self = Self::Active {
                deadline: now.saturating_add_millis(remaining_ms),
            };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CollabActionProgress {
    ReAdvance { spawned_run: bool },
    Suspended { released_slot: bool },
}

#[derive(Debug, Clone)]
pub(super) struct QueuedUserInput {
    pub(super) command_id: CommandId,
    pub(super) content: Vec<ContentBlock>,
}

#[derive(Debug, Clone)]
pub(super) struct ActiveRun {
    pub(super) run_id: RunId,
    pub(super) step_id: StepId,
    pub(super) trigger_command_id: CommandId,
    pub(super) phase: RunPhase,
    pub(super) holds_slot: bool,
    pub(super) attempt: u32,
    pub(super) overflow_compactions: u32,
    pub(super) active_model_op_id: Option<OperationId>,
    pub(super) model_deadline: Option<LogicalTime>,
    pub(super) run_timeout: RunTimeoutState,
    pub(super) retry_at: Option<LogicalTime>,
    pub(super) needs_model_dispatch: bool,
    pub(super) tool_batch: Option<ToolBatch>,
    pub(super) pending_steers: VecDeque<QueuedUserInput>,
    pub(super) pending_follow_ups: VecDeque<QueuedUserInput>,
}

impl ActiveRun {
    pub(super) fn to_checkpoint(&self) -> ActiveRunCheckpoint {
        ActiveRunCheckpoint {
            run_id: self.run_id,
            step_id: self.step_id,
            trigger_command_id: self.trigger_command_id.clone(),
            phase: self.phase,
            attempt: self.attempt,
            overflow_compactions: self.overflow_compactions,
            has_in_flight_model: self.active_model_op_id.is_some(),
            run_timeout: match self.run_timeout {
                RunTimeoutState::None => RunTimeoutCheckpoint::None,
                RunTimeoutState::Active { deadline } => RunTimeoutCheckpoint::Active { deadline },
                RunTimeoutState::Paused { remaining_ms } => {
                    RunTimeoutCheckpoint::Paused { remaining_ms }
                }
            },
            tool_batch: self.tool_batch.as_ref().map(ToolBatch::to_checkpoint),
            pending_steers: queued_inputs_to_checkpoint(self.pending_steers.iter()),
            pending_follow_ups: queued_inputs_to_checkpoint(self.pending_follow_ups.iter()),
        }
    }

    pub(super) fn from_checkpoint(checkpoint: ActiveRunCheckpoint) -> Self {
        Self {
            run_id: checkpoint.run_id,
            step_id: checkpoint.step_id,
            trigger_command_id: checkpoint.trigger_command_id,
            phase: checkpoint.phase,
            holds_slot: false,
            attempt: checkpoint.attempt,
            overflow_compactions: checkpoint.overflow_compactions,
            active_model_op_id: None,
            model_deadline: None,
            run_timeout: match checkpoint.run_timeout {
                RunTimeoutCheckpoint::None => RunTimeoutState::None,
                RunTimeoutCheckpoint::Active { deadline } => RunTimeoutState::Active { deadline },
                RunTimeoutCheckpoint::Paused { remaining_ms } => {
                    RunTimeoutState::Paused { remaining_ms }
                }
            },
            retry_at: None,
            needs_model_dispatch: false,
            tool_batch: checkpoint.tool_batch.map(ToolBatch::from_checkpoint),
            pending_steers: queued_inputs_from_checkpoint(checkpoint.pending_steers).into(),
            pending_follow_ups: queued_inputs_from_checkpoint(checkpoint.pending_follow_ups).into(),
        }
    }
}

fn queued_inputs_to_checkpoint<'a>(
    inputs: impl Iterator<Item = &'a QueuedUserInput>,
) -> Vec<QueuedUserInputCheckpoint> {
    inputs
        .map(|q| QueuedUserInputCheckpoint {
            command_id: q.command_id.clone(),
            content: q.content.clone(),
        })
        .collect()
}

fn queued_inputs_from_checkpoint(
    checkpoints: Vec<QueuedUserInputCheckpoint>,
) -> Vec<QueuedUserInput> {
    checkpoints
        .into_iter()
        .map(|q| QueuedUserInput {
            command_id: q.command_id,
            content: q.content,
        })
        .collect()
}

#[derive(Debug, Clone)]
pub(super) struct ActiveCompaction {
    pub(super) operation_id: OperationId,
    pub(super) source_leaf_id: EntryId,
    pub(super) context_hash: String,
    pub(super) reason: CompactionReason,
    pub(super) first_kept_entry_id: Option<EntryId>,
    pub(super) pinned_system_prompt: Option<SystemPrompt>,
    pub(super) trigger_command_id: Option<CommandId>,
    pub(super) deadline: Option<LogicalTime>,
    pub(super) suspended_run: Option<ActiveRun>,
    pub(super) queued_prompts: VecDeque<PromptCommand>,
    pub(super) return_status_on_idle: ThreadStatus,
}

#[derive(Debug, Clone)]
pub(super) struct ThreadState {
    pub(super) thread_id: ThreadId,
    pub(super) parent_thread_id: Option<ThreadId>,
    pub(super) forked_from: Option<(ThreadId, EntryId)>,
    pub(super) depth: u32,
    pub(super) created_at: LogicalTime,
    pub(super) status: ThreadStatus,
    pub(super) system_prompt: Option<SystemPrompt>,
    /// In-memory active context window: every entry from `active_from_entry_id` to `leaf_id`.
    pub(super) transcript: Vec<TranscriptEntry>,
    pub(super) active_from_entry_id: Option<EntryId>,
    pub(super) leaf_id: Option<EntryId>,
    pub(super) active_wait: Option<ActiveWait>,
    pub(super) pending_child_notices: VecDeque<ChildNotice>,
    pub(super) suppress_parent_notify: bool,
    pub(super) last_run_id: Option<RunId>,
    pub(super) last_run_outcome: Option<RunOutcome>,
    pub(super) active_run: Option<ActiveRun>,
    pub(super) active_compaction: Option<ActiveCompaction>,
    pub(super) queued_prompts: VecDeque<PromptCommand>,
}

impl ThreadState {
    /// Builds an idle `Thread` whose transcript starts at `transcript` (already appended
    /// history must have been recorded in the step output by the caller).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        thread_id: ThreadId,
        parent_thread_id: Option<ThreadId>,
        forked_from: Option<(ThreadId, EntryId)>,
        depth: u32,
        created_at: LogicalTime,
        system_prompt: Option<SystemPrompt>,
        transcript: Vec<TranscriptEntry>,
        suppress_parent_notify: bool,
    ) -> Self {
        Self {
            thread_id,
            parent_thread_id,
            forked_from,
            depth,
            created_at,
            status: ThreadStatus::Idle,
            system_prompt,
            active_from_entry_id: None,
            leaf_id: transcript.last().map(|e| e.entry_id),
            transcript,
            active_wait: None,
            pending_child_notices: VecDeque::new(),
            suppress_parent_notify,
            last_run_id: None,
            last_run_outcome: None,
            active_run: None,
            active_compaction: None,
            queued_prompts: VecDeque::new(),
        }
    }

    pub(super) fn project_model_messages(&self) -> Vec<CanonicalMessage> {
        project_compacted_messages(&self.transcript, self.system_prompt.as_ref())
    }

    pub(super) fn control_target(
        &self,
        session_id: &SessionId,
        runtime_incarnation: RuntimeIncarnation,
    ) -> Option<ControlTarget> {
        use crate::identity::ControlledWork;
        let work = match self.status {
            ThreadStatus::Compacting => {
                let compaction = self.active_compaction.as_ref()?;
                match &compaction.suspended_run {
                    Some(run) => ControlledWork::Run { run_id: run.run_id },
                    None => ControlledWork::Compaction {
                        operation_id: compaction.operation_id,
                    },
                }
            }
            ThreadStatus::WaitingAgents if self.active_run.is_none() => {
                let WaitSource::Command {
                    command_id,
                    operation_id,
                } = &self.active_wait.as_ref()?.source
                else {
                    return None;
                };
                ControlledWork::Wait {
                    command_id: command_id.clone(),
                    operation_id: *operation_id,
                }
            }
            ThreadStatus::Running | ThreadStatus::WaitingApproval | ThreadStatus::WaitingAgents => {
                ControlledWork::Run {
                    run_id: self.active_run.as_ref()?.run_id,
                }
            }
            ThreadStatus::Closed
            | ThreadStatus::Idle
            | ThreadStatus::WaitingInput
            | ThreadStatus::Errored => return None,
        };
        Some(ControlTarget {
            session_id: session_id.clone(),
            thread_id: self.thread_id.clone(),
            runtime_incarnation,
            work,
        })
    }

    pub(super) fn has_pending_work(&self) -> bool {
        thread_has_pending_work(
            self.active_run.as_ref(),
            self.active_wait.as_ref(),
            self.active_compaction.as_ref(),
            self.queued_prompts.len(),
        )
    }

    pub(super) fn has_pending_approval(&self) -> bool {
        self.active_run
            .as_ref()
            .and_then(|r| r.tool_batch.as_ref())
            .is_some_and(ToolBatch::has_pending_approval)
    }

    pub(super) fn pending_approvals(
        &self,
        runtime_incarnation: RuntimeIncarnation,
    ) -> Vec<PendingApprovalView> {
        let Some(run) = &self.active_run else {
            return Vec::new();
        };
        let Some(batch) = &run.tool_batch else {
            return Vec::new();
        };
        batch.pending_approvals(
            runtime_incarnation,
            &self.thread_id,
            run.run_id,
            run.step_id,
        )
    }

    pub(super) fn to_view(&self, runtime_incarnation: RuntimeIncarnation) -> ThreadView {
        ThreadView {
            thread_id: self.thread_id.clone(),
            parent_thread_id: self.parent_thread_id.clone(),
            forked_from: self.forked_from.clone(),
            depth: self.depth,
            created_at: self.created_at,
            status: self.status,
            run_phase: if self.status == ThreadStatus::Running {
                self.active_run.as_ref().map(|r| r.phase)
            } else {
                None
            },
            active_run_id: self.active_run.as_ref().map(|r| r.run_id),
            active_step_id: self.active_run.as_ref().map(|r| r.step_id),
            system_prompt: self.system_prompt.clone(),
            active_from_entry_id: self.active_from_entry_id,
            leaf_id: self.leaf_id,
            entry_count: self.transcript.len(),
            transcript: self.transcript.clone(),
            pending_approvals: self.pending_approvals(runtime_incarnation),
            active_wait: self.active_wait.as_ref().map(ActiveWait::to_view),
            pending_child_notices: self.pending_child_notices.iter().cloned().collect(),
            last_run_outcome: self.last_run_outcome.clone(),
            last_run_facts: None,
            active_run_facts: None,
            suspended_run_facts: None,
        }
    }

    pub(super) fn to_checkpoint(&self) -> ThreadCheckpoint {
        let active_wait = self.active_wait.as_ref().map(|w| {
            let (source, operation_id) = match &w.source {
                WaitSource::ToolCall {
                    call_index,
                    call_id,
                    run_id,
                    step_id,
                    trigger_command_id,
                } => (
                    WaitSourceCheckpoint::ToolCall {
                        call_index: *call_index,
                        call_id: call_id.clone(),
                        run_id: *run_id,
                        step_id: *step_id,
                        trigger_command_id: trigger_command_id.clone(),
                    },
                    None,
                ),
                WaitSource::Command {
                    command_id,
                    operation_id,
                } => (
                    WaitSourceCheckpoint::Command {
                        command_id: command_id.clone(),
                    },
                    Some(*operation_id),
                ),
            };
            ActiveWaitCheckpoint {
                source,
                targets: w.targets.clone(),
                mode: w.mode,
                deadline: w.deadline,
                operation_id,
            }
        });
        let active_compaction =
            self.active_compaction
                .as_ref()
                .map(|c| ActiveCompactionCheckpoint {
                    operation_id: c.operation_id,
                    source_leaf_id: c.source_leaf_id,
                    context_hash: c.context_hash.clone(),
                    reason: c.reason,
                    trigger_command_id: c.trigger_command_id.clone(),
                    suspended_run: c.suspended_run.as_ref().map(ActiveRun::to_checkpoint),
                    queued_prompts: c.queued_prompts.iter().cloned().collect(),
                    return_status_on_idle: c.return_status_on_idle,
                });

        ThreadCheckpoint {
            thread_id: self.thread_id.clone(),
            parent_thread_id: self.parent_thread_id.clone(),
            forked_from: self.forked_from.clone(),
            depth: self.depth,
            created_at: self.created_at,
            active_from_entry_id: self.active_from_entry_id,
            leaf_id: self.leaf_id,
            pinned_system_prompt: self.system_prompt.clone(),
            status: self.status,
            suppress_parent_notify: self.suppress_parent_notify,
            last_run_id: self.last_run_id,
            last_run_outcome: self.last_run_outcome.clone(),
            pending_child_notices: self.pending_child_notices.iter().cloned().collect(),
            queued_prompts: self.queued_prompts.iter().cloned().collect(),
            active_run: self.active_run.as_ref().map(ActiveRun::to_checkpoint),
            active_wait,
            active_compaction,
        }
    }
}
