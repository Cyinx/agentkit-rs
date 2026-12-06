use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use agentkit_runtime_core::{
    CancelOperation, LogicalTime, OperationId, OperationKind, RunId, RuntimeIncarnation,
    SideEffectStatus, StepId, ThreadId,
};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

/// Cooperative cancellation signal passed by `Host` to off-loop workers.
#[derive(Clone, Debug)]
pub struct CancelSignal {
    rx: watch::Receiver<bool>,
}

impl CancelSignal {
    pub(crate) fn new(rx: watch::Receiver<bool>) -> Self {
        Self { rx }
    }

    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }

    /// Resolves immediately if already cancelled, otherwise awaits cooperative cancellation.
    pub async fn cancelled(&self) {
        let mut rx = self.rx.clone();
        if *rx.borrow_and_update() {
            return;
        }
        while rx.changed().await.is_ok() {
            if *rx.borrow_and_update() {
                return;
            }
        }
    }
}

/// Host-side cancellation acknowledgment status (strictly outside `agentkit-runtime-core`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CancelAck {
    /// Cooperative cancellation was signaled to an active, cancel-capable worker.
    Requested,
    /// Target operation had already finished physically before cancellation arrived.
    AlreadyFinished,
    /// Target operation was never dispatched by or known to this `Host`.
    NotFound,
    /// Target operation is active, but its adapter or operation kind does not support cancellation.
    Unsupported,
}

/// Host-side observability record for a processed `Operation::Cancel` or shutdown cancellation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CancelAckRecord {
    pub runtime_incarnation: RuntimeIncarnation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_operation_id: Option<OperationId>,
    pub target_operation_id: OperationId,
    pub target_operation_kind: OperationKind,
    pub thread_id: ThreadId,
    pub ack: CancelAck,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub acknowledged_at: LogicalTime,
}

/// Host-side record of a physical worker that was cancelled (or remained active at shutdown
/// deadline / forced shutdown) and has not yet physically exited.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct InDoubtWorker {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub operation_kind: OperationKind,
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<RunId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_ack: Option<CancelAck>,
    pub side_effect_status: SideEffectStatus,
    pub started_at: LogicalTime,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_requested_at: Option<LogicalTime>,
}

pub(crate) struct ActiveWorkerEntry {
    pub(crate) runtime_incarnation: RuntimeIncarnation,
    pub(crate) operation_id: OperationId,
    pub(crate) operation_kind: OperationKind,
    pub(crate) thread_id: ThreadId,
    pub(crate) run_id: Option<RunId>,
    pub(crate) step_id: Option<StepId>,
    pub(crate) attempt: Option<u32>,
    pub(crate) supports_cancel: bool,
    pub(crate) cancel_tx: watch::Sender<bool>,
    pub(crate) physically_exited: Arc<AtomicBool>,
    pub(crate) cancelled: bool,
    pub(crate) cancel_ack: Option<CancelAck>,
    pub(crate) side_effect_status: SideEffectStatus,
    pub(crate) started_at: LogicalTime,
    pub(crate) cancel_requested_at: Option<LogicalTime>,
}

impl ActiveWorkerEntry {
    fn to_in_doubt(&self) -> InDoubtWorker {
        InDoubtWorker {
            runtime_incarnation: self.runtime_incarnation,
            operation_id: self.operation_id,
            operation_kind: self.operation_kind,
            thread_id: self.thread_id.clone(),
            run_id: self.run_id,
            step_id: self.step_id,
            attempt: self.attempt,
            cancel_ack: self.cancel_ack,
            side_effect_status: self.side_effect_status,
            started_at: self.started_at,
            cancel_requested_at: self.cancel_requested_at,
        }
    }

    fn is_physically_running(&self) -> bool {
        !self.physically_exited.load(Ordering::SeqCst)
    }
}

/// Host-only worker registry tracking active workers, `CancelAck` history, and physical
/// in-doubt workers (never shared with or fed back into `agentkit-runtime-core`).
#[derive(Default)]
pub(crate) struct WorkerRegistry {
    active: BTreeMap<OperationId, ActiveWorkerEntry>,
    finished: BTreeSet<OperationId>,
    cancel_acks: Vec<CancelAckRecord>,
}

pub(crate) struct WorkerRegistration {
    pub(crate) runtime_incarnation: RuntimeIncarnation,
    pub(crate) operation_id: OperationId,
    pub(crate) operation_kind: OperationKind,
    pub(crate) thread_id: ThreadId,
    pub(crate) run_id: Option<RunId>,
    pub(crate) step_id: Option<StepId>,
    pub(crate) attempt: Option<u32>,
    pub(crate) supports_cancel: bool,
    pub(crate) side_effect_status: SideEffectStatus,
    pub(crate) started_at: LogicalTime,
}

impl WorkerRegistry {
    pub(crate) fn register(&mut self, reg: WorkerRegistration) -> (CancelSignal, Arc<AtomicBool>) {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let physically_exited = Arc::new(AtomicBool::new(false));
        self.active.insert(
            reg.operation_id,
            ActiveWorkerEntry {
                runtime_incarnation: reg.runtime_incarnation,
                operation_id: reg.operation_id,
                operation_kind: reg.operation_kind,
                thread_id: reg.thread_id,
                run_id: reg.run_id,
                step_id: reg.step_id,
                attempt: reg.attempt,
                supports_cancel: reg.supports_cancel,
                cancel_tx,
                physically_exited: Arc::clone(&physically_exited),
                cancelled: false,
                cancel_ack: None,
                side_effect_status: reg.side_effect_status,
                started_at: reg.started_at,
                cancel_requested_at: None,
            },
        );
        (CancelSignal::new(cancel_rx), physically_exited)
    }

    pub(crate) fn mark_completed(&mut self, operation_id: OperationId) {
        if let Some(entry) = self.active.remove(&operation_id) {
            entry.physically_exited.store(true, Ordering::SeqCst);
        }
        self.finished.insert(operation_id);
    }

    pub(crate) fn handle_cancel_operation(
        &mut self,
        cancel: &CancelOperation,
        now: LogicalTime,
    ) -> CancelAck {
        let ack = self.apply_cancel_to_target(
            cancel.target_operation_id,
            cancel.runtime_incarnation,
            now,
        );
        self.cancel_acks.push(CancelAckRecord {
            runtime_incarnation: cancel.runtime_incarnation,
            cancel_operation_id: Some(cancel.operation_id),
            target_operation_id: cancel.target_operation_id,
            target_operation_kind: cancel.target_operation_kind,
            thread_id: cancel.thread_id.clone(),
            ack,
            reason: cancel.reason.clone(),
            acknowledged_at: now,
        });
        ack
    }

    /// Cancels all active non-persistence workers during Host shutdown, recording `CancelAck`s
    /// for workers that have not already been cancelled.
    pub(crate) fn cancel_all_non_persist(&mut self, now: LogicalTime, reason: &str) {
        let targets: Vec<(
            OperationId,
            RuntimeIncarnation,
            OperationKind,
            ThreadId,
            bool,
        )> = self
            .active
            .values()
            .filter(|w| {
                !matches!(
                    w.operation_kind,
                    OperationKind::PersistCommitBatch | OperationKind::DeleteThread
                )
            })
            .map(|w| {
                (
                    w.operation_id,
                    w.runtime_incarnation,
                    w.operation_kind,
                    w.thread_id.clone(),
                    w.cancelled,
                )
            })
            .collect();

        for (op_id, incarnation, kind, thread_id, already_cancelled) in targets {
            if already_cancelled {
                continue;
            }
            let ack = self.apply_cancel_to_target(op_id, incarnation, now);
            self.cancel_acks.push(CancelAckRecord {
                runtime_incarnation: incarnation,
                cancel_operation_id: None,
                target_operation_id: op_id,
                target_operation_kind: kind,
                thread_id,
                ack,
                reason: Some(reason.to_string()),
                acknowledged_at: now,
            });
        }
    }

    fn apply_cancel_to_target(
        &mut self,
        target_operation_id: OperationId,
        runtime_incarnation: RuntimeIncarnation,
        now: LogicalTime,
    ) -> CancelAck {
        if let Some(entry) = self.active.get_mut(&target_operation_id) {
            if entry.runtime_incarnation != runtime_incarnation {
                return CancelAck::NotFound;
            }
            if !entry.is_physically_running() {
                entry.cancel_ack = Some(CancelAck::AlreadyFinished);
                return CancelAck::AlreadyFinished;
            }
            entry.cancelled = true;
            entry.cancel_requested_at.get_or_insert(now);
            if entry.supports_cancel {
                let _ = entry.cancel_tx.send(true);
                entry.cancel_ack = Some(CancelAck::Requested);
                CancelAck::Requested
            } else {
                entry.cancel_ack = Some(CancelAck::Unsupported);
                CancelAck::Unsupported
            }
        } else if self.finished.contains(&target_operation_id) {
            CancelAck::AlreadyFinished
        } else {
            CancelAck::NotFound
        }
    }

    pub(crate) fn has_active_non_persist_workers(&self) -> bool {
        self.active.values().any(|w| {
            w.operation_kind != OperationKind::PersistCommitBatch && w.is_physically_running()
        })
    }

    pub(crate) fn has_active_persist_or_delete_worker(&self) -> bool {
        self.active.values().any(|w| {
            matches!(
                w.operation_kind,
                OperationKind::PersistCommitBatch | OperationKind::DeleteThread
            ) && w.is_physically_running()
        })
    }

    /// Returns workers that have been cancelled and have not yet physically exited.
    pub(crate) fn cancelled_in_doubt_workers(&self) -> Vec<InDoubtWorker> {
        self.active
            .values()
            .filter(|w| w.cancelled && w.is_physically_running())
            .map(ActiveWorkerEntry::to_in_doubt)
            .collect()
    }

    /// Returns ALL workers that have not yet physically exited at shutdown report time
    /// (including cancelled workers and any in-flight persistence workers).
    pub(crate) fn all_running_in_doubt_workers(&self) -> Vec<InDoubtWorker> {
        self.active
            .values()
            .filter(|w| w.is_physically_running())
            .map(ActiveWorkerEntry::to_in_doubt)
            .collect()
    }

    pub(crate) fn cancel_acks(&self) -> Vec<CancelAckRecord> {
        self.cancel_acks.clone()
    }
}
