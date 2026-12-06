use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, AttachThreadSpec, AuthorizeToolOperation, CheckpointId,
    ColdThreadSpec, CommandAck, CommandId, CompactContextOperation, ConvergeClosingThreadsCommand,
    CreateThreadOperation, DeleteThreadOperation, ForkThreadOperation, GraphView,
    LoadThreadOperation, LogicalTime, Operation, OperationError, OperationErrorKind, OperationId,
    OperationKind, OperationResult, OperationResultPayload, PersistCommitBatchOperation,
    ResolveApprovalCommand, RunModelOperation, RunToolOperation, Runtime, RuntimeCommand,
    RuntimeEvent, RuntimeEventPayload, RuntimeIncarnation, RuntimeSnapshot, SideEffectStatus,
    StepOutput, ThreadId, ThreadStatus, ThreadView, ToolAuthorizationDecision, ToolFailureKind,
};
use agentkit_runtime_store::{OwnerEpoch, Store, StoreError, StoredThread};
use tokio::sync::{Semaphore, broadcast, mpsc, oneshot};

use crate::shutdown::{
    PendingApprovalInfo, ShutdownMode, ShutdownOutcome, ShutdownReport, ThreadCommitWatermark,
};
use crate::stream::{StreamEgressGate, StreamEmitter, StreamGateKey};
use crate::worker::{
    CancelAckRecord, CancelSignal, InDoubtWorker, WorkerRegistration, WorkerRegistry,
};
use crate::{
    ApprovalHandler, Clock, CompactionExecutionContext, Compactor, EventListener, HostError,
    ModelExecutionContext, ModelProvider, ToolAuthorizationContext, ToolAuthorizer,
    ToolExecutionContext, ToolRunner,
};

pub(crate) enum ClientRequest {
    AttachThread {
        spec: AttachThreadSpec,
        reply: oneshot::Sender<Result<ThreadView, HostError>>,
    },
    RegisterColdThread {
        spec: ColdThreadSpec,
        reply: oneshot::Sender<Result<ThreadView, HostError>>,
    },
    SubmitCommand {
        command: RuntimeCommand,
        reply: oneshot::Sender<Result<CommandAck, HostError>>,
    },
    InspectThread {
        thread_id: ThreadId,
        reply: oneshot::Sender<Option<ThreadView>>,
    },
    InspectGraph {
        reply: oneshot::Sender<GraphView>,
    },
    Snapshot {
        reply: oneshot::Sender<RuntimeSnapshot>,
    },
    AddEventListener {
        listener: Arc<dyn EventListener>,
        reply: oneshot::Sender<Result<(), HostError>>,
    },
    InDoubtWorkers {
        reply: oneshot::Sender<Vec<InDoubtWorker>>,
    },
    CancelAcks {
        reply: oneshot::Sender<Vec<CancelAckRecord>>,
    },
    Shutdown {
        mode: ShutdownMode,
        timeout: Duration,
        reply: oneshot::Sender<ShutdownReport>,
    },
}

pub(crate) enum InternalMessage {
    WorkerCompleted {
        operation_id: agentkit_runtime_core::OperationId,
        result: Option<OperationResult>,
    },
    HeadlessApprovalDenied(ResolveApprovalCommand),
}

pub(crate) struct OwnerLoop {
    pub(crate) runtime: Runtime,
    pub(crate) store: Arc<dyn Store>,
    pub(crate) model_provider: Arc<dyn ModelProvider>,
    pub(crate) tool_authorizer: Option<Arc<dyn ToolAuthorizer>>,
    pub(crate) tool_runner: Option<Arc<dyn ToolRunner>>,
    pub(crate) approval_handler: Option<Arc<dyn ApprovalHandler>>,
    pub(crate) compactor: Option<Arc<dyn Compactor>>,
    pub(crate) clock: Arc<dyn Clock>,
    pub(crate) owner_epoch: OwnerEpoch,
    pub(crate) worker_semaphore: Arc<Semaphore>,
    pub(crate) internal_tx: mpsc::UnboundedSender<InternalMessage>,
    pub(crate) event_hub: Arc<Mutex<Option<broadcast::Sender<RuntimeEvent>>>>,
    pub(crate) egress_gate: Arc<StreamEgressGate>,
    pub(crate) event_listeners: Vec<Arc<dyn EventListener>>,
    pub(crate) listener_panic_count: Arc<AtomicUsize>,
    pub(crate) last_step_time: LogicalTime,
    pub(crate) next_wakeup: Option<LogicalTime>,
    pub(crate) last_runtime_wakeup: Option<LogicalTime>,
    pub(crate) max_shutdown_persist_retries: u32,
    pub(crate) workers: WorkerRegistry,
    pub(crate) last_committed_checkpoint_id: Option<CheckpointId>,
    pub(crate) tracked_approvals: BTreeMap<agentkit_runtime_core::OperationId, PendingApprovalInfo>,
    pub(crate) initial_step_output: Option<StepOutput>,
    pub(crate) startup_ready_tx: Option<oneshot::Sender<()>>,
    pub(crate) shutting_down: bool,
    pub(crate) allow_new_work_dispatch: bool,
    pub(crate) allow_persist_dispatch: bool,
}

impl OwnerLoop {
    pub(crate) async fn run(
        mut self,
        mut client_rx: mpsc::UnboundedReceiver<ClientRequest>,
        mut internal_rx: mpsc::UnboundedReceiver<InternalMessage>,
    ) {
        if let Some(initial_out) = self.initial_step_output.take() {
            self.process_step_output(initial_out);
        }
        if let Some(ready_tx) = self.startup_ready_tx.take() {
            let _ = ready_tx.send(());
        }

        loop {
            let wakeup_fut = async {
                match self.next_wakeup {
                    Some(target) => {
                        let now = self.clock.now();
                        let delta_ms = target.as_millis().saturating_sub(now.as_millis());
                        tokio::time::sleep(Duration::from_millis(delta_ms)).await;
                        target
                    }
                    None => std::future::pending::<LogicalTime>().await,
                }
            };

            let mut pending_internal = Vec::new();
            let mut pending_client = Vec::new();
            let mut wakeup_target = None;

            tokio::select! {
                Some(msg) = internal_rx.recv() => {
                    pending_internal.push(msg);
                }
                Some(req) = client_rx.recv() => {
                    pending_client.push(req);
                }
                target = wakeup_fut => {
                    wakeup_target = Some(target);
                }
                else => {
                    self.egress_gate.shutdown_channels();
                    self.close_event_hub();
                    self.release_resources();
                    break;
                }
            }

            // Coalesce already-ready completions and client requests arriving in the same tick,
            // stopping client draining at the first Shutdown so subsequent commands are rejected.
            while let Ok(msg) = internal_rx.try_recv() {
                pending_internal.push(msg);
            }
            let mut saw_shutdown = pending_client
                .iter()
                .any(|r| matches!(r, ClientRequest::Shutdown { .. }));
            while !saw_shutdown {
                match client_rx.try_recv() {
                    Ok(req) => {
                        if matches!(req, ClientRequest::Shutdown { .. }) {
                            saw_shutdown = true;
                        }
                        pending_client.push(req);
                    }
                    Err(_) => break,
                }
            }

            // 1. Ingest all ready worker completions (marking them physically finished first).
            let mut needs_step = wakeup_target.is_some();
            for msg in pending_internal {
                if self.ingest_internal_message(msg).0 {
                    needs_step = true;
                }
            }

            // 2. Process client requests up to Shutdown, deferring command replies & reads until after step().
            let mut deferred_cmd_replies = Vec::new();
            let mut deferred_reads = Vec::new();
            let mut shutdown_req = None;

            for req in pending_client {
                match req {
                    ClientRequest::Shutdown {
                        mode,
                        timeout,
                        reply,
                    } => {
                        shutdown_req = Some((mode, timeout, reply));
                        break;
                    }
                    ClientRequest::AttachThread { spec, reply } => {
                        let res = self.runtime.attach_thread(spec).map_err(HostError::from);
                        let _ = reply.send(res);
                    }
                    ClientRequest::RegisterColdThread { spec, reply } => {
                        let res = self
                            .runtime
                            .register_cold_thread(spec)
                            .map_err(HostError::from);
                        let _ = reply.send(res);
                    }
                    ClientRequest::SubmitCommand { command, reply } => {
                        let res = self
                            .runtime
                            .ingest_command(command)
                            .map_err(HostError::from);
                        if res.is_ok() {
                            needs_step = true;
                        }
                        deferred_cmd_replies.push((reply, res));
                    }
                    ClientRequest::AddEventListener { listener, reply } => {
                        self.event_listeners.push(listener);
                        let _ = reply.send(Ok(()));
                    }
                    other => {
                        deferred_reads.push(other);
                    }
                }
            }

            // 3. Execute single deterministic Runtime::step() for this tick.
            if needs_step {
                self.step_and_dispatch(wakeup_target);
            }

            // 4. Send deferred replies and answer read queries against post-step state.
            for (reply, res) in deferred_cmd_replies {
                let _ = reply.send(res);
            }
            for read_req in deferred_reads {
                self.handle_read_request(read_req);
            }

            // 5. Execute shutdown if requested in this tick.
            if let Some((mode, timeout, reply)) = shutdown_req {
                self.execute_shutdown(mode, timeout, reply, &mut client_rx, &mut internal_rx)
                    .await;
                break;
            }
        }
    }

    /// Marks worker physically completed, closes its egress gate, and ingests its result into `Runtime`
    /// without stepping yet. Returns `(ingested_ok, persist_outcome)`.
    fn ingest_internal_message(&mut self, msg: InternalMessage) -> (bool, Option<bool>) {
        match msg {
            InternalMessage::WorkerCompleted {
                operation_id,
                result,
            } => {
                self.workers.mark_completed(operation_id);
                let mut persist_outcome: Option<bool> = None;
                let mut ingested = false;
                if let Some(result) = result {
                    self.egress_gate
                        .close_operation(result.runtime_incarnation, result.operation_id);
                    if let OperationResultPayload::PersistCommitBatch(ref p) = result.payload {
                        persist_outcome = Some(p.outcome.is_ok());
                    }
                    if self.runtime.ingest_result(result).is_ok() {
                        ingested = true;
                    }
                }
                (ingested, persist_outcome)
            }
            InternalMessage::HeadlessApprovalDenied(cmd) => {
                if self.shutting_down {
                    return (false, None);
                }
                let ingested = self
                    .runtime
                    .ingest_command(RuntimeCommand::ResolveApproval(cmd))
                    .is_ok();
                (ingested, None)
            }
        }
    }

    fn handle_internal_message(&mut self, msg: InternalMessage) -> Option<bool> {
        let (ingested, persist_outcome) = self.ingest_internal_message(msg);
        if ingested {
            self.step_and_dispatch(None);
        }
        persist_outcome
    }

    fn handle_read_request(&self, req: ClientRequest) {
        match req {
            ClientRequest::InspectThread { thread_id, reply } => {
                let _ = reply.send(self.runtime.inspect_thread(&thread_id));
            }
            ClientRequest::InspectGraph { reply } => {
                let _ = reply.send(self.runtime.inspect_graph());
            }
            ClientRequest::Snapshot { reply } => {
                let _ = reply.send(self.runtime.snapshot());
            }
            ClientRequest::InDoubtWorkers { reply } => {
                let _ = reply.send(self.workers.cancelled_in_doubt_workers());
            }
            ClientRequest::CancelAcks { reply } => {
                let _ = reply.send(self.workers.cancel_acks());
            }
            _ => {}
        }
    }

    /// Handles a client request arriving while shutdown quiescence is in progress.
    /// Rejects all mutating commands immediately (stopping admission) and returns `true`
    /// if a `Forced` shutdown request arrived to escalate graceful shutdown.
    fn handle_client_request_during_shutdown(
        &self,
        req: ClientRequest,
        shutdown_waiters: &mut Vec<oneshot::Sender<ShutdownReport>>,
    ) -> bool {
        match req {
            ClientRequest::AttachThread { reply, .. }
            | ClientRequest::RegisterColdThread { reply, .. } => {
                let _ = reply.send(Err(HostError::ShuttingDown));
                false
            }
            ClientRequest::SubmitCommand { reply, .. } => {
                let _ = reply.send(Err(HostError::ShuttingDown));
                false
            }
            ClientRequest::AddEventListener { reply, .. } => {
                let _ = reply.send(Err(HostError::ShuttingDown));
                false
            }
            ClientRequest::InspectThread { thread_id, reply } => {
                let _ = reply.send(self.runtime.inspect_thread(&thread_id));
                false
            }
            ClientRequest::InspectGraph { reply } => {
                let _ = reply.send(self.runtime.inspect_graph());
                false
            }
            ClientRequest::Snapshot { reply } => {
                let _ = reply.send(self.runtime.snapshot());
                false
            }
            ClientRequest::InDoubtWorkers { reply } => {
                let _ = reply.send(self.workers.all_running_in_doubt_workers());
                false
            }
            ClientRequest::CancelAcks { reply } => {
                let _ = reply.send(self.workers.cancel_acks());
                false
            }
            ClientRequest::Shutdown { mode, reply, .. } => {
                shutdown_waiters.push(reply);
                mode == ShutdownMode::Forced
            }
        }
    }

    async fn execute_shutdown(
        &mut self,
        initial_mode: ShutdownMode,
        timeout: Duration,
        initial_reply: oneshot::Sender<ShutdownReport>,
        client_rx: &mut mpsc::UnboundedReceiver<ClientRequest>,
        internal_rx: &mut mpsc::UnboundedReceiver<InternalMessage>,
    ) {
        // Stage 1: Stop command admission.
        self.shutting_down = true;
        // Stage 2: Stop new model / authorize / tool / collab dispatch.
        self.allow_new_work_dispatch = false;

        let mut shutdown_waiters = vec![initial_reply];
        let mut effective_mode = initial_mode;
        let mut timed_out = false;

        // Immediately close all active stream egress gates so zero further deltas leak.
        self.egress_gate.close_all_operations();

        // Collect already-queued completions without stepping yet so cooperative RunTool
        // completions never trigger dropped RunModels before Stage 4 aborts active runs.
        let mut drained_internal = Vec::new();
        while let Ok(msg) = internal_rx.try_recv() {
            self.record_worker_exit_for_shutdown(&msg);
            drained_internal.push(msg);
        }

        let now = self.current_logical_time(None);
        let cancel_reason = match effective_mode {
            ShutdownMode::Graceful => "host graceful shutdown",
            ShutdownMode::Forced => "host forced shutdown",
        };
        self.workers.cancel_all_non_persist(now, cancel_reason);

        if effective_mode == ShutdownMode::Forced {
            self.allow_persist_dispatch = false;
        } else {
            let start = tokio::time::Instant::now();
            let deadline = start + timeout;
            // Reserve a bounded tail of `timeout` for Stage 5 final PersistCommitBatch so a hung
            // worker timing out Stage 3 does not starve final persistence on a healthy Store,
            // while total graceful shutdown strictly respects `timeout`.
            let persist_reserve = if timeout.is_zero() {
                Duration::ZERO
            } else {
                (timeout / 3)
                    .clamp(Duration::from_millis(30), Duration::from_millis(500))
                    .min(timeout / 2)
            };
            let drain_deadline = deadline.checked_sub(persist_reserve).unwrap_or(start);

            // Stage 3: Cancel/drain active non-persist workers until drain_deadline.
            while self.workers.has_active_non_persist_workers() {
                tokio::select! {
                    biased;
                    Some(msg) = internal_rx.recv() => {
                        self.record_worker_exit_for_shutdown(&msg);
                        drained_internal.push(msg);
                    }
                    Some(req) = client_rx.recv() => {
                        if self.handle_client_request_during_shutdown(req, &mut shutdown_waiters) {
                            effective_mode = ShutdownMode::Forced;
                            self.allow_persist_dispatch = false;
                            break;
                        }
                    }
                    () = tokio::time::sleep_until(drain_deadline) => {
                        timed_out = true;
                        break;
                    }
                }
            }

            // Pick up any worker completions already queued right at drain completion.
            while let Ok(msg) = internal_rx.try_recv() {
                self.record_worker_exit_for_shutdown(&msg);
                drained_internal.push(msg);
            }

            // Stage 4: Settle known receipts and explicitly abort still-active runs inside
            // Runtime (preserving quiescent WaitingApproval) so unreturned RunTools are honestly
            // marked SideEffectStatus::Unknown and cooperative Cancelled RunTools NEVER trigger
            // a dropped RunModel or corrupt the snapshot with `has_in_flight_model = true`.
            if effective_mode == ShutdownMode::Graceful {
                self.settle_drained_and_abort_active_runs_for_shutdown(drained_internal);
            }

            // Stage 5: ALWAYS attempt final PersistCommitBatch (and any orphan DeleteThread) on
            // Graceful shutdown — even if Stage 3 timed out on a hung worker — bounded by the
            // remaining `deadline` and retry cap.
            if effective_mode == ShutdownMode::Graceful
                && !self.runtime.inspect_graph().owner_fenced
            {
                let mut consecutive_persist_failures = 0u32;
                loop {
                    if self.runtime.inspect_graph().owner_fenced {
                        break;
                    }
                    if !self.workers.has_active_persist_or_delete_worker() {
                        if !self.runtime.has_pending_persist() {
                            break;
                        }
                        if consecutive_persist_failures > self.max_shutdown_persist_retries {
                            break;
                        }
                        self.step_and_dispatch(None);
                        if !self.workers.has_active_persist_or_delete_worker() {
                            if let Some(retry_target) = self.last_runtime_wakeup {
                                let now = self.clock.now();
                                let delta_ms =
                                    retry_target.as_millis().saturating_sub(now.as_millis());
                                tokio::select! {
                                    biased;
                                    Some(req) = client_rx.recv() => {
                                        if self.handle_client_request_during_shutdown(req, &mut shutdown_waiters) {
                                            effective_mode = ShutdownMode::Forced;
                                            self.allow_persist_dispatch = false;
                                            break;
                                        }
                                    }
                                    () = tokio::time::sleep_until(deadline) => {
                                        timed_out = true;
                                        break;
                                    }
                                    () = tokio::time::sleep(Duration::from_millis(delta_ms)) => {
                                        self.step_and_dispatch(Some(retry_target));
                                        if !self.workers.has_active_persist_or_delete_worker() {
                                            break;
                                        }
                                    }
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    tokio::select! {
                        biased;
                        Some(msg) = internal_rx.recv() => {
                            if let Some(persist_ok) = self.handle_internal_message(msg) {
                                if persist_ok {
                                    consecutive_persist_failures = 0;
                                } else {
                                    consecutive_persist_failures = consecutive_persist_failures.saturating_add(1);
                                }
                            }
                        }
                        Some(req) = client_rx.recv() => {
                            if self.handle_client_request_during_shutdown(req, &mut shutdown_waiters) {
                                effective_mode = ShutdownMode::Forced;
                                self.allow_persist_dispatch = false;
                                break;
                            }
                        }
                        () = tokio::time::sleep_until(deadline) => {
                            timed_out = true;
                            break;
                        }
                    }
                }
            }
        }

        // One last non-blocking drain of internal_rx to pick up any receipts completed right before closing.
        self.allow_persist_dispatch = false;
        while let Ok(msg) = internal_rx.try_recv() {
            self.handle_internal_message(msg);
        }

        // Bounded Closing fallback: converge any threads still in `ThreadStatus::Closing` to
        // `ThreadStatus::Closed` (emitting `ThreadClosed` before closing the event hub) while
        // preserving uncommitted leaf/persisted watermarks honestly for `ShutdownReport`.
        self.converge_closing_threads_on_shutdown();

        // Stage 6: Close admission channel, unblock queued client callers, and drain/close event & stream lanes.
        client_rx.close();
        while let Ok(req) = client_rx.try_recv() {
            let _ = self.handle_client_request_during_shutdown(req, &mut shutdown_waiters);
        }
        self.egress_gate.shutdown_channels();
        self.close_event_hub();

        // Stage 7: Release Host-owned resources and send honest structured ShutdownReport to all waiters.
        self.release_resources();
        let report = self.build_shutdown_report(effective_mode, timed_out);
        for waiter in shutdown_waiters {
            let _ = waiter.send(report.clone());
        }
    }

    fn record_worker_exit_for_shutdown(&mut self, msg: &InternalMessage) {
        if let InternalMessage::WorkerCompleted {
            operation_id,
            result,
        } = msg
        {
            self.workers.mark_completed(*operation_id);
            if let Some(res) = result {
                self.egress_gate
                    .close_operation(res.runtime_incarnation, res.operation_id);
            }
        }
    }

    fn settle_drained_and_abort_active_runs_for_shutdown(
        &mut self,
        drained_internal: Vec<InternalMessage>,
    ) {
        // Step A: Settle already-completed tool-free or Cancelled RunModel receipts first so
        // cooperative models that finished their final reply settle cleanly as Settled.
        let mut clean_model_results = Vec::new();
        let mut remaining_results = Vec::new();
        for msg in drained_internal {
            if let InternalMessage::WorkerCompleted {
                result: Some(res), ..
            } = msg
            {
                let is_clean_model_settle = matches!(
                    &res.payload,
                    OperationResultPayload::RunModel(m)
                        if matches!(&m.outcome, Ok(resp) if resp.tool_calls.is_empty())
                            || matches!(&m.outcome, Err(err) if err.kind == OperationErrorKind::Cancelled)
                );
                if is_clean_model_settle {
                    clean_model_results.push(res);
                } else {
                    remaining_results.push(res);
                }
            }
        }

        if !clean_model_results.is_empty() {
            let mut ingested_any = false;
            for res in clean_model_results {
                if self.runtime.ingest_result(res).is_ok() {
                    ingested_any = true;
                }
            }
            if ingested_any {
                self.step_and_dispatch(None);
            }
        }

        // Step B: Ingest remaining receipts (including RunTool, PersistCommitBatch, storage
        // lifecycle ops) AND explicitly Abort all threads still in an active execution status
        // (preserving quiescent WaitingApproval) in the same Runtime::step(now) so Phase 3
        // settles known RunTools first and Phase 4 aborts remaining runs without emitting any
        // dropped RunModel or corrupting the snapshot with `has_in_flight_model = true`.
        let mut needs_step = false;
        for res in remaining_results {
            if self.runtime.ingest_result(res).is_ok() {
                needs_step = true;
            }
        }

        let graph = self.runtime.inspect_graph();
        if !graph.owner_fenced {
            for thread in graph.threads {
                if matches!(
                    thread.status,
                    ThreadStatus::Running
                        | ThreadStatus::Compacting
                        | ThreadStatus::Loading
                        | ThreadStatus::WaitingAgents
                        | ThreadStatus::PendingCreate
                ) {
                    let abort_cmd = RuntimeCommand::Abort(AbortCommand {
                        command_id: CommandId::new(format!(
                            "host-shutdown-abort-{}",
                            thread.thread_id
                        )),
                        thread_id: thread.thread_id,
                        reason: Some("host graceful shutdown".to_string()),
                    });
                    if self.runtime.ingest_command(abort_cmd).is_ok() {
                        needs_step = true;
                    }
                }
            }
        }

        if needs_step {
            self.step_and_dispatch(None);
        }
    }

    fn build_shutdown_report(&self, mode: ShutdownMode, timed_out: bool) -> ShutdownReport {
        let graph = self.runtime.inspect_graph();
        let uncommitted_dirty_cuts = self.runtime.uncommitted_dirty_cuts();
        let in_doubt_workers = self.workers.all_running_in_doubt_workers();
        let cancel_acks = self.workers.cancel_acks();

        let thread_watermarks: Vec<ThreadCommitWatermark> = graph
            .threads
            .iter()
            .map(|t| ThreadCommitWatermark {
                thread_id: t.thread_id.clone(),
                persistence_mode: t.persistence_mode,
                status: t.status,
                leaf_id: t.leaf_id,
                persisted_watermark: t.persisted_watermark,
            })
            .collect();

        // Reconcile pending approvals directly from Runtime's authoritative projection first,
        // preserving fallback entries for snapshot-restored WaitingApproval threads.
        let mut pending_approvals: Vec<PendingApprovalInfo> = self
            .runtime
            .pending_approvals()
            .into_iter()
            .map(|a| PendingApprovalInfo {
                thread_id: a.thread_id,
                operation_id: Some(a.operation_id),
                run_id: Some(a.run_id),
                call_id: Some(a.call_id),
                tool_name: Some(a.tool_name),
                args_hash: Some(a.args_hash),
                policy_version: Some(a.policy_version),
                approval_deadline: Some(a.approval_deadline),
            })
            .collect();

        let covered_ops: BTreeSet<agentkit_runtime_core::OperationId> = pending_approvals
            .iter()
            .filter_map(|a| a.operation_id)
            .collect();
        let waiting_approval_threads: BTreeSet<&ThreadId> = graph
            .threads
            .iter()
            .filter(|t| t.status == ThreadStatus::WaitingApproval)
            .map(|t| &t.thread_id)
            .collect();

        for (op_id, info) in &self.tracked_approvals {
            if !covered_ops.contains(op_id) && waiting_approval_threads.contains(&info.thread_id) {
                pending_approvals.push(info.clone());
            }
        }

        let covered_threads: BTreeSet<ThreadId> = pending_approvals
            .iter()
            .map(|a| a.thread_id.clone())
            .collect();
        for t in &graph.threads {
            if t.status == ThreadStatus::WaitingApproval && !covered_threads.contains(&t.thread_id)
            {
                pending_approvals.push(PendingApprovalInfo {
                    thread_id: t.thread_id.clone(),
                    operation_id: None,
                    run_id: t.active_run_id,
                    call_id: None,
                    tool_name: None,
                    args_hash: None,
                    policy_version: None,
                    approval_deadline: None,
                });
            }
        }

        let has_uncommitted_durable = self.runtime.has_uncommitted_durable_state();
        let all_durable_committed = !has_uncommitted_durable && !graph.owner_fenced;
        let outcome = if mode == ShutdownMode::Forced {
            ShutdownOutcome::Forced
        } else if timed_out {
            ShutdownOutcome::TimedOut
        } else if graph.owner_fenced {
            ShutdownOutcome::OwnerFenced
        } else if has_uncommitted_durable {
            ShutdownOutcome::IncompletePersist
        } else if !in_doubt_workers.is_empty() {
            ShutdownOutcome::TimedOut
        } else {
            ShutdownOutcome::Clean
        };

        ShutdownReport {
            mode,
            outcome,
            all_durable_committed,
            last_committed_checkpoint_id: self.last_committed_checkpoint_id,
            thread_watermarks,
            uncommitted_dirty_cuts,
            in_doubt_workers,
            cancel_acks,
            pending_approvals,
            owner_fenced: graph.owner_fenced,
        }
    }

    fn close_event_hub(&self) {
        let mut guard = self.event_hub.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    fn release_resources(&mut self) {
        self.event_listeners.clear();
        let _ = catch_unwind(AssertUnwindSafe(|| {
            self.model_provider.close();
        }));
        if let Some(authorizer) = &self.tool_authorizer {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                authorizer.close();
            }));
        }
        if let Some(runner) = &self.tool_runner {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                runner.close();
            }));
        }
        if let Some(handler) = &self.approval_handler {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                handler.close();
            }));
        }
        if let Some(compactor) = &self.compactor {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                compactor.close();
            }));
        }
    }

    fn current_logical_time(&mut self, min_time: Option<LogicalTime>) -> LogicalTime {
        let mut now = self.clock.now().max(self.last_step_time);
        if let Some(target) = min_time {
            now = now.max(target);
        }
        self.last_step_time = now;
        now
    }

    fn step_and_dispatch(&mut self, min_time: Option<LogicalTime>) {
        let now = self.current_logical_time(min_time);
        if let Ok(output) = self.runtime.step(now) {
            self.process_step_output(output);
        }
    }

    fn converge_closing_threads_on_shutdown(&mut self) {
        let has_closing = self
            .runtime
            .inspect_graph()
            .threads
            .iter()
            .any(|t| t.status == ThreadStatus::Closing);
        if !has_closing {
            return;
        }
        let cmd = RuntimeCommand::ConvergeClosingThreads(ConvergeClosingThreadsCommand {
            command_id: CommandId::new("host-shutdown-converge-closing"),
        });
        if self.runtime.ingest_command(cmd).is_ok() {
            self.step_and_dispatch(None);
        }
    }

    fn process_step_output(&mut self, output: StepOutput) {
        // Phase 1 (Pre-pass): Immediately close stream egress gates for every Operation::Cancel
        // BEFORE publishing RuntimeEvents so zero post-cancel deltas can race past terminal events.
        for operation in &output.operations {
            if let Operation::Cancel(cancel) = operation {
                self.egress_gate
                    .close_operation(cancel.runtime_incarnation, cancel.target_operation_id);
            }
        }

        // Phase 2: Deliver authoritative RuntimeEvents (preserving deterministic order).
        for event in output.events {
            match &event.payload {
                RuntimeEventPayload::CommitPersisted { checkpoint_id, .. } => {
                    self.last_committed_checkpoint_id = Some(*checkpoint_id);
                }
                RuntimeEventPayload::ApprovalResolved { operation_id, .. } => {
                    self.tracked_approvals.remove(operation_id);
                }
                RuntimeEventPayload::RunSettled { .. } => {
                    self.tracked_approvals
                        .retain(|_, info| info.thread_id != event.thread_id);
                }
                _ => {}
            }
            self.egress_gate.sequence_runtime_event(event.clone());
            for listener in &self.event_listeners {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    listener.on_event(&event);
                }));
                if result.is_err() {
                    self.listener_panic_count.fetch_add(1, Ordering::SeqCst);
                }
            }
            let guard = self.event_hub.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(event);
            }
        }

        // Phase 3: Dispatch Operations according to shutdown & quiescence rules.
        for operation in output.operations {
            self.dispatch_operation(operation);
        }

        self.last_runtime_wakeup = output.next_wakeup;
        self.next_wakeup = if self.shutting_down {
            None
        } else {
            output.next_wakeup
        };
    }

    fn dispatch_operation(&mut self, operation: Operation) {
        let is_fenced = self.runtime.inspect_graph().owner_fenced;
        match operation {
            Operation::Cancel(cancel) => {
                self.egress_gate
                    .close_operation(cancel.runtime_incarnation, cancel.target_operation_id);
                let _ack = self
                    .workers
                    .handle_cancel_operation(&cancel, self.last_step_time);
            }
            _ if is_fenced => {}
            Operation::RequestApproval(req) => {
                self.tracked_approvals.insert(
                    req.operation_id,
                    PendingApprovalInfo {
                        thread_id: req.thread_id.clone(),
                        operation_id: Some(req.operation_id),
                        run_id: Some(req.run_id),
                        call_id: Some(req.call_id.clone()),
                        tool_name: Some(req.tool_name.clone()),
                        args_hash: Some(req.args_hash.clone()),
                        policy_version: Some(req.policy_version.clone()),
                        approval_deadline: Some(req.approval_deadline),
                    },
                );
                if !self.shutting_down {
                    let fail_closed_reason = match &self.approval_handler {
                        Some(handler) => {
                            let req_for_handler = req.clone();
                            let delivered = catch_unwind(AssertUnwindSafe(|| {
                                handler.on_approval_requested(req_for_handler);
                            }));
                            if delivered.is_err() {
                                Some("approval handler panicked".to_string())
                            } else {
                                None
                            }
                        }
                        None => Some("headless mode: no approval handler configured".to_string()),
                    };
                    if let Some(reason) = fail_closed_reason {
                        let deny_cmd = ResolveApprovalCommand {
                            command_id: CommandId::new(format!(
                                "host-fail-closed-deny-{}",
                                req.operation_id.0
                            )),
                            thread_id: req.thread_id,
                            runtime_incarnation: req.runtime_incarnation,
                            operation_id: req.operation_id,
                            call_id: req.call_id,
                            args_hash: req.args_hash,
                            policy_version: req.policy_version,
                            decision: ApprovalDecision::Deny,
                            reason: Some(reason),
                        };
                        let _ = self
                            .internal_tx
                            .send(InternalMessage::HeadlessApprovalDenied(deny_cmd));
                    }
                }
            }
            Operation::PersistCommitBatch(op) if self.allow_persist_dispatch => {
                self.dispatch_persist_commit_batch(op);
            }
            Operation::DeleteThread(op) if self.allow_persist_dispatch => {
                self.dispatch_delete_thread(op);
            }
            Operation::LoadThread(op) if self.allow_new_work_dispatch => {
                self.dispatch_load_thread(op);
            }
            Operation::CreateThread(op) if self.allow_new_work_dispatch => {
                self.dispatch_create_thread(op);
            }
            Operation::ForkThread(op) if self.allow_new_work_dispatch => {
                self.dispatch_fork_thread(op);
            }
            Operation::RunModel(op) if self.allow_new_work_dispatch => {
                self.dispatch_run_model(op);
            }
            Operation::AuthorizeTool(op) if self.allow_new_work_dispatch => {
                self.dispatch_authorize_tool(op);
            }
            Operation::RunTool(op) if self.allow_new_work_dispatch => {
                self.dispatch_run_tool(op);
            }
            Operation::CompactContext(op) if self.allow_new_work_dispatch => {
                self.dispatch_compact_context(op);
            }
            _ => {}
        }
    }

    fn spawn_permit_worker<T, F, Fut, M>(
        &mut self,
        reg: WorkerRegistration,
        close_stream_gate: Option<(RuntimeIncarnation, OperationId)>,
        run_fn: F,
        map_join: M,
    ) where
        T: Send + 'static,
        F: FnOnce(CancelSignal) -> Fut + Send + 'static,
        Fut: Future<Output = T> + Send + 'static,
        M: FnOnce(Result<T, tokio::task::JoinError>) -> OperationResult + Send + 'static,
    {
        let operation_id = reg.operation_id;
        let (cancel_signal, physically_exited) = self.workers.register(reg);
        let semaphore = Arc::clone(&self.worker_semaphore);
        let egress_gate = close_stream_gate.map(|key| (Arc::clone(&self.egress_gate), key));
        let internal_tx = self.internal_tx.clone();

        tokio::spawn(async move {
            let permit = tokio::select! {
                biased;
                () = cancel_signal.cancelled() => {
                    if let Some((gate, (incarnation, op_id))) = &egress_gate {
                        gate.close_operation(*incarnation, *op_id);
                    }
                    physically_exited.store(true, Ordering::SeqCst);
                    let _ = internal_tx.send(InternalMessage::WorkerCompleted {
                        operation_id,
                        result: None,
                    });
                    return;
                }
                permit_res = semaphore.acquire_owned() => {
                    match permit_res {
                        Ok(p) => p,
                        Err(_) => {
                            if let Some((gate, (incarnation, op_id))) = &egress_gate {
                                gate.close_operation(*incarnation, *op_id);
                            }
                            physically_exited.store(true, Ordering::SeqCst);
                            let _ = internal_tx.send(InternalMessage::WorkerCompleted {
                                operation_id,
                                result: None,
                            });
                            return;
                        }
                    }
                }
            };

            let join = tokio::spawn(run_fn(cancel_signal)).await;

            // Immediately close any stream egress gate and mark physically exited before releasing permit.
            if let Some((gate, (incarnation, op_id))) = &egress_gate {
                gate.close_operation(*incarnation, *op_id);
            }
            physically_exited.store(true, Ordering::SeqCst);
            drop(permit);

            let result = map_join(join);
            let _ = internal_tx.send(InternalMessage::WorkerCompleted {
                operation_id,
                result: Some(result),
            });
        });
    }

    fn spawn_storage_worker<T, F, M>(
        &mut self,
        reg: WorkerRegistration,
        blocking_fn: F,
        map_join: M,
    ) where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
        M: FnOnce(Result<T, tokio::task::JoinError>) -> OperationResult + Send + 'static,
    {
        let operation_id = reg.operation_id;
        let (_cancel_signal, physically_exited) = self.workers.register(reg);
        let internal_tx = self.internal_tx.clone();

        tokio::spawn(async move {
            let join = tokio::task::spawn_blocking(blocking_fn).await;
            physically_exited.store(true, Ordering::SeqCst);
            let result = map_join(join);
            let _ = internal_tx.send(InternalMessage::WorkerCompleted {
                operation_id,
                result: Some(result),
            });
        });
    }

    fn dispatch_run_model(&mut self, op: RunModelOperation) {
        let gate_key = StreamGateKey {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            attempt: op.attempt,
        };
        self.egress_gate.open(gate_key);

        let emitted_any = Arc::new(AtomicBool::new(false));
        let stream_emitter = StreamEmitter::new(
            Arc::clone(&self.egress_gate),
            gate_key,
            op.thread_id.clone(),
            op.run_id,
            op.step_id,
            Arc::clone(&emitted_any),
        );

        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::RunModel,
            thread_id: op.thread_id.clone(),
            run_id: Some(op.run_id),
            step_id: Some(op.step_id),
            attempt: Some(op.attempt),
            supports_cancel: self.model_provider.supports_cancel(),
            side_effect_status: SideEffectStatus::None,
            started_at: self.last_step_time,
        };
        let provider = Arc::clone(&self.model_provider);
        let op_for_worker = op.clone();
        let close_gate = Some((op.runtime_incarnation, op.operation_id));

        self.spawn_permit_worker(
            reg,
            close_gate,
            move |cancel| async move {
                let ctx = ModelExecutionContext {
                    stream: stream_emitter,
                    cancel,
                };
                provider.run_model(op_for_worker, ctx).await
            },
            move |join| {
                let any_streamed = emitted_any.load(Ordering::SeqCst);
                match join {
                    Ok(output) => {
                        let emitted_partial = output.emitted_partial_output || any_streamed;
                        match output.outcome {
                            Ok(response) => OperationResult::model_ok(
                                op.runtime_incarnation,
                                op.operation_id,
                                op.thread_id,
                                op.run_id,
                                op.step_id,
                                op.attempt,
                                emitted_partial,
                                response,
                            ),
                            Err(error) => OperationResult::model_err(
                                op.runtime_incarnation,
                                op.operation_id,
                                op.thread_id,
                                op.run_id,
                                op.step_id,
                                op.attempt,
                                emitted_partial,
                                error,
                            ),
                        }
                    }
                    Err(join_err) => OperationResult::model_err(
                        op.runtime_incarnation,
                        op.operation_id,
                        op.thread_id,
                        op.run_id,
                        op.step_id,
                        op.attempt,
                        any_streamed,
                        OperationError::worker_panic(
                            OperationKind::RunModel,
                            extract_join_error_message(join_err),
                            SideEffectStatus::None,
                        ),
                    ),
                }
            },
        );
    }

    fn dispatch_authorize_tool(&mut self, op: AuthorizeToolOperation) {
        let Some(authorizer) = self.tool_authorizer.as_ref().map(Arc::clone) else {
            let result = OperationResult::authorize_tool_ok(
                op.runtime_incarnation,
                op.operation_id,
                op.thread_id,
                op.run_id,
                op.step_id,
                op.call_id,
                ToolAuthorizationDecision::deny("no tool authorizer configured")
                    .with_code("no_tool_authorizer"),
            );
            let _ = self.internal_tx.send(InternalMessage::WorkerCompleted {
                operation_id: op.operation_id,
                result: Some(result),
            });
            return;
        };

        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::AuthorizeTool,
            thread_id: op.thread_id.clone(),
            run_id: Some(op.run_id),
            step_id: Some(op.step_id),
            attempt: None,
            supports_cancel: authorizer.supports_cancel(),
            side_effect_status: SideEffectStatus::None,
            started_at: self.last_step_time,
        };
        let op_for_worker = op.clone();

        self.spawn_permit_worker(
            reg,
            None,
            move |cancel| async move {
                authorizer
                    .authorize_tool(op_for_worker, ToolAuthorizationContext { cancel })
                    .await
            },
            move |join| match join {
                Ok(Ok(decision)) => OperationResult::authorize_tool_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.run_id,
                    op.step_id,
                    op.call_id,
                    decision,
                ),
                Ok(Err(error)) => OperationResult::authorize_tool_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.run_id,
                    op.step_id,
                    op.call_id,
                    error.with_side_effect_status(SideEffectStatus::None),
                ),
                Err(join_err) => OperationResult::authorize_tool_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.run_id,
                    op.step_id,
                    op.call_id,
                    OperationError::worker_panic(
                        OperationKind::AuthorizeTool,
                        extract_join_error_message(join_err),
                        SideEffectStatus::None,
                    ),
                ),
            },
        );
    }

    fn dispatch_run_tool(&mut self, op: RunToolOperation) {
        let Some(runner) = self.tool_runner.as_ref().map(Arc::clone) else {
            let result = OperationResult::tool_err(
                op.runtime_incarnation,
                op.operation_id,
                op.thread_id,
                op.run_id,
                op.step_id,
                op.call_id,
                OperationError::tool(
                    ToolFailureKind::ExecutionFailed,
                    "no tool runner configured",
                    SideEffectStatus::None,
                ),
            );
            let _ = self.internal_tx.send(InternalMessage::WorkerCompleted {
                operation_id: op.operation_id,
                result: Some(result),
            });
            return;
        };

        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::RunTool,
            thread_id: op.thread_id.clone(),
            run_id: Some(op.run_id),
            step_id: Some(op.step_id),
            attempt: None,
            supports_cancel: runner.supports_cancel(),
            side_effect_status: SideEffectStatus::Unknown,
            started_at: self.last_step_time,
        };
        let op_for_worker = op.clone();

        self.spawn_permit_worker(
            reg,
            None,
            move |cancel| async move {
                runner
                    .run_tool(op_for_worker, ToolExecutionContext { cancel })
                    .await
            },
            move |join| match join {
                Ok(Ok(output)) => OperationResult::tool_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.run_id,
                    op.step_id,
                    op.call_id,
                    output,
                ),
                Ok(Err(error)) => OperationResult::tool_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.run_id,
                    op.step_id,
                    op.call_id,
                    error,
                ),
                Err(join_err) => {
                    let se = if op.read_only {
                        SideEffectStatus::None
                    } else {
                        SideEffectStatus::Unknown
                    };
                    OperationResult::tool_err(
                        op.runtime_incarnation,
                        op.operation_id,
                        op.thread_id,
                        op.run_id,
                        op.step_id,
                        op.call_id,
                        OperationError::worker_panic(
                            OperationKind::RunTool,
                            extract_join_error_message(join_err),
                            se,
                        ),
                    )
                }
            },
        );
    }

    fn dispatch_compact_context(&mut self, op: CompactContextOperation) {
        let Some(compactor) = self.compactor.as_ref().map(Arc::clone) else {
            let result = OperationResult::compaction_err(
                op.runtime_incarnation,
                op.operation_id,
                op.thread_id,
                op.source_leaf_id,
                op.context_hash,
                OperationError::compaction_failed("no compactor configured"),
            );
            let _ = self.internal_tx.send(InternalMessage::WorkerCompleted {
                operation_id: op.operation_id,
                result: Some(result),
            });
            return;
        };

        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::CompactContext,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: compactor.supports_cancel(),
            side_effect_status: SideEffectStatus::None,
            started_at: self.last_step_time,
        };
        let op_for_worker = op.clone();

        self.spawn_permit_worker(
            reg,
            None,
            move |cancel| async move {
                compactor
                    .compact_context(op_for_worker, CompactionExecutionContext { cancel })
                    .await
            },
            move |join| match join {
                Ok(Ok(summary)) => OperationResult::compaction_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.source_leaf_id,
                    op.context_hash,
                    summary,
                ),
                Ok(Err(error)) => OperationResult::compaction_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.source_leaf_id,
                    op.context_hash,
                    error.with_side_effect_status(SideEffectStatus::None),
                ),
                Err(join_err) => OperationResult::compaction_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    op.source_leaf_id,
                    op.context_hash,
                    OperationError::worker_panic(
                        OperationKind::CompactContext,
                        extract_join_error_message(join_err),
                        SideEffectStatus::None,
                    ),
                ),
            },
        );
    }

    /// Dispatches `PersistCommitBatch` on a dedicated non-starvable persistence lane
    /// (independent of `worker_semaphore` so hung model/tool workers cannot starve commits).
    fn dispatch_persist_commit_batch(&mut self, op: PersistCommitBatchOperation) {
        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::PersistCommitBatch,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: false,
            side_effect_status: SideEffectStatus::Unknown,
            started_at: self.last_step_time,
        };
        let store = Arc::clone(&self.store);
        let owner_epoch = self.owner_epoch;
        let checkpoint_id = op.batch.checkpoint_id;
        let batch = op.batch;

        self.spawn_storage_worker(
            reg,
            move || store.commit_batch(owner_epoch, &batch, None),
            move |join| match join {
                Ok(Ok(_receipt)) => OperationResult::persist_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    checkpoint_id,
                ),
                Ok(Err(store_err)) => OperationResult::persist_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    checkpoint_id,
                    store_err.to_operation_error(),
                ),
                Err(join_err) => OperationResult::persist_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    checkpoint_id,
                    OperationError::worker_panic(
                        OperationKind::PersistCommitBatch,
                        extract_join_error_message(join_err),
                        SideEffectStatus::Unknown,
                    ),
                ),
            },
        );
    }

    /// Dispatches `LoadThread` on the dedicated non-starvable storage lane so cold Durable
    /// threads hydrate seamlessly from `SqliteStore` / `MemoryStore`.
    fn dispatch_load_thread(&mut self, op: LoadThreadOperation) {
        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::LoadThread,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: false,
            side_effect_status: SideEffectStatus::None,
            started_at: self.last_step_time,
        };
        let store = Arc::clone(&self.store);
        let tid_for_store = op.thread_id.clone();

        self.spawn_storage_worker(
            reg,
            move || store.load_thread(&tid_for_store),
            move |join| match join {
                Ok(Ok(Some(stored))) => OperationResult::load_thread_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    stored.entries,
                    stored.leaf_id,
                    stored.persisted_watermark,
                ),
                Ok(Ok(None)) => OperationResult::load_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id.clone(),
                    StoreError::ThreadNotFound {
                        thread_id: op.thread_id,
                    }
                    .to_operation_error()
                    .with_side_effect_status(SideEffectStatus::None),
                ),
                Ok(Err(store_err)) => OperationResult::load_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    store_err
                        .to_operation_error()
                        .with_side_effect_status(SideEffectStatus::None),
                ),
                Err(join_err) => OperationResult::load_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    OperationError::worker_panic(
                        OperationKind::LoadThread,
                        extract_join_error_message(join_err),
                        SideEffectStatus::None,
                    ),
                ),
            },
        );
    }

    /// Dispatches `CreateThread` on the dedicated non-starvable storage lane so durable child
    /// creation cannot be starved by hung model/tool workers.
    fn dispatch_create_thread(&mut self, op: CreateThreadOperation) {
        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::CreateThread,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: false,
            side_effect_status: SideEffectStatus::Unknown,
            started_at: self.last_step_time,
        };
        let store = Arc::clone(&self.store);
        let owner_epoch = self.owner_epoch;
        let leaf_id = op.initial_entries.last().map(|e| e.entry_id);
        let stored = StoredThread {
            thread_id: op.thread_id.clone(),
            parent_thread_id: op.parent_thread_id.clone(),
            leaf_id,
            persisted_watermark: leaf_id,
            entries: op.initial_entries,
        };

        self.spawn_storage_worker(
            reg,
            move || store.create_thread(owner_epoch, &stored),
            move |join| match join {
                Ok(Ok(())) => OperationResult::create_thread_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                ),
                Ok(Err(store_err)) => OperationResult::create_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    store_err.to_operation_error(),
                ),
                Err(join_err) => OperationResult::create_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    OperationError::worker_panic(
                        OperationKind::CreateThread,
                        extract_join_error_message(join_err),
                        SideEffectStatus::Unknown,
                    ),
                ),
            },
        );
    }

    /// Dispatches `ForkThread` on the dedicated non-starvable storage lane so atomic durable
    /// forks persist cleanly without being starved by model/tool workers.
    fn dispatch_fork_thread(&mut self, op: ForkThreadOperation) {
        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::ForkThread,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: false,
            side_effect_status: SideEffectStatus::Unknown,
            started_at: self.last_step_time,
        };
        let store = Arc::clone(&self.store);
        let owner_epoch = self.owner_epoch;
        let leaf_id = op.seed_entries.last().map(|e| e.entry_id);
        let source_id = op.source_thread_id.clone();
        let target = StoredThread {
            thread_id: op.thread_id.clone(),
            parent_thread_id: op.parent_thread_id.or(Some(op.source_thread_id)),
            leaf_id,
            persisted_watermark: leaf_id,
            entries: op.seed_entries,
        };

        self.spawn_storage_worker(
            reg,
            move || store.fork_thread(owner_epoch, &source_id, &target),
            move |join| match join {
                Ok(Ok(())) => OperationResult::fork_thread_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                ),
                Ok(Err(store_err)) => OperationResult::fork_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    store_err.to_operation_error(),
                ),
                Err(join_err) => OperationResult::fork_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    OperationError::worker_panic(
                        OperationKind::ForkThread,
                        extract_join_error_message(join_err),
                        SideEffectStatus::Unknown,
                    ),
                ),
            },
        );
    }

    /// Dispatches `DeleteThread` on the dedicated non-starvable storage lane so orphan cleanup
    /// cannot be starved by hung model/tool workers and still runs during graceful quiescence.
    fn dispatch_delete_thread(&mut self, op: DeleteThreadOperation) {
        let reg = WorkerRegistration {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::DeleteThread,
            thread_id: op.thread_id.clone(),
            run_id: None,
            step_id: None,
            attempt: None,
            supports_cancel: false,
            side_effect_status: SideEffectStatus::Unknown,
            started_at: self.last_step_time,
        };
        let store = Arc::clone(&self.store);
        let owner_epoch = self.owner_epoch;
        let tid_for_store = op.thread_id.clone();

        self.spawn_storage_worker(
            reg,
            move || store.delete_thread(owner_epoch, &tid_for_store),
            move |join| match join {
                Ok(Ok(())) => OperationResult::delete_thread_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                ),
                Ok(Err(store_err)) => OperationResult::delete_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    store_err.to_operation_error(),
                ),
                Err(join_err) => OperationResult::delete_thread_err(
                    op.runtime_incarnation,
                    op.operation_id,
                    op.thread_id,
                    OperationError::worker_panic(
                        OperationKind::DeleteThread,
                        extract_join_error_message(join_err),
                        SideEffectStatus::Unknown,
                    ),
                ),
            },
        );
    }
}

fn extract_join_error_message(err: tokio::task::JoinError) -> String {
    if err.is_panic() {
        let payload: Box<dyn Any + Send> = err.into_panic();
        if let Some(s) = payload.downcast_ref::<&str>() {
            format!("worker panicked: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("worker panicked: {s}")
        } else {
            "worker panicked with non-string payload".to_string()
        }
    } else if err.is_cancelled() {
        "worker task cancelled".to_string()
    } else {
        format!("worker join error: {err}")
    }
}
