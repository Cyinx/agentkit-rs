//! # `agentkit-runtime-host`
//!
//! Single-writer Tokio driver that exclusively owns an [`agentkit_runtime_core::Runtime`],
//! executes external operations off-loop under bounded concurrency, enforces a lightweight stream
//! egress gate on transient deltas, tracks host-side cancellation acknowledgements and in-doubt
//! workers, isolates worker and listener panics, and coordinates graceful or forced shutdown.
//!
//! Plug any LLM SDK, policy evaluator, tool runner, approval UI, compactor, and durable
//! [`agentkit_runtime_store::Store`] into [`ModelProvider`], [`ToolAuthorizer`], [`ToolRunner`],
//! [`ApprovalHandler`], and [`Compactor`].

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AttachThreadSpec, AuthorizeToolOperation, CheckpointId, ColdThreadSpec, CommandAck,
    CompactContextOperation, CompactionSummary, CoreError, GraphView, LogicalTime, ModelResponse,
    OperationError, PersistenceMode, PromptCommand, RequestApprovalOperation, RestorePolicy,
    RunModelOperation, RunOutcome, RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, RuntimeEventPayload, RuntimeSnapshot, SideEffectStatus, StepOutput, ThreadId,
    ThreadStatus, ThreadView, ToolAuthorizationDecision, ToolFailureKind,
};
use agentkit_runtime_store::{OwnerEpoch, Store, StoreError};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{Semaphore, broadcast, mpsc, oneshot};
use tokio::time::Instant;

mod owner_loop;
pub mod shutdown;
pub mod stream;
pub mod worker;

pub use shutdown::{
    PendingApprovalInfo, ShutdownMode, ShutdownOutcome, ShutdownReport, ThreadCommitWatermark,
};
pub use stream::{
    CrossLaneSequencer, ModelStreamDelta, MonotonicCrossLaneSequencer, SequencedEnvelope,
    SequencedItem, StreamDeltaPayload, StreamEmitter, StreamGateKey,
};
pub use worker::{CancelAck, CancelAckRecord, CancelSignal, InDoubtWorker};

use owner_loop::{ClientRequest, OwnerLoop};
use stream::StreamEgressGate;
use worker::WorkerRegistry;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Monotonic logical clock abstraction injected into `Host`.
pub trait Clock: Send + Sync + 'static {
    fn now(&self) -> LogicalTime;
}

/// Default `Clock` backed by `tokio::time::Instant`, advancing seamlessly in lockstep with
/// `tokio::time::pause()` in tests and wall-clock monotonic time in production.
#[derive(Debug)]
pub struct TokioClock {
    origin: Instant,
    base_ms: u64,
}

impl TokioClock {
    pub fn starting_at(base: LogicalTime) -> Self {
        Self {
            origin: Instant::now(),
            base_ms: base.as_millis(),
        }
    }
}

impl Clock for TokioClock {
    fn now(&self) -> LogicalTime {
        let elapsed_ms = self.origin.elapsed().as_millis();
        let elapsed_u64 = u64::try_from(elapsed_ms).unwrap_or(u64::MAX);
        LogicalTime::from_millis(self.base_ms.saturating_add(elapsed_u64))
    }
}

/// Output returned by an external `ModelProvider` for a single `RunModel` attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelExecutionOutput {
    pub emitted_partial_output: bool,
    pub outcome: Result<ModelResponse, OperationError>,
}

/// Execution context passed by `Host` into `ModelProvider::run_model`, providing gated
/// transient streaming and cooperative cancellation.
#[derive(Clone)]
pub struct ModelExecutionContext {
    pub stream: StreamEmitter,
    pub cancel: CancelSignal,
}

/// External provider adapter seam for executing `Operation::RunModel` off the single-writer loop.
pub trait ModelProvider: Send + Sync + 'static {
    fn run_model(
        &self,
        op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput>;

    /// Whether this provider supports cooperative cancellation via `ModelExecutionContext.cancel`.
    /// Returning `false` causes `Host` to record `CancelAck::Unsupported` on cancel.
    fn supports_cancel(&self) -> bool {
        true
    }

    /// Invoked by `Host` during shutdown resource release after event draining.
    fn close(&self) {}
}

/// Execution context passed by `Host` into `ToolAuthorizer::authorize_tool`.
#[derive(Clone)]
pub struct ToolAuthorizationContext {
    pub cancel: CancelSignal,
}

/// External pre-execution policy, hook, and argument-canonicalization seam for
/// `Operation::AuthorizeTool` off the single-writer loop (ADR-0002).
pub trait ToolAuthorizer: Send + Sync + 'static {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>>;

    /// Whether this authorizer supports cooperative cancellation via `ToolAuthorizationContext.cancel`.
    fn supports_cancel(&self) -> bool {
        true
    }

    /// Invoked by `Host` during shutdown resource release after event draining.
    fn close(&self) {}
}

/// Permissive [`ToolAuthorizer`] that canonicalizes tool arguments (RFC 8785 JCS), computes
/// their SHA-256 `args_hash`, and unconditionally returns [`ToolAuthorizationDecision::allow`].
///
/// # Warning
///
/// **Intended for local prototypes, demos, and tests only.** Production applications should
/// implement a real [`ToolAuthorizer`] that enforces schema validation, scope checks, deny
/// rules, and human approval policies before permitting side-effecting tool execution.
#[derive(Debug, Default, Clone, Copy)]
pub struct AllowAllAuthorizer;

impl ToolAuthorizer for AllowAllAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            ToolAuthorizationDecision::allow(op.raw_arguments).map_err(|err| {
                OperationError::tool(
                    ToolFailureKind::MalformedArguments,
                    err.to_string(),
                    SideEffectStatus::None,
                )
            })
        })
    }
}

/// Execution context passed by `Host` into `ToolRunner::run_tool`.
#[derive(Clone)]
pub struct ToolExecutionContext {
    pub cancel: CancelSignal,
}

/// External tool execution seam for `Operation::RunTool` off the single-writer loop.
pub trait ToolRunner: Send + Sync + 'static {
    fn run_tool(
        &self,
        op: RunToolOperation,
        ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>>;

    /// Whether this tool runner supports cooperative cancellation via `ToolExecutionContext.cancel`.
    fn supports_cancel(&self) -> bool {
        true
    }

    /// Invoked by `Host` during shutdown resource release after event draining.
    fn close(&self) {}
}

/// External presentation/routing seam for `Operation::RequestApproval`.
///
/// Per ADR-0003, `RequestApproval` has NO `OperationResult`: this handler presents or routes
/// the frozen `RequestApprovalOperation` to an external client/UI, and human decisions MUST
/// enter `Host` exclusively via `HostHandle::submit_command(RuntimeCommand::ResolveApproval(...))`.
///
/// When `HostConfig::approval_handler` is `None` (headless mode), `Host` fails closed
/// immediately by submitting a `ResolveApproval(Deny)` command rather than hanging or
/// auto-approving.
pub trait ApprovalHandler: Send + Sync + 'static {
    fn on_approval_requested(&self, op: RequestApprovalOperation);

    /// Invoked by `Host` during shutdown resource release after event draining.
    fn close(&self) {}
}

/// Execution context passed by `Host` into `Compactor::compact_context`, providing
/// cooperative cancellation.
#[derive(Clone)]
pub struct CompactionExecutionContext {
    pub cancel: CancelSignal,
}

/// External context-compaction adapter seam for `Operation::CompactContext` off the
/// single-writer loop.
///
/// Implementations may either invoke standard model-backed summarization or call a dedicated
/// remote compaction endpoint (such as `/responses/compact`), returning a canonical
/// `CompactionSummary` over the single `Operation::CompactContext` /
/// `OperationResult::Compaction` protocol path.
pub trait Compactor: Send + Sync + 'static {
    fn compact_context(
        &self,
        op: CompactContextOperation,
        ctx: CompactionExecutionContext,
    ) -> BoxFuture<'_, Result<CompactionSummary, OperationError>>;

    /// Whether this compactor supports cooperative cancellation via `CompactionExecutionContext.cancel`.
    fn supports_cancel(&self) -> bool {
        true
    }

    /// Invoked by `Host` during shutdown resource release after event draining.
    fn close(&self) {}
}

/// Host-side event observer isolated via `catch_unwind` (never invoked inside `agentkit-runtime-core`).
pub trait EventListener: Send + Sync + 'static {
    fn on_event(&self, event: &RuntimeEvent);
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HostError {
    #[error(transparent)]
    Core(#[from] CoreError),

    #[error(transparent)]
    Store(#[from] StoreError),

    #[error("no persisted checkpoint found in store")]
    NoCheckpoint,

    #[error("host is shutting down and no longer accepting new commands")]
    ShuttingDown,

    #[error("host owner loop has stopped")]
    HostStopped,
}

#[non_exhaustive]
pub struct HostConfig {
    pub owner_epoch: OwnerEpoch,
    pub max_concurrent_workers: usize,
    pub event_channel_capacity: usize,
    pub stream_channel_capacity: usize,
    pub default_shutdown_timeout: Duration,
    pub max_shutdown_persist_retries: u32,
    pub clock: Option<Arc<dyn Clock>>,
    pub event_listeners: Vec<Arc<dyn EventListener>>,
    /// Optional cross-lane total-order sequencer merging `RuntimeEvent` and gated `ModelStreamDelta`.
    /// Defaults to `None` (the lightweight active-operation stream egress gate is ALWAYS active).
    pub cross_lane_sequencer: Option<Arc<dyn CrossLaneSequencer>>,
    /// Optional external authorizer for `Operation::AuthorizeTool`.
    /// When `None`, `Host` fails closed by returning `ToolAuthorizationDecision::Deny`.
    pub tool_authorizer: Option<Arc<dyn ToolAuthorizer>>,
    /// Optional external runner for `Operation::RunTool`.
    /// When `None`, `Host` fails closed by returning a machine-readable `OperationError`.
    pub tool_runner: Option<Arc<dyn ToolRunner>>,
    /// Optional external approval presenter/router for `Operation::RequestApproval`.
    /// When `None` (headless mode), `Host` fails closed immediately by denying approval requests.
    pub approval_handler: Option<Arc<dyn ApprovalHandler>>,
    /// Optional external compactor for `Operation::CompactContext` (supporting both standard
    /// model-backed summarization and dedicated remote compaction endpoints).
    /// When `None`, `Host` fails closed by returning `OperationError::compaction_failed`.
    pub compactor: Option<Arc<dyn Compactor>>,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self::new(OwnerEpoch::INITIAL)
    }
}

impl HostConfig {
    pub fn new(owner_epoch: OwnerEpoch) -> Self {
        Self {
            owner_epoch,
            max_concurrent_workers: 8,
            event_channel_capacity: 256,
            stream_channel_capacity: 256,
            default_shutdown_timeout: Duration::from_secs(5),
            max_shutdown_persist_retries: 3,
            clock: None,
            event_listeners: Vec::new(),
            cross_lane_sequencer: None,
            tool_authorizer: None,
            tool_runner: None,
            approval_handler: None,
            compactor: None,
        }
    }

    pub fn with_max_concurrent_workers(mut self, max_concurrent_workers: usize) -> Self {
        self.max_concurrent_workers = max_concurrent_workers;
        self
    }

    pub fn with_event_channel_capacity(mut self, capacity: usize) -> Self {
        self.event_channel_capacity = capacity;
        self
    }

    pub fn with_stream_channel_capacity(mut self, capacity: usize) -> Self {
        self.stream_channel_capacity = capacity;
        self
    }

    pub fn with_default_shutdown_timeout(mut self, timeout: Duration) -> Self {
        self.default_shutdown_timeout = timeout;
        self
    }

    pub fn with_max_shutdown_persist_retries(mut self, retries: u32) -> Self {
        self.max_shutdown_persist_retries = retries;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn with_event_listener(mut self, listener: Arc<dyn EventListener>) -> Self {
        self.event_listeners.push(listener);
        self
    }

    pub fn with_cross_lane_sequencer(mut self, sequencer: Arc<dyn CrossLaneSequencer>) -> Self {
        self.cross_lane_sequencer = Some(sequencer);
        self
    }

    pub fn with_tool_authorizer(mut self, authorizer: Arc<dyn ToolAuthorizer>) -> Self {
        self.tool_authorizer = Some(authorizer);
        self
    }

    pub fn with_tool_runner(mut self, runner: Arc<dyn ToolRunner>) -> Self {
        self.tool_runner = Some(runner);
        self
    }

    pub fn with_approval_handler(mut self, handler: Arc<dyn ApprovalHandler>) -> Self {
        self.approval_handler = Some(handler);
        self
    }

    pub fn with_compactor(mut self, compactor: Arc<dyn Compactor>) -> Self {
        self.compactor = Some(compactor);
        self
    }
}

/// Single-writer Tokio driver that exclusively owns a `Runtime`, executes off-loop workers
/// under a bounded concurrency cap, enforces the lightweight stream egress gate, tracks
/// Host-side `CancelAck` / in-doubt workers, isolates panics, and coordinates shutdown.
pub struct Host;

impl Host {
    pub fn spawn(
        runtime: Runtime,
        store: Arc<dyn Store>,
        model_provider: Arc<dyn ModelProvider>,
        config: HostConfig,
    ) -> HostHandle {
        Self::spawn_internal(runtime, None, None, None, store, model_provider, config)
    }

    /// Spawns a `Host` around an already-restored `Runtime` and its recovery `StepOutput`,
    /// immediately processing recovery events, presenting preserved `RequestApproval` ops,
    /// dispatching `DeleteThread`/`PersistCommitBatch`, and arming `next_wakeup`.
    pub fn spawn_restored(
        runtime: Runtime,
        initial_output: StepOutput,
        store: Arc<dyn Store>,
        model_provider: Arc<dyn ModelProvider>,
        config: HostConfig,
    ) -> HostHandle {
        Self::spawn_internal(
            runtime,
            Some(initial_output),
            None,
            None,
            store,
            model_provider,
            config,
        )
    }

    /// End-to-end startup recovery path from a durable `Store` (e.g. reopened `SqliteStore`):
    /// loads the latest committed `RuntimeSnapshot`, hydrates active/loaded durable transcripts,
    /// scans disk orphans via `Store::scan_orphan_threads()`, drives `Runtime::restore_with_orphans`,
    /// and starts the single-writer `OwnerLoop` after processing all initial recovery outputs.
    pub async fn restore(
        runtime_config: RuntimeConfig,
        store: Arc<dyn Store>,
        model_provider: Arc<dyn ModelProvider>,
        mut config: HostConfig,
        restore_policy: RestorePolicy,
    ) -> Result<(HostHandle, StepOutput), HostError> {
        let store_for_load = Arc::clone(&store);
        let (snapshot, attached_transcripts, orphan_thread_ids) =
            tokio::task::spawn_blocking(move || -> Result<_, HostError> {
                let Some(snapshot) = store_for_load.load_checkpoint()? else {
                    return Err(HostError::NoCheckpoint);
                };
                let mut attached = BTreeMap::new();
                for t in &snapshot.threads {
                    let should_eager_load = t.persistence_mode == PersistenceMode::Durable
                        && (t.loaded
                            || t.active_run.is_some()
                            || t.active_wait.is_some()
                            || t.active_compaction.is_some()
                            || t.status == ThreadStatus::WaitingApproval);
                    if should_eager_load
                        && let Some(stored) = store_for_load.load_thread(&t.thread_id)?
                    {
                        attached.insert(t.thread_id.clone(), stored.entries);
                    }
                }
                let orphans = store_for_load.scan_orphan_threads()?;
                Ok((snapshot, attached, orphans))
            })
            .await
            .map_err(|_| HostError::HostStopped)??;

        let last_committed_cp = if snapshot.counters.next_checkpoint_id > 1 {
            Some(CheckpointId(snapshot.counters.next_checkpoint_id - 1))
        } else {
            None
        };

        let clock: Arc<dyn Clock> = config
            .clock
            .take()
            .unwrap_or_else(|| Arc::new(TokioClock::starting_at(snapshot.last_logical_time)));
        let restore_time = clock.now().max(snapshot.last_logical_time);
        config.clock = Some(clock);

        let (runtime, restore_output) = Runtime::restore_with_orphans(
            runtime_config,
            snapshot,
            attached_transcripts,
            orphan_thread_ids,
            restore_time,
            restore_policy,
        )?;

        let (ready_tx, ready_rx) = oneshot::channel();
        let handle = Self::spawn_internal(
            runtime,
            Some(restore_output.clone()),
            last_committed_cp,
            Some(ready_tx),
            store,
            model_provider,
            config,
        );
        let _ = ready_rx.await;

        Ok((handle, restore_output))
    }

    fn spawn_internal(
        runtime: Runtime,
        initial_step_output: Option<StepOutput>,
        last_committed_checkpoint_id: Option<CheckpointId>,
        startup_ready_tx: Option<oneshot::Sender<()>>,
        store: Arc<dyn Store>,
        model_provider: Arc<dyn ModelProvider>,
        config: HostConfig,
    ) -> HostHandle {
        let initial_time = runtime.inspect_graph().last_logical_time;
        let clock: Arc<dyn Clock> = config
            .clock
            .unwrap_or_else(|| Arc::new(TokioClock::starting_at(initial_time)));
        let max_workers = config.max_concurrent_workers.max(1);
        let event_capacity = config.event_channel_capacity.max(16);
        let stream_capacity = config.stream_channel_capacity.max(16);
        let default_shutdown_timeout = config.default_shutdown_timeout;

        let (client_tx, client_rx) = mpsc::unbounded_channel();
        let (internal_tx, internal_rx) = mpsc::unbounded_channel();
        let (event_tx, _) = broadcast::channel(event_capacity);
        let event_hub = Arc::new(Mutex::new(Some(event_tx)));
        let egress_gate = Arc::new(StreamEgressGate::new(
            stream_capacity,
            config.cross_lane_sequencer,
        ));
        let listener_panic_count = Arc::new(AtomicUsize::new(0));

        let loop_state = OwnerLoop {
            runtime,
            store,
            model_provider,
            tool_authorizer: config.tool_authorizer,
            tool_runner: config.tool_runner,
            approval_handler: config.approval_handler,
            compactor: config.compactor,
            clock,
            owner_epoch: config.owner_epoch,
            worker_semaphore: Arc::new(Semaphore::new(max_workers)),
            internal_tx,
            event_hub: Arc::clone(&event_hub),
            egress_gate: Arc::clone(&egress_gate),
            event_listeners: config.event_listeners,
            listener_panic_count: Arc::clone(&listener_panic_count),
            last_step_time: initial_time,
            next_wakeup: None,
            last_runtime_wakeup: None,
            max_shutdown_persist_retries: config.max_shutdown_persist_retries,
            workers: WorkerRegistry::default(),
            last_committed_checkpoint_id,
            tracked_approvals: BTreeMap::new(),
            initial_step_output,
            startup_ready_tx,
            shutting_down: false,
            allow_new_work_dispatch: true,
            allow_persist_dispatch: true,
        };

        tokio::spawn(loop_state.run(client_rx, internal_rx));

        HostHandle {
            client_tx,
            event_hub,
            egress_gate,
            listener_panic_count,
            default_shutdown_timeout,
        }
    }
}

/// Cloneable async client handle for submitting commands, subscribing to authoritative
/// `RuntimeEvent`s and transient `ModelStreamDelta`s, querying projections/observability,
/// and driving graceful or forced shutdown on a running `Host`.
#[derive(Clone)]
pub struct HostHandle {
    client_tx: mpsc::UnboundedSender<ClientRequest>,
    event_hub: Arc<Mutex<Option<broadcast::Sender<RuntimeEvent>>>>,
    egress_gate: Arc<StreamEgressGate>,
    listener_panic_count: Arc<AtomicUsize>,
    default_shutdown_timeout: Duration,
}

impl HostHandle {
    pub async fn attach_thread(&self, spec: AttachThreadSpec) -> Result<ThreadView, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::AttachThread { spec, reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)?
    }

    pub async fn register_cold_thread(
        &self,
        spec: ColdThreadSpec,
    ) -> Result<ThreadView, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::RegisterColdThread { spec, reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)?
    }

    pub async fn submit_command(&self, command: RuntimeCommand) -> Result<CommandAck, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::SubmitCommand { command, reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)?
    }

    /// Submits a `PromptCommand` and awaits its terminal `RunOutcome`.
    ///
    /// Subscribes to `Host`'s authoritative event stream *before* submitting the command so there
    /// is zero race window even if the run settles immediately. Returns [`HostError::HostStopped`]
    /// if the event stream closes before the run settles.
    pub async fn prompt_and_wait(&self, command: PromptCommand) -> Result<RunOutcome, HostError> {
        let mut events = self.subscribe_events();
        let ack = self.submit_command(RuntimeCommand::Prompt(command)).await?;
        let mut admitted_run_id = None;
        loop {
            match events.recv().await {
                Ok(event) => {
                    if event.thread_id == ack.thread_id
                        && event.command_id.as_ref() == Some(&ack.command_id)
                    {
                        match event.payload {
                            RuntimeEventPayload::RunStarted { .. } => {
                                admitted_run_id = event.run_id;
                            }
                            RuntimeEventPayload::RunSettled { outcome }
                                if admitted_run_id.is_none() || event.run_id == admitted_run_id =>
                            {
                                return Ok(outcome);
                            }
                            _ => {}
                        }
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return Err(HostError::HostStopped),
            }
        }
    }

    pub async fn inspect_thread(
        &self,
        thread_id: ThreadId,
    ) -> Result<Option<ThreadView>, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::InspectThread { thread_id, reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    pub async fn inspect_graph(&self) -> Result<GraphView, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::InspectGraph { reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    pub async fn snapshot(&self) -> Result<RuntimeSnapshot, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::Snapshot { reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    pub async fn add_event_listener(
        &self,
        listener: Arc<dyn EventListener>,
    ) -> Result<(), HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::AddEventListener { listener, reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)?
    }

    /// Subscribes to authoritative `RuntimeEvent`s emitted by `Runtime::step`.
    /// Returns a closed receiver once `Host` has finished draining and shutting down.
    pub fn subscribe_events(&self) -> broadcast::Receiver<RuntimeEvent> {
        let guard = self.event_hub.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(tx) => tx.subscribe(),
            None => {
                let (tx, rx) = broadcast::channel(1);
                drop(tx);
                rx
            }
        }
    }

    /// Subscribes to `Host`'s dedicated transient `ModelStreamDelta` channel guarded by the
    /// active-operation stream egress gate (strictly separate from `RuntimeEvent` & transcript).
    pub fn subscribe_stream(&self) -> broadcast::Receiver<ModelStreamDelta> {
        self.egress_gate.subscribe()
    }

    /// Number of transient deltas deterministically dropped by `Host`'s stream egress gate.
    pub fn dropped_stream_delta_count(&self) -> u64 {
        self.egress_gate.dropped_count()
    }

    /// Host-side observability query returning currently cancelled workers that have not yet
    /// physically exited (strictly outside `agentkit-runtime-core`).
    pub async fn in_doubt_workers(&self) -> Result<Vec<InDoubtWorker>, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::InDoubtWorkers { reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    /// Host-side observability query returning all recorded `CancelAck` entries
    /// (strictly outside `agentkit-runtime-core`).
    pub async fn cancel_acks(&self) -> Result<Vec<CancelAckRecord>, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::CancelAcks { reply })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    pub fn listener_panic_count(&self) -> usize {
        self.listener_panic_count.load(Ordering::SeqCst)
    }

    /// Performs graceful quiescence shutdown using `HostConfig.default_shutdown_timeout`.
    pub async fn shutdown(&self) -> Result<ShutdownReport, HostError> {
        self.shutdown_graceful(self.default_shutdown_timeout).await
    }

    /// Performs graceful quiescence shutdown bounded by `timeout`.
    pub async fn shutdown_graceful(&self, timeout: Duration) -> Result<ShutdownReport, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::Shutdown {
                mode: ShutdownMode::Graceful,
                timeout,
                reply,
            })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }

    /// Performs immediate forced shutdown without waiting for active workers or pending commits,
    /// returning an honest `ShutdownReport`.
    pub async fn shutdown_forced(&self) -> Result<ShutdownReport, HostError> {
        let (reply, rx) = oneshot::channel();
        self.client_tx
            .send(ClientRequest::Shutdown {
                mode: ShutdownMode::Forced,
                timeout: Duration::ZERO,
                reply,
            })
            .map_err(|_| HostError::HostStopped)?;
        rx.await.map_err(|_| HostError::HostStopped)
    }
}
