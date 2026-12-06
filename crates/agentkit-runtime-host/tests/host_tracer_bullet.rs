use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, LogicalTime, MessageRole, ModelFailureKind,
    ModelResponse, ModelRetryPolicy, OperationError, OperationErrorKind, PersistenceMode,
    PromptCommand, RunModelOperation, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, RuntimeEventPayload, SessionId, SetSystemPromptCommand, SideEffectStatus,
    ThreadId, ThreadStatus,
};
use agentkit_runtime_host::{
    BoxFuture, EventListener, Host, HostConfig, ModelExecutionContext, ModelExecutionOutput,
    ModelProvider,
};
use agentkit_runtime_store::{MemoryStore, OwnerEpoch, Store};
use tokio::sync::broadcast;

struct EchoModelProvider;

impl ModelProvider for EchoModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async move {
            let reply = format!(
                "ack(op={}, attempt={}, msgs={}, sp_ver={:?})",
                op.operation_id.0,
                op.attempt,
                op.messages.len(),
                op.system_prompt.as_ref().map(|s| s.version),
            );
            ModelExecutionOutput {
                emitted_partial_output: true,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    reply,
                ))),
            }
        })
    }
}

struct FlakyThenOkModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for FlakyThenOkModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Box::pin(async move {
            if call_num == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Err(OperationError::model(
                        ModelFailureKind::Transient,
                        "temporary 503",
                    )),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "recovered on retry",
                    ))),
                }
            }
        })
    }
}

struct ConcurrencyTrackingModelProvider {
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl ModelProvider for ConcurrencyTrackingModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let in_flight = Arc::clone(&self.in_flight);
        let peak = Arc::clone(&self.peak);
        Box::pin(async move {
            let current = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(current, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(30)).await;
            in_flight.fetch_sub(1, Ordering::SeqCst);
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    format!("done {}", op.thread_id),
                ))),
            }
        })
    }
}

struct PanicOnceModelProvider {
    should_panic: AtomicBool,
}

impl ModelProvider for PanicOnceModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let do_panic = self.should_panic.swap(false, Ordering::SeqCst);
        Box::pin(async move {
            if do_panic {
                panic!("simulated provider panic");
            }
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "post-panic recovery ok",
                ))),
            }
        })
    }
}

struct PanickingListener;

impl EventListener for PanickingListener {
    fn on_event(&self, _event: &RuntimeEvent) {
        panic!("broken event listener panic");
    }
}

struct RecordingListener {
    events: Arc<Mutex<Vec<RuntimeEvent>>>,
}

impl EventListener for RecordingListener {
    fn on_event(&self, event: &RuntimeEvent) {
        self.events.lock().expect("lock").push(event.clone());
    }
}

async fn wait_for_run_settled(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    thread_id: &ThreadId,
    command_id: &CommandId,
) -> RunOutcome {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = rx.recv().await.expect("event stream open");
            if &ev.thread_id == thread_id
                && ev.command_id.as_ref() == Some(command_id)
                && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
            {
                return outcome;
            }
        }
    })
    .await
    .expect("timed out waiting for RunSettled")
}

#[tokio::test]
async fn end_to_end_prompt_to_model_settled_and_committed_to_memory_store() {
    let config = RuntimeConfig::new(SessionId::new("host-e2e"));
    let runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let model = Arc::new(EchoModelProvider);

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        model,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach root");

    host.submit_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-1"), root.clone(), "be concise"),
    ))
    .await
    .expect("set system prompt");

    let prompt_cmd = CommandId::new("prompt-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "say hi",
    )))
    .await
    .expect("submit prompt");

    let outcome = wait_for_run_settled(&mut events, &root, &prompt_cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Wait for durable CommitPersisted event covering the settled leaf_id so both Store and Runtime
    // have confirmed the final CommitBatch watermark.
    let expected_leaf = host
        .inspect_thread(root.clone())
        .await
        .expect("inspect")
        .expect("thread exists")
        .leaf_id;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = events.recv().await.expect("event stream open");
            if ev.thread_id == root
                && let RuntimeEventPayload::CommitPersisted {
                    persisted_watermark,
                    ..
                } = ev.payload
                && persisted_watermark == expected_leaf
            {
                break;
            }
        }
    })
    .await
    .expect("timed out waiting for CommitPersisted");

    let stored = store
        .load_thread(&root)
        .expect("load thread")
        .expect("stored thread exists");
    assert_eq!(stored.persisted_watermark, expected_leaf);
    assert_eq!(stored.entries.len(), 3); // system prompt + user + assistant

    assert!(store.load_checkpoint().expect("load cp").is_some());
    let view = host
        .inspect_thread(root.clone())
        .await
        .expect("inspect")
        .expect("exists");
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.persisted_watermark, view.leaf_id);

    host.shutdown().await.expect("shutdown");
}

#[tokio::test(start_paused = true)]
async fn host_drives_model_retry_with_next_wakeup_timer() {
    let mut config = RuntimeConfig::new(SessionId::new("host-retry"));
    config.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(250)
        .with_max_backoff_ms(1_000)
        .with_backoff_multiplier(2);
    let runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let model = Arc::new(FlakyThenOkModelProvider {
        calls: AtomicUsize::new(0),
    });

    let host = Host::spawn(runtime, store, model, HostConfig::new(OwnerEpoch(1)));
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd_id = CommandId::new("retry-prompt");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_id.clone(),
        root.clone(),
        "please retry",
    )))
    .await
    .expect("submit");

    let outcome = wait_for_run_settled(&mut events, &root, &cmd_id).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    let view = host.inspect_thread(root).await.expect("inspect").unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.entry_count, 2);

    host.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn host_enforces_worker_concurrency_cap_under_concurrent_threads() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-cap"));
    rt_config.max_active_main_runs = 8;
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());

    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(ConcurrencyTrackingModelProvider {
        in_flight: Arc::clone(&in_flight),
        peak: Arc::clone(&peak),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 2;
    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let mut threads = Vec::new();
    for i in 0..6 {
        let tid = ThreadId::new(format!("thread-{i}"));
        host.attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");
        threads.push(tid);
    }

    for (i, tid) in threads.iter().enumerate() {
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("cmd-{i}")),
            tid.clone(),
            "parallel work",
        )))
        .await
        .expect("submit");
    }

    // Wait for all 6 runs to settle.
    let mut settled = 0usize;
    tokio::time::timeout(Duration::from_secs(5), async {
        while settled < 6 {
            let ev = events.recv().await.expect("event");
            if matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            ) {
                settled += 1;
            }
        }
    })
    .await
    .expect("all 6 runs should settle");

    let observed_peak = peak.load(Ordering::SeqCst);
    assert!(
        observed_peak <= 2,
        "worker concurrency exceeded cap 2: observed peak {observed_peak}"
    );
    assert_eq!(
        observed_peak, 2,
        "expected concurrent workers to utilize the cap of 2"
    );

    host.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn worker_panic_converts_to_machine_readable_operation_error_without_leaking_permits() {
    let config = RuntimeConfig::new(SessionId::new("host-panic"));
    let runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let model = Arc::new(PanicOnceModelProvider {
        should_panic: AtomicBool::new(true),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 1; // Tight cap proves zero permit leak after panic.
    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    // First prompt triggers a panic inside ModelExecutor.
    let cmd1 = CommandId::new("panic-cmd");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "cause panic",
    )))
    .await
    .expect("submit 1");

    let outcome1 = wait_for_run_settled(&mut events, &root, &cmd1).await;
    match outcome1 {
        RunOutcome::Failed { error } => {
            assert_eq!(error.code, "worker_panic");
            assert_eq!(
                error.kind,
                OperationErrorKind::Model {
                    failure_kind: ModelFailureKind::WorkerPanic
                }
            );
            assert_eq!(error.side_effect_status, SideEffectStatus::None);
            assert!(error.message.contains("simulated provider panic"));
        }
        other => panic!("expected RunOutcome::Failed(worker_panic), got {other:?}"),
    }

    assert_eq!(
        host.inspect_thread(root.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Errored
    );

    // Second prompt must succeed, proving owner loop stayed alive and semaphore permit was released!
    let cmd2 = CommandId::new("recover-cmd");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd2.clone(),
        root.clone(),
        "recover after panic",
    )))
    .await
    .expect("submit 2");

    let outcome2 = wait_for_run_settled(&mut events, &root, &cmd2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));

    host.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn event_listener_panic_is_isolated_and_does_not_break_owner_loop() {
    let config = RuntimeConfig::new(SessionId::new("host-listener-panic"));
    let runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let model = Arc::new(EchoModelProvider);

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.event_listeners = vec![
        Arc::new(PanickingListener),
        Arc::new(RecordingListener {
            events: Arc::clone(&recorded),
        }),
    ];

    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    for i in 1..=2 {
        let cmd_id = CommandId::new(format!("prompt-{i}"));
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd_id.clone(),
            root.clone(),
            format!("hello {i}"),
        )))
        .await
        .expect("submit");

        let outcome = wait_for_run_settled(&mut events, &root, &cmd_id).await;
        assert!(matches!(outcome, RunOutcome::Settled { .. }));
    }

    assert!(host.listener_panic_count() > 0);
    let settled_count = recorded
        .lock()
        .expect("lock")
        .iter()
        .filter(|ev| matches!(ev.payload, RuntimeEventPayload::RunSettled { .. }))
        .count();
    assert_eq!(settled_count, 2);

    host.shutdown().await.expect("shutdown");
}
