use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CheckpointId, CommandId, ContentBlock,
    EntryId, IdCounters, IgnoredResultReason, LogicalTime, MessageRole, ModelFailureKind,
    ModelResponse, ModelRetryPolicy, OperationError, OperationId, OperationKind, PersistenceMode,
    PromptCommand, RestorePolicy, RunModelOperation, RunOutcome, Runtime, RuntimeCommand,
    RuntimeConfig, RuntimeEvent, RuntimeEventPayload, RuntimeIncarnation, RuntimeSnapshot,
    SCHEMA_VERSION, SessionId, SideEffectStatus, ThreadId, ThreadSnapshot, ThreadStatus,
    TranscriptEntryKind,
};
use agentkit_runtime_host::{
    BoxFuture, CancelAck, CrossLaneSequencer, EventListener, Host, HostConfig, HostError,
    ModelExecutionContext, ModelExecutionOutput, ModelProvider, ModelStreamDelta,
    MonotonicCrossLaneSequencer, SequencedEnvelope, SequencedItem, ShutdownMode, ShutdownOutcome,
    StreamDeltaPayload, StreamEmitter,
};
use agentkit_runtime_store::{
    CommitExtension, CommitReceipt, MemoryStore, OwnerEpoch, Store, StoreError, StoredThread,
};
use tokio::sync::{Notify, broadcast};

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

fn drain_available_deltas(rx: &mut broadcast::Receiver<ModelStreamDelta>) -> Vec<ModelStreamDelta> {
    let mut out = Vec::new();
    while let Ok(delta) = rx.try_recv() {
        out.push(delta);
    }
    out
}

struct StreamingAuthoritativeProvider {
    captured_emitter: Arc<Mutex<Option<StreamEmitter>>>,
}

impl ModelProvider for StreamingAuthoritativeProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let captured = Arc::clone(&self.captured_emitter);
        Box::pin(async move {
            assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "hel".to_string(),
            }));
            assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "lo ".to_string(),
            }));
            assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "world".to_string(),
            }));
            *captured.lock().expect("lock") = Some(ctx.stream.clone());
            ModelExecutionOutput {
                emitted_partial_output: true,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "FINAL AUTHORITATIVE ANSWER",
                ))),
            }
        })
    }
}

#[tokio::test]
async fn stream_deltas_flow_on_transient_lane_with_coordinates_and_never_enter_transcript() {
    let config = RuntimeConfig::new(SessionId::new("stream-transient"));
    let runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let captured = Arc::new(Mutex::new(None));
    let model = Arc::new(StreamingAuthoritativeProvider {
        captured_emitter: Arc::clone(&captured),
    });

    let host_config = HostConfig::new(OwnerEpoch(1));
    assert!(host_config.cross_lane_sequencer.is_none());
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        model,
        host_config,
    );
    let mut events = host.subscribe_events();
    let mut stream = host.subscribe_stream();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-stream-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "stream please",
    )))
    .await
    .expect("submit");

    let outcome = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Verify all 3 transient deltas arrived with exact (incarnation, op_id, attempt, sequence).
    let deltas = drain_available_deltas(&mut stream);
    assert_eq!(deltas.len(), 3);
    for (idx, delta) in deltas.iter().enumerate() {
        assert_eq!(delta.runtime_incarnation, RuntimeIncarnation(1));
        assert_eq!(delta.attempt, 1);
        assert_eq!(delta.sequence, (idx + 1) as u64);
        assert_eq!(delta.thread_id, root);
    }
    let op_id = deltas[0].operation_id;
    assert!(deltas.iter().all(|d| d.operation_id == op_id));
    let combined: String = deltas
        .iter()
        .map(|d| match &d.payload {
            StreamDeltaPayload::TextDelta { text } => text.as_str(),
            other => panic!("expected TextDelta, got {other:?}"),
        })
        .collect();
    assert_eq!(combined, "hello world");

    // Post-final delta pushed via captured emitter MUST be deterministically dropped by gate!
    let emitter = captured
        .lock()
        .expect("lock")
        .clone()
        .expect("captured emitter");
    let accepted_after_final = emitter.emit(StreamDeltaPayload::TextDelta {
        text: "POST FINAL GHOST".to_string(),
    });
    assert!(
        !accepted_after_final,
        "egress gate must reject post-final delta even without cross-lane sequencer"
    );
    assert!(drain_available_deltas(&mut stream).is_empty());
    assert!(host.dropped_stream_delta_count() >= 1);

    // Core transcript MUST contain ONLY the authoritative OperationResult message, never deltas.
    let view = host
        .inspect_thread(root)
        .await
        .expect("inspect")
        .expect("exists");
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.entry_count, 2);
    match &view.transcript[1].kind {
        TranscriptEntryKind::Message { message } => {
            assert_eq!(message.role, MessageRole::Assistant);
            assert_eq!(
                message.content,
                vec![ContentBlock::text("FINAL AUTHORITATIVE ANSWER")]
            );
        }
        other => panic!("expected Assistant message entry, got {other:?}"),
    }

    host.shutdown().await.expect("shutdown");
}

struct PostCancelBlockingProvider {
    started: Arc<Notify>,
    release: Arc<Notify>,
    post_cancel_accepted: Arc<Mutex<Option<bool>>>,
}

impl ModelProvider for PostCancelBlockingProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let started = Arc::clone(&self.started);
        let release = Arc::clone(&self.release);
        let post_cancel_accepted = Arc::clone(&self.post_cancel_accepted);
        Box::pin(async move {
            assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "before-cancel".to_string(),
            }));
            started.notify_one();
            // Deliberately ignore ctx.cancel and wait until test explicitly releases us after Abort!
            release.notified().await;
            let accepted = ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "after-cancel-ghost".to_string(),
            });
            *post_cancel_accepted.lock().expect("lock") = Some(accepted);
            ModelExecutionOutput {
                emitted_partial_output: true,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "stale late answer",
                ))),
            }
        })
    }
}

struct RetryOldAttemptProvider {
    calls: AtomicUsize,
    attempt1_emitter: Arc<Mutex<Option<StreamEmitter>>>,
    old_emitter_accepted_on_attempt2: Arc<Mutex<Option<bool>>>,
    forged_attempt_accepted_on_attempt2: Arc<Mutex<Option<bool>>>,
}

impl ModelProvider for RetryOldAttemptProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let attempt1_emitter = Arc::clone(&self.attempt1_emitter);
        let old_accepted = Arc::clone(&self.old_emitter_accepted_on_attempt2);
        let forged_accepted = Arc::clone(&self.forged_attempt_accepted_on_attempt2);
        Box::pin(async move {
            if call == 1 {
                assert_eq!(op.attempt, 1);
                *attempt1_emitter.lock().expect("lock") = Some(ctx.stream.clone());
                // Fail before emitting any delta so Runtime retries with attempt 2.
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Err(OperationError::model(
                        ModelFailureKind::Transient,
                        "503 retryable",
                    )),
                }
            } else {
                assert_eq!(op.attempt, 2);
                // 1) Old attempt 1 emitter tries to emit while attempt 2 is active -> MUST DROP!
                let old_em = attempt1_emitter
                    .lock()
                    .expect("lock")
                    .clone()
                    .expect("attempt 1 emitter");
                let a1 = old_em.emit(StreamDeltaPayload::TextDelta {
                    text: "stale attempt 1".to_string(),
                });
                *old_accepted.lock().expect("lock") = Some(a1);

                // 2) Current emitter tries to forge old attempt=1 tag on active op_id -> MUST DROP!
                let forged = ctx.stream.emit_with_attempt(
                    1,
                    StreamDeltaPayload::TextDelta {
                        text: "forged attempt 1".to_string(),
                    },
                );
                *forged_accepted.lock().expect("lock") = Some(forged);

                // 3) Valid current attempt=2 delta -> MUST PASS!
                assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                    text: "valid attempt 2".to_string(),
                }));

                ModelExecutionOutput {
                    emitted_partial_output: true,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "attempt 2 final",
                    ))),
                }
            }
        })
    }
}

#[tokio::test]
async fn egress_gate_drops_post_cancel_and_old_attempt_deltas_without_sequencer() {
    // Part A: Post-cancel drop without cross-lane sequencer.
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("gate-post-cancel")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let post_cancel_accepted = Arc::new(Mutex::new(None));
    let provider = Arc::new(PostCancelBlockingProvider {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        post_cancel_accepted: Arc::clone(&post_cancel_accepted),
    });

    let host = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();
    let mut stream = host.subscribe_stream();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd1 = CommandId::new("p-cancel-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "generate then abort",
    )))
    .await
    .expect("submit");

    started.notified().await;
    // Receive the pre-cancel delta.
    let first = tokio::time::timeout(Duration::from_secs(2), stream.recv())
        .await
        .expect("timeout")
        .expect("delta");
    assert_eq!(
        first.payload,
        StreamDeltaPayload::TextDelta {
            text: "before-cancel".to_string()
        }
    );

    // Abort! Runtime immediately emits Operation::Cancel + RunSettled(Aborted, None).
    host.submit_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-1"),
        thread_id: root.clone(),
        reason: Some("stop now".to_string()),
    }))
    .await
    .expect("abort");

    let outcome = wait_for_run_settled(&mut events, &root, &cmd1).await;
    assert!(matches!(
        outcome,
        RunOutcome::Aborted {
            side_effect_status: SideEffectStatus::None,
            ..
        }
    ));

    // Release blocked worker so it attempts post-cancel stream emission.
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if post_cancel_accepted.lock().expect("lock").is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("worker finished");

    assert_eq!(*post_cancel_accepted.lock().expect("lock"), Some(false));
    assert!(drain_available_deltas(&mut stream).is_empty());
    assert!(host.dropped_stream_delta_count() >= 1);
    host.shutdown().await.expect("shutdown");

    // Part B: Old-attempt drop across retry (without cross-lane sequencer).
    let mut retry_cfg = RuntimeConfig::new(SessionId::new("gate-old-attempt"));
    retry_cfg.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(10)
        .with_max_backoff_ms(100)
        .with_backoff_multiplier(2);
    let rt2 = Runtime::new(retry_cfg, LogicalTime::from_millis(0)).expect("rt2");
    let old_accepted = Arc::new(Mutex::new(None));
    let forged_accepted = Arc::new(Mutex::new(None));
    let retry_provider = Arc::new(RetryOldAttemptProvider {
        calls: AtomicUsize::new(0),
        attempt1_emitter: Arc::new(Mutex::new(None)),
        old_emitter_accepted_on_attempt2: Arc::clone(&old_accepted),
        forged_attempt_accepted_on_attempt2: Arc::clone(&forged_accepted),
    });

    let host2 = Host::spawn(
        rt2,
        Arc::new(MemoryStore::new()),
        retry_provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events2 = host2.subscribe_events();
    let mut stream2 = host2.subscribe_stream();
    host2
        .attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");
    let cmd2 = CommandId::new("p-retry-gate");
    host2
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd2.clone(),
            root.clone(),
            "retry gate test",
        )))
        .await
        .expect("submit");

    let outcome2 = wait_for_run_settled(&mut events2, &root, &cmd2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));
    assert_eq!(*old_accepted.lock().expect("lock"), Some(false));
    assert_eq!(*forged_accepted.lock().expect("lock"), Some(false));

    let deltas2 = drain_available_deltas(&mut stream2);
    assert_eq!(deltas2.len(), 1);
    assert_eq!(deltas2[0].attempt, 2);
    assert_eq!(deltas2[0].sequence, 1);
    assert_eq!(
        deltas2[0].payload,
        StreamDeltaPayload::TextDelta {
            text: "valid attempt 2".to_string()
        }
    );
    assert!(host2.dropped_stream_delta_count() >= 2);
    host2.shutdown().await.expect("shutdown");
}

struct PartialEmitThenErrorForgetfulProvider {
    calls: Arc<AtomicUsize>,
}

impl ModelProvider for PartialEmitThenErrorForgetfulProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            assert!(ctx.stream.emit(StreamDeltaPayload::TextDelta {
                text: "partial chunk".to_string(),
            }));
            // Buggy adapter forgets to set emitted_partial_output = true!
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Err(OperationError::model(
                    ModelFailureKind::Transient,
                    "mid-stream network drop",
                )),
            }
        })
    }
}

#[tokio::test]
async fn emitting_stream_delta_forbids_auto_retry_even_if_provider_returns_false() {
    let mut cfg = RuntimeConfig::new(SessionId::new("partial-guard"));
    cfg.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(3)
        .with_initial_backoff_ms(10)
        .with_max_backoff_ms(100)
        .with_backoff_multiplier(2);
    let runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).expect("runtime");
    let calls = Arc::new(AtomicUsize::new(0));
    let provider = Arc::new(PartialEmitThenErrorForgetfulProvider {
        calls: Arc::clone(&calls),
    });

    let host = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-partial-no-retry");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "stream and fail",
    )))
    .await
    .expect("submit");

    let outcome = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Failed { .. }));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "must not retry after partial stream delta was delivered downstream"
    );

    host.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn optional_cross_lane_sequencer_merges_events_and_deltas_with_strictly_monotonic_sequence() {
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("cross-lane-seq")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");

    let sequencer = Arc::new(MonotonicCrossLaneSequencer::new(128));
    let mut seq_rx = sequencer.subscribe();

    let captured = Arc::new(Mutex::new(None));
    let provider = Arc::new(StreamingAuthoritativeProvider {
        captured_emitter: Arc::clone(&captured),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.cross_lane_sequencer = Some(Arc::clone(&sequencer) as Arc<dyn CrossLaneSequencer>);
    let host = Host::spawn(runtime, Arc::new(MemoryStore::new()), provider, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("seq-prompt-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "sequence me",
    )))
    .await
    .expect("submit");

    let outcome = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Attempt a post-final delta through captured emitter: must NOT enter sequencer either!
    let emitter = captured.lock().expect("lock").clone().expect("emitter");
    assert!(!emitter.emit(StreamDeltaPayload::TextDelta {
        text: "illegal post-final".to_string(),
    }));

    host.shutdown().await.expect("shutdown");

    // Drain every SequencedEnvelope until Closed (also proves shutdown unblocks sequencer subscribers!).
    let mut envelopes: Vec<SequencedEnvelope> = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match seq_rx.recv().await {
                Ok(env) => envelopes.push(env),
                Err(broadcast::error::RecvError::Closed) => break,
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    panic!("unexpected lag of {n} items")
                }
            }
        }
    })
    .await
    .expect("sequencer stream must close after shutdown");

    assert!(
        envelopes.len() >= 7,
        "expected RunStarted + StepStarted + 3 deltas + MessageAppended + RunSettled, got {}",
        envelopes.len()
    );

    // Strictly monotonic 1, 2, 3, ..., N across both RuntimeEvent and StreamDelta lanes!
    for (idx, env) in envelopes.iter().enumerate() {
        assert_eq!(env.sequence, (idx + 1) as u64);
    }

    let step_started_pos = envelopes
        .iter()
        .position(|e| {
            matches!(
                e.item,
                SequencedItem::RuntimeEvent(RuntimeEvent {
                    payload: RuntimeEventPayload::StepStarted,
                    ..
                })
            )
        })
        .expect("StepStarted in sequenced stream");

    let delta_positions: Vec<usize> = envelopes
        .iter()
        .enumerate()
        .filter_map(|(i, e)| matches!(e.item, SequencedItem::StreamDelta(_)).then_some(i))
        .collect();
    assert_eq!(delta_positions.len(), 3);

    let settled_pos = envelopes
        .iter()
        .position(|e| {
            matches!(
                e.item,
                SequencedItem::RuntimeEvent(RuntimeEvent {
                    payload: RuntimeEventPayload::RunSettled { .. },
                    ..
                })
            )
        })
        .expect("RunSettled in sequenced stream");

    assert!(
        step_started_pos < delta_positions[0],
        "StepStarted must precede first stream delta"
    );
    assert!(
        *delta_positions.last().unwrap() < settled_pos,
        "all stream deltas must precede RunSettled"
    );
}

struct HungFirstThenFastProvider {
    calls: AtomicUsize,
    first_started: Arc<Notify>,
    release_first: Arc<Notify>,
    supports_cancel_flag: bool,
}

impl ModelProvider for HungFirstThenFastProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let first_started = Arc::clone(&self.first_started);
        let release_first = Arc::clone(&self.release_first);
        Box::pin(async move {
            if call == 1 {
                first_started.notify_one();
                // Ignore ctx.cancel completely to simulate a hung worker.
                release_first.notified().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "late hung reply",
                    ))),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "fast second reply",
                    ))),
                }
            }
        })
    }

    fn supports_cancel(&self) -> bool {
        self.supports_cancel_flag
    }
}

#[tokio::test]
async fn abort_immediately_unbinds_hung_worker_tracks_in_doubt_until_physical_exit_and_runs_next_prompt()
 {
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("abort-hung-worker")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");

    let first_started = Arc::new(Notify::new());
    let release_first = Arc::new(Notify::new());
    let provider = Arc::new(HungFirstThenFastProvider {
        calls: AtomicUsize::new(0),
        first_started: Arc::clone(&first_started),
        release_first: Arc::clone(&release_first),
        supports_cancel_flag: true,
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 2;
    let host = Host::spawn(runtime, Arc::new(MemoryStore::new()), provider, host_config);
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let p1 = CommandId::new("p1-hung");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "hang forever",
    )))
    .await
    .expect("submit p1");
    first_started.notified().await;

    // Abort MUST immediately settle Run 1 as Aborted(SideEffectStatus::None) while worker 1 is hung!
    host.submit_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-hung"),
        thread_id: root.clone(),
        reason: Some("user aborted hung model".to_string()),
    }))
    .await
    .expect("abort");

    let outcome1 = wait_for_run_settled(&mut events, &root, &p1).await;
    assert!(matches!(
        outcome1,
        RunOutcome::Aborted {
            side_effect_status: SideEffectStatus::None,
            ..
        }
    ));

    // Host tracks the still-running hung worker as in-doubt AND recorded CancelAck::Requested.
    let in_doubt = host.in_doubt_workers().await.expect("in_doubt");
    assert_eq!(in_doubt.len(), 1);
    assert_eq!(in_doubt[0].operation_id, OperationId(1));
    assert_eq!(in_doubt[0].operation_kind, OperationKind::RunModel);
    assert_eq!(in_doubt[0].cancel_ack, Some(CancelAck::Requested));
    assert_eq!(in_doubt[0].side_effect_status, SideEffectStatus::None);

    let acks = host.cancel_acks().await.expect("cancel_acks");
    assert_eq!(acks.len(), 1);
    assert_eq!(acks[0].ack, CancelAck::Requested);
    assert_eq!(acks[0].target_operation_id, OperationId(1));

    // Immediately run a second Prompt on the same thread while worker 1 is STILL hung!
    let p2 = CommandId::new("p2-fast");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p2.clone(),
        root.clone(),
        "second prompt",
    )))
    .await
    .expect("submit p2 while worker 1 hung");
    let outcome2 = wait_for_run_settled(&mut events, &root, &p2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));

    // Worker 1 is still in-doubt until physically released.
    assert_eq!(host.in_doubt_workers().await.expect("in_doubt").len(), 1);

    // Release hung worker 1 -> physically exits -> leaves in_doubt_workers and late result is ignored!
    release_first.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events.recv().await.expect("event");
            if matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    operation_id: OperationId(1),
                    reason: IgnoredResultReason::Late,
                    ..
                }
            ) {
                break;
            }
        }
    })
    .await
    .expect("expected late result diagnostic event after hung worker exited");

    assert!(host.in_doubt_workers().await.expect("in_doubt").is_empty());

    // Transcript contains prompt 1, prompt 2, and ONLY fast second reply (zero late ghost reply!).
    let view = host
        .inspect_thread(root)
        .await
        .expect("inspect")
        .expect("exists");
    assert_eq!(view.entry_count, 3);
    match &view.transcript[2].kind {
        TranscriptEntryKind::Message { message } => {
            assert_eq!(
                message.content,
                vec![ContentBlock::text("fast second reply")]
            );
        }
        other => panic!("expected message, got {other:?}"),
    }

    host.shutdown().await.expect("shutdown");
}

struct PauseOnThreadRunStartedListener {
    target_thread: ThreadId,
    paused_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    resume_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl EventListener for PauseOnThreadRunStartedListener {
    fn on_event(&self, event: &RuntimeEvent) {
        if event.thread_id == self.target_thread
            && matches!(event.payload, RuntimeEventPayload::RunStarted { .. })
        {
            if let Some(tx) = self.paused_tx.lock().expect("lock").take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.resume_rx.lock().expect("lock").take() {
                let _ = rx.recv();
            }
        }
    }
}

struct ControlledThreadAProvider {
    thread_a: ThreadId,
    op_a_started: Arc<Notify>,
    allow_op_a_finish: Arc<Notify>,
}

impl ModelProvider for ControlledThreadAProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let is_a = op.thread_id == self.thread_a;
        let started = Arc::clone(&self.op_a_started);
        let allow_finish = Arc::clone(&self.allow_op_a_finish);
        Box::pin(async move {
            if is_a {
                started.notify_one();
                allow_finish.notified().await;
            }
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "done",
                ))),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_records_unsupported_not_found_and_already_finished_cancel_acks_outside_core() {
    let root = ThreadId::new("root");

    // 1. CancelAck::Unsupported when provider declares supports_cancel() == false.
    {
        let runtime = Runtime::new(
            RuntimeConfig::new(SessionId::new("ack-unsupported")),
            LogicalTime::from_millis(0),
        )
        .expect("runtime");
        let first_started = Arc::new(Notify::new());
        let release_first = Arc::new(Notify::new());
        let provider = Arc::new(HungFirstThenFastProvider {
            calls: AtomicUsize::new(0),
            first_started: Arc::clone(&first_started),
            release_first: Arc::clone(&release_first),
            supports_cancel_flag: false,
        });
        let host = Host::spawn(
            runtime,
            Arc::new(MemoryStore::new()),
            provider,
            HostConfig::new(OwnerEpoch(1)),
        );
        let mut events = host.subscribe_events();
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

        let p1 = CommandId::new("p-unsup");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            p1.clone(),
            root.clone(),
            "uncancellable",
        )))
        .await
        .expect("submit");
        first_started.notified().await;

        host.submit_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-unsup"),
            thread_id: root.clone(),
            reason: Some("abort uncancellable".to_string()),
        }))
        .await
        .expect("abort");
        let _ = wait_for_run_settled(&mut events, &root, &p1).await;

        let acks = host.cancel_acks().await.expect("acks");
        assert_eq!(acks.len(), 1);
        assert_eq!(acks[0].ack, CancelAck::Unsupported);
        let in_doubt = host.in_doubt_workers().await.expect("in_doubt");
        assert_eq!(in_doubt.len(), 1);
        assert_eq!(in_doubt[0].cancel_ack, Some(CancelAck::Unsupported));

        release_first.notify_one();
        host.shutdown().await.expect("shutdown");
    }

    // 2. CancelAck::NotFound when Runtime cancels an op never dispatched by this Host.
    {
        let mut runtime = Runtime::new(
            RuntimeConfig::new(SessionId::new("ack-not-found")),
            LogicalTime::from_millis(0),
        )
        .expect("runtime");
        runtime
            .attach_thread(AttachThreadSpec::new(
                root.clone(),
                PersistenceMode::Ephemeral,
            ))
            .expect("attach");
        let p1 = CommandId::new("pre-host-prompt");
        runtime
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                p1.clone(),
                root.clone(),
                "dispatched before host spawned",
            )))
            .expect("ingest");
        let pre_step = runtime.step(LogicalTime::from_millis(10)).expect("step");
        assert_eq!(pre_step.operations.len(), 1);
        let pre_op_id = pre_step.operations[0].operation_id();

        let provider = Arc::new(StreamingAuthoritativeProvider {
            captured_emitter: Arc::new(Mutex::new(None)),
        });
        let host = Host::spawn(
            runtime,
            Arc::new(MemoryStore::new()),
            provider,
            HostConfig::new(OwnerEpoch(1)),
        );
        let mut events = host.subscribe_events();

        host.submit_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-missing-op"),
            thread_id: root.clone(),
            reason: Some("cancel unknown host op".to_string()),
        }))
        .await
        .expect("abort");
        let outcome = wait_for_run_settled(&mut events, &root, &p1).await;
        assert!(matches!(outcome, RunOutcome::Aborted { .. }));

        let acks = host.cancel_acks().await.expect("acks");
        assert_eq!(acks.len(), 1);
        assert_eq!(acks[0].target_operation_id, pre_op_id);
        assert_eq!(acks[0].ack, CancelAck::NotFound);
        assert!(host.in_doubt_workers().await.expect("in_doubt").is_empty());

        host.shutdown().await.expect("shutdown");
    }

    // 3. CancelAck::AlreadyFinished when worker finishes physically before same-tick Abort cancels it.
    {
        let runtime = Runtime::new(
            RuntimeConfig::new(SessionId::new("ack-already-finished")),
            LogicalTime::from_millis(0),
        )
        .expect("runtime");
        let thread_a = ThreadId::new("thread-a");
        let thread_b = ThreadId::new("thread-b");
        let op_a_started = Arc::new(Notify::new());
        let allow_op_a_finish = Arc::new(Notify::new());

        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let listener = Arc::new(PauseOnThreadRunStartedListener {
            target_thread: thread_b.clone(),
            paused_tx: Mutex::new(Some(paused_tx)),
            resume_rx: Mutex::new(Some(resume_rx)),
        });

        let provider = Arc::new(ControlledThreadAProvider {
            thread_a: thread_a.clone(),
            op_a_started: Arc::clone(&op_a_started),
            allow_op_a_finish: Arc::clone(&allow_op_a_finish),
        });
        let mut host_config = HostConfig::new(OwnerEpoch(1));
        host_config.event_listeners = vec![listener];
        let host = Host::spawn(runtime, Arc::new(MemoryStore::new()), provider, host_config);
        let mut events = host.subscribe_events();

        host.attach_thread(AttachThreadSpec::new(
            thread_a.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach a");
        host.attach_thread(AttachThreadSpec::new(
            thread_b.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach b");

        let p_a = CommandId::new("prompt-a");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            p_a.clone(),
            thread_a.clone(),
            "run a",
        )))
        .await
        .expect("submit a");
        op_a_started.notified().await;

        // Pause OwnerLoop cleanly during thread_b's RunStarted event listener.
        let host_for_b = host.clone();
        let tb = thread_b.clone();
        let b_task = tokio::spawn(async move {
            host_for_b
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("prompt-b"),
                    tb,
                    "pause owner loop",
                )))
                .await
        });
        tokio::task::spawn_blocking(move || paused_rx.recv())
            .await
            .expect("join")
            .expect("owner loop paused");

        // While OwnerLoop is paused, let thread_a's worker physically finish AND enqueue Abort(thread_a).
        allow_op_a_finish.notify_one();
        tokio::time::sleep(Duration::from_millis(30)).await;

        let host_for_abort = host.clone();
        let ta = thread_a.clone();
        let abort_task = tokio::spawn(async move {
            host_for_abort
                .submit_command(RuntimeCommand::Abort(AbortCommand {
                    command_id: CommandId::new("abort-a-after-finish"),
                    thread_id: ta,
                    reason: Some("too late".to_string()),
                }))
                .await
        });
        // Give abort_task a moment to enqueue into client_tx before resuming OwnerLoop.
        tokio::time::sleep(Duration::from_millis(15)).await;
        resume_tx.send(()).expect("resume owner loop");

        b_task.await.expect("b join").expect("b ack");
        abort_task.await.expect("abort join").expect("abort ack");

        let outcome_a = wait_for_run_settled(&mut events, &thread_a, &p_a).await;
        assert!(matches!(outcome_a, RunOutcome::Aborted { .. }));

        let acks = host.cancel_acks().await.expect("acks");
        assert!(
            acks.iter().any(|a| a.ack == CancelAck::AlreadyFinished),
            "expected CancelAck::AlreadyFinished, got {acks:?}"
        );
        assert!(host.in_doubt_workers().await.expect("in_doubt").is_empty());

        host.shutdown().await.expect("shutdown");
    }
}

#[tokio::test]
async fn hung_model_worker_filling_worker_cap_does_not_starve_durable_persist_commit_batch() {
    // Cross-seam stacking test: max_concurrent_workers == 1 + hung RunModel holding the sole permit
    // MUST NOT starve PersistCommitBatch on a Durable thread!
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("no-persist-starvation")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let first_started = Arc::new(Notify::new());
    let release_first = Arc::new(Notify::new());
    let provider = Arc::new(HungFirstThenFastProvider {
        calls: AtomicUsize::new(0),
        first_started: Arc::clone(&first_started),
        release_first: Arc::clone(&release_first),
        supports_cancel_flag: true,
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 1;
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        host_config,
    );
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");

    let p1 = CommandId::new("p1-durable-hung");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "persist despite hung worker",
    )))
    .await
    .expect("submit");
    first_started.notified().await;

    // Durable EntryId(1) MUST still commit to MemoryStore even while the sole worker permit is held!
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(stored) = store.load_thread(&root).expect("load")
                && stored.persisted_watermark == Some(EntryId(1))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("PersistCommitBatch must not be starved by hung RunModel worker");

    host.submit_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-durable"),
        thread_id: root.clone(),
        reason: Some("abort".to_string()),
    }))
    .await
    .expect("abort");
    let _ = wait_for_run_settled(&mut events, &root, &p1).await;

    release_first.notify_one();
    host.shutdown().await.expect("shutdown");
}

struct CooperativeGracefulProvider {
    durable_thread: ThreadId,
    retry_thread: ThreadId,
    durable_started: Arc<Notify>,
    cancel_seen: Arc<Notify>,
    allow_finish: Arc<Notify>,
    retry_calls: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
}

impl ModelProvider for CooperativeGracefulProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let is_durable = op.thread_id == self.durable_thread;
        let is_retry = op.thread_id == self.retry_thread;
        let durable_started = Arc::clone(&self.durable_started);
        let cancel_seen = Arc::clone(&self.cancel_seen);
        let allow_finish = Arc::clone(&self.allow_finish);
        let retry_calls = Arc::clone(&self.retry_calls);
        Box::pin(async move {
            if is_retry {
                retry_calls.fetch_add(1, Ordering::SeqCst);
                return ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Err(OperationError::model(
                        ModelFailureKind::Transient,
                        "temporary failure before shutdown",
                    )),
                };
            }
            if is_durable {
                durable_started.notify_one();
                ctx.cancel.cancelled().await;
                cancel_seen.notify_one();
                allow_finish.notified().await;
                return ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "final drained answer",
                    ))),
                };
            }
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "ok",
                ))),
            }
        })
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn graceful_shutdown_quiesces_in_order_commits_final_batch_unblocks_waiters_and_releases_resources()
 {
    let mut cfg = RuntimeConfig::new(SessionId::new("graceful-quiescence"));
    cfg.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(3)
        .with_initial_backoff_ms(40)
        .with_max_backoff_ms(400)
        .with_backoff_multiplier(2);
    let runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());

    let durable_tid = ThreadId::new("durable-root");
    let retry_tid = ThreadId::new("retry-thread");
    let durable_started = Arc::new(Notify::new());
    let cancel_seen = Arc::new(Notify::new());
    let allow_finish = Arc::new(Notify::new());
    let retry_calls = Arc::new(AtomicUsize::new(0));
    let closed = Arc::new(AtomicBool::new(false));

    let provider = Arc::new(CooperativeGracefulProvider {
        durable_thread: durable_tid.clone(),
        retry_thread: retry_tid.clone(),
        durable_started: Arc::clone(&durable_started),
        cancel_seen: Arc::clone(&cancel_seen),
        allow_finish: Arc::clone(&allow_finish),
        retry_calls: Arc::clone(&retry_calls),
        closed: Arc::clone(&closed),
    });

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events_watch = host.subscribe_events();
    let mut events_waiter = host.subscribe_events();
    let mut stream_waiter = host.subscribe_stream();

    host.attach_thread(AttachThreadSpec::new(
        durable_tid.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach durable");
    host.attach_thread(AttachThreadSpec::new(
        retry_tid.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach retry");

    // Put retry_tid into RunPhase::RetryWait (scheduled 40ms later) so we prove graceful shutdown
    // stops new dispatch and never fires attempt 2!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("retry-prompt"),
        retry_tid.clone(),
        "will fail transiently",
    )))
    .await
    .expect("submit retry");
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events_watch.recv().await.expect("event");
            if ev.thread_id == retry_tid
                && matches!(ev.payload, RuntimeEventPayload::ModelRetryScheduled { .. })
            {
                break;
            }
        }
    })
    .await
    .expect("expected ModelRetryScheduled");

    // Start durable_tid run; wait until provider is executing.
    let durable_cmd = CommandId::new("durable-prompt");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        durable_cmd.clone(),
        durable_tid.clone(),
        "persist on graceful shutdown",
    )))
    .await
    .expect("submit durable");
    durable_started.notified().await;

    // Spawn external waiting subscribers that MUST unblock with RecvError::Closed after shutdown!
    let event_drain_task = tokio::spawn(async move {
        let mut received = Vec::new();
        loop {
            match events_waiter.recv().await {
                Ok(ev) => received.push(ev),
                Err(broadcast::error::RecvError::Closed) => break,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
            }
        }
        received
    });
    let stream_drain_task = tokio::spawn(async move {
        loop {
            match stream_waiter.recv().await {
                Ok(_) => {}
                Err(broadcast::error::RecvError::Closed) => break,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
            }
        }
    });

    // Initiate graceful shutdown in background so we can verify admission rejection during quiescence.
    let host_shutdown_1 = host.clone();
    let shutdown_task_1 = tokio::spawn(async move {
        host_shutdown_1
            .shutdown_graceful(Duration::from_secs(3))
            .await
    });

    // Wait until cooperative worker actually observed CancelSignal from Stage 3.
    cancel_seen.notified().await;

    // Stage 1 verification: New commands & attaches during quiescence MUST fail with ShuttingDown!
    let rejected_cmd = host
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("late-cmd"),
            durable_tid.clone(),
            "rejected during shutdown",
        )))
        .await;
    assert!(matches!(rejected_cmd, Err(HostError::ShuttingDown)));

    let rejected_attach = host
        .attach_thread(AttachThreadSpec::new(
            ThreadId::new("late-thread"),
            PersistenceMode::Ephemeral,
        ))
        .await;
    assert!(matches!(rejected_attach, Err(HostError::ShuttingDown)));

    // Concurrent second graceful shutdown caller MUST also unblock with the same report.
    let host_shutdown_2 = host.clone();
    let shutdown_task_2 = tokio::spawn(async move {
        host_shutdown_2
            .shutdown_graceful(Duration::from_secs(3))
            .await
    });

    // Sleep past retry_tid's 40ms backoff window before releasing durable worker to prove
    // Stage 2 stopped new dispatch (retry attempt 2 MUST NOT fire!).
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(
        retry_calls.load(Ordering::SeqCst),
        1,
        "graceful shutdown must stop new dispatch and never launch retry attempt 2"
    );

    // Release cooperative worker -> returns known receipt -> final CommitBatch commits -> shutdown completes!
    allow_finish.notify_one();

    let report1 = shutdown_task_1
        .await
        .expect("join 1")
        .expect("shutdown 1 ok");
    let report2 = shutdown_task_2
        .await
        .expect("join 2")
        .expect("shutdown 2 ok");
    assert_eq!(report1, report2);

    assert_eq!(report1.mode, ShutdownMode::Graceful);
    assert_eq!(report1.outcome, ShutdownOutcome::Clean);
    assert!(report1.all_durable_committed);
    assert!(report1.last_committed_checkpoint_id.is_some());
    assert!(report1.uncommitted_dirty_cuts.is_empty());
    assert!(report1.in_doubt_workers.is_empty());
    assert!(!report1.owner_fenced);
    assert!(
        report1
            .cancel_acks
            .iter()
            .any(|a| a.ack == CancelAck::Requested)
    );

    // Final CommitBatch persisted BOTH user prompt and drained assistant response!
    let stored = store
        .load_thread(&durable_tid)
        .expect("load")
        .expect("stored durable thread");
    assert_eq!(stored.entries.len(), 2);
    assert_eq!(stored.persisted_watermark, stored.leaf_id);

    // Both external waiting subscribers unblocked cleanly after receiving final events!
    let drained_events = tokio::time::timeout(Duration::from_secs(2), event_drain_task)
        .await
        .expect("event waiter must unblock on shutdown")
        .expect("join");
    assert!(drained_events.iter().any(|ev| {
        ev.thread_id == durable_tid
            && ev.command_id.as_ref() == Some(&durable_cmd)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    tokio::time::timeout(Duration::from_secs(2), stream_drain_task)
        .await
        .expect("stream waiter must unblock on shutdown")
        .expect("join");

    // Provider resources were closed and post-shutdown commands fail with HostStopped.
    assert!(closed.load(Ordering::SeqCst));
    let after_stop = host
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("post-stop"),
            durable_tid,
            "too late",
        )))
        .await;
    assert!(matches!(after_stop, Err(HostError::HostStopped)));
}

/// Blocking wrapper around `MemoryStore` to inject hung/uncommitted `PersistCommitBatch`
/// operations at the external Store seam.
struct BlockingStore {
    inner: MemoryStore,
    block_commits: AtomicBool,
    commit_blocked_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    release_commits: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl BlockingStore {
    fn new() -> (
        Arc<Self>,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (blocked_tx, blocked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let store = Arc::new(Self {
            inner: MemoryStore::new(),
            block_commits: AtomicBool::new(false),
            commit_blocked_tx: Mutex::new(Some(blocked_tx)),
            release_commits: Mutex::new(Some(release_rx)),
        });
        (store, blocked_rx, release_tx)
    }

    fn enable_blocking(&self) {
        self.block_commits.store(true, Ordering::SeqCst);
    }
}

impl Store for BlockingStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &agentkit_runtime_core::CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        if self.block_commits.load(Ordering::SeqCst) {
            if let Some(tx) = self.commit_blocked_tx.lock().expect("lock").take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release_commits.lock().expect("lock").take() {
                let _ = rx.recv();
            }
        }
        self.inner.commit_batch(owner_epoch, batch, extension)
    }

    fn load_checkpoint(&self) -> Result<Option<RuntimeSnapshot>, StoreError> {
        self.inner.load_checkpoint()
    }

    fn load_thread(&self, thread_id: &ThreadId) -> Result<Option<StoredThread>, StoreError> {
        self.inner.load_thread(thread_id)
    }

    fn create_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread: &StoredThread,
    ) -> Result<(), StoreError> {
        self.inner.create_thread(owner_epoch, thread)
    }

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError> {
        self.inner
            .fork_thread(owner_epoch, source_thread_id, target)
    }

    fn delete_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread_id: &ThreadId,
    ) -> Result<(), StoreError> {
        self.inner.delete_thread(owner_epoch, thread_id)
    }

    fn scan_orphan_threads(&self) -> Result<Vec<ThreadId>, StoreError> {
        self.inner.scan_orphan_threads()
    }
}

struct FastFirstHungSecondProvider {
    calls: AtomicUsize,
    second_started: Arc<Notify>,
    release_second: Arc<Notify>,
}

impl ModelProvider for FastFirstHungSecondProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let second_started = Arc::clone(&self.second_started);
        let release_second = Arc::clone(&self.release_second);
        Box::pin(async move {
            if call == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "first committed reply",
                    ))),
                }
            } else {
                second_started.notify_one();
                // Ignore ctx.cancel to simulate a hung worker.
                release_second.notified().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "too late",
                    ))),
                }
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_timeout_with_hung_worker_and_uncommitted_cut_produces_honest_report() {
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("timeout-honest-report")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");
    let (store, commit_blocked_rx, release_commits_tx) = BlockingStore::new();
    let second_started = Arc::new(Notify::new());
    let release_second = Arc::new(Notify::new());
    let provider = Arc::new(FastFirstHungSecondProvider {
        calls: AtomicUsize::new(0),
        second_started: Arc::clone(&second_started),
        release_second: Arc::clone(&release_second),
    });

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");

    // Run 1 completes and commits EntryId(1) & EntryId(2) cleanly.
    let p1 = CommandId::new("p1-committed");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "commit me first",
    )))
    .await
    .expect("submit p1");
    let outcome1 = wait_for_run_settled(&mut events, &root, &p1).await;
    assert!(matches!(outcome1, RunOutcome::Settled { .. }));

    // Wait until Host has observed CommitPersisted covering EntryId(2).
    let committed_cp_id = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events.recv().await.expect("event");
            if let RuntimeEventPayload::CommitPersisted {
                checkpoint_id,
                persisted_watermark: Some(EntryId(2)),
            } = ev.payload
            {
                return checkpoint_id;
            }
        }
    })
    .await
    .expect("expected CommitPersisted covering EntryId(2)");

    // Block subsequent commits, then start Run 2 which hangs in RunModel AND blocks in PersistCommitBatch!
    store.enable_blocking();
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2-uncommitted-hung"),
        root.clone(),
        "uncommitted prompt with hung worker",
    )))
    .await
    .expect("submit p2");

    second_started.notified().await;
    tokio::task::spawn_blocking(move || commit_blocked_rx.recv())
        .await
        .expect("join")
        .expect("store commit blocked");

    // Graceful shutdown with short deadline MUST time out honestly without claiming uncommitted data persisted!
    let report = tokio::time::timeout(
        Duration::from_secs(2),
        host.shutdown_graceful(Duration::from_millis(60)),
    )
    .await
    .expect("shutdown_graceful must respect deadline")
    .expect("report");

    assert_eq!(report.mode, ShutdownMode::Graceful);
    assert_eq!(report.outcome, ShutdownOutcome::TimedOut);
    assert!(
        !report.all_durable_committed,
        "must NEVER claim uncommitted data was persisted"
    );
    assert_eq!(report.last_committed_checkpoint_id, Some(committed_cp_id));
    assert!(!report.owner_fenced);

    // Per-thread watermarks show leaf_id = EntryId(3) vs persisted_watermark = EntryId(2).
    assert_eq!(report.thread_watermarks.len(), 1);
    assert_eq!(report.thread_watermarks[0].thread_id, root);
    assert_eq!(report.thread_watermarks[0].leaf_id, Some(EntryId(3)));
    assert_eq!(
        report.thread_watermarks[0].persisted_watermark,
        Some(EntryId(2))
    );

    // Uncommitted DirtyCut accurately lists EntryId(3) with previous_watermark = EntryId(2).
    assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
    assert_eq!(report.uncommitted_dirty_cuts[0].thread_id, root);
    assert_eq!(
        report.uncommitted_dirty_cuts[0].previous_watermark,
        Some(EntryId(2))
    );
    assert_eq!(
        report.uncommitted_dirty_cuts[0].new_watermark,
        Some(EntryId(3))
    );
    assert_eq!(report.uncommitted_dirty_cuts[0].entries.len(), 1);
    assert_eq!(
        report.uncommitted_dirty_cuts[0].entries[0].entry_id,
        EntryId(3)
    );

    // In-doubt workers include BOTH the hung RunModel worker AND the blocked PersistCommitBatch worker!
    assert!(
        report.in_doubt_workers.iter().any(|w| {
            w.operation_kind == OperationKind::RunModel
                && w.cancel_ack == Some(CancelAck::Requested)
                && w.side_effect_status == SideEffectStatus::None
        }),
        "expected hung RunModel in in_doubt_workers: {:?}",
        report.in_doubt_workers
    );
    assert!(
        report.in_doubt_workers.iter().any(|w| {
            w.operation_kind == OperationKind::PersistCommitBatch
                && w.side_effect_status == SideEffectStatus::Unknown
        }),
        "expected blocked PersistCommitBatch in in_doubt_workers: {:?}",
        report.in_doubt_workers
    );

    // Cleanup background blocked tasks cleanly.
    release_second.notify_one();
    let _ = release_commits_tx.send(());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forced_shutdown_reports_uncommitted_cuts_in_doubt_workers_and_pending_approvals_immediately()
 {
    // Build a restored Runtime containing a Durable root thread AND a quiescent WaitingApproval thread.
    let root = ThreadId::new("root");
    let approval_tid = ThreadId::new("approval-thread");
    let mut known_thread_ids = BTreeSet::new();
    known_thread_ids.insert(root.clone());
    known_thread_ids.insert(approval_tid.clone());

    let snapshot = RuntimeSnapshot {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new("forced-shutdown-report"),
        runtime_incarnation: RuntimeIncarnation(1),
        last_logical_time: LogicalTime::from_millis(10),
        counters: IdCounters::default(),
        known_thread_ids,
        threads: vec![
            ThreadSnapshot::new(root.clone(), PersistenceMode::Durable, ThreadStatus::Idle),
            ThreadSnapshot {
                parent_thread_id: Some(root.clone()),
                ..ThreadSnapshot::new(
                    approval_tid.clone(),
                    PersistenceMode::Durable,
                    ThreadStatus::WaitingApproval,
                )
            },
        ],
        owner_fenced: false,
        pending_orphan_deletions: Vec::new(),
    };

    let (runtime, restore_out) = Runtime::restore(
        RuntimeConfig::new(SessionId::new("forced-shutdown-report")),
        snapshot,
        BTreeMap::new(),
        LogicalTime::from_millis(10),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore runtime");

    let (store, commit_blocked_rx, release_commits_tx) = BlockingStore::new();
    store.enable_blocking();
    let first_started = Arc::new(Notify::new());
    let release_first = Arc::new(Notify::new());
    let provider = Arc::new(HungFirstThenFastProvider {
        calls: AtomicUsize::new(0),
        first_started: Arc::clone(&first_started),
        release_first: Arc::clone(&release_first),
        supports_cancel_flag: true,
    });

    let host = Host::spawn_restored(
        runtime,
        restore_out,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );

    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("forced-prompt"),
        root.clone(),
        "never commits before forced shutdown",
    )))
    .await
    .expect("submit");
    first_started.notified().await;
    tokio::task::spawn_blocking(move || commit_blocked_rx.recv())
        .await
        .expect("join")
        .expect("commit blocked");

    // Also test forced shutdown escalating an in-progress long graceful shutdown!
    let host_graceful = host.clone();
    let graceful_task = tokio::spawn(async move {
        host_graceful
            .shutdown_graceful(Duration::from_secs(30))
            .await
    });
    tokio::time::sleep(Duration::from_millis(15)).await;

    let forced_report = tokio::time::timeout(Duration::from_secs(2), host.shutdown_forced())
        .await
        .expect("forced shutdown must return immediately")
        .expect("forced report");
    let escalated_report = tokio::time::timeout(Duration::from_secs(2), graceful_task)
        .await
        .expect("graceful waiter must unblock immediately on forced escalation")
        .expect("join")
        .expect("report");
    assert_eq!(forced_report, escalated_report);

    assert_eq!(forced_report.mode, ShutdownMode::Forced);
    assert_eq!(forced_report.outcome, ShutdownOutcome::Forced);
    assert!(!forced_report.all_durable_committed);
    assert_eq!(forced_report.last_committed_checkpoint_id, None);
    assert!(!forced_report.owner_fenced);
    assert_eq!(forced_report.uncommitted_dirty_cuts.len(), 1);
    assert_eq!(forced_report.uncommitted_dirty_cuts[0].thread_id, root);
    assert!(
        forced_report
            .in_doubt_workers
            .iter()
            .any(|w| w.operation_kind == OperationKind::RunModel)
    );
    assert_eq!(forced_report.pending_approvals.len(), 1);
    assert_eq!(forced_report.pending_approvals[0].thread_id, approval_tid);

    release_first.notify_one();
    let _ = release_commits_tx.send(());
}

#[tokio::test]
async fn shutdown_report_exposes_owner_fenced_and_uncommitted_dirty_cuts() {
    let store = Arc::new(MemoryStore::new());
    let root = ThreadId::new("root");

    // Simulate another daemon instance taking over the Session with OwnerEpoch(5).
    let takeover_rt = Runtime::new(
        RuntimeConfig::new(SessionId::new("owner-fenced-session")),
        LogicalTime::from_millis(0),
    )
    .expect("rt");
    let takeover_batch = agentkit_runtime_core::CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: Vec::new(),
        snapshot: takeover_rt.snapshot(),
    };
    store
        .commit_batch(OwnerEpoch(5), &takeover_batch, None)
        .expect("epoch 5 commit");

    // Spawn stale-epoch Host with OwnerEpoch(1).
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("owner-fenced-session")),
        LogicalTime::from_millis(0),
    )
    .expect("runtime");
    let provider = Arc::new(StreamingAuthoritativeProvider {
        captured_emitter: Arc::new(Mutex::new(None)),
    });
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();

    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("fenced-prompt"),
        root.clone(),
        "trigger stale owner epoch",
    )))
    .await
    .expect("submit");

    // Wait for OwnerFenced event from Runtime.
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events.recv().await.expect("event");
            if matches!(ev.payload, RuntimeEventPayload::OwnerFenced { .. }) {
                break;
            }
        }
    })
    .await
    .expect("expected OwnerFenced event");

    let report = host
        .shutdown_graceful(Duration::from_secs(2))
        .await
        .expect("shutdown report");
    assert_eq!(report.mode, ShutdownMode::Graceful);
    assert_eq!(report.outcome, ShutdownOutcome::OwnerFenced);
    assert!(report.owner_fenced);
    assert!(!report.all_durable_committed);
    assert_eq!(report.last_committed_checkpoint_id, None);
    assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
    assert_eq!(report.uncommitted_dirty_cuts[0].thread_id, root);
    assert!(report.in_doubt_workers.is_empty());
}

#[tokio::test]
async fn model_timeout_cancel_closes_egress_gate_tracks_in_doubt_worker_and_report_serializes_snake_case()
 {
    let mut cfg = RuntimeConfig::new(SessionId::new("timeout-egress-gate"));
    cfg.model_timeout_ms = Some(40);
    let runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).expect("runtime");

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let post_timeout_accepted = Arc::new(Mutex::new(None));
    let provider = Arc::new(PostCancelBlockingProvider {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
        post_cancel_accepted: Arc::clone(&post_timeout_accepted),
    });

    let host = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();
    let mut stream = host.subscribe_stream();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-model-timeout");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "hang past model timeout",
    )))
    .await
    .expect("submit");
    started.notified().await;

    // Pre-timeout delta passes through egress gate.
    let pre = tokio::time::timeout(Duration::from_secs(2), stream.recv())
        .await
        .expect("timeout")
        .expect("delta");
    assert_eq!(
        pre.payload,
        StreamDeltaPayload::TextDelta {
            text: "before-cancel".to_string()
        }
    );

    // Wait for Runtime's model_timeout_ms (40ms) to fire Operation::Cancel + RunSettled(Failed(Timeout)).
    let outcome = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Failed { .. }));

    // Hung timed-out worker is tracked in Host's in_doubt_workers with CancelAck::Requested.
    let in_doubt = host.in_doubt_workers().await.expect("in_doubt");
    assert_eq!(in_doubt.len(), 1);
    assert_eq!(in_doubt[0].cancel_ack, Some(CancelAck::Requested));

    // Release hung worker: post-timeout delta MUST be dropped by egress gate!
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if post_timeout_accepted.lock().expect("lock").is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("worker finished");
    assert_eq!(*post_timeout_accepted.lock().expect("lock"), Some(false));
    assert!(drain_available_deltas(&mut stream).is_empty());

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    let encoded = serde_json::to_string(&report).expect("serialize ShutdownReport");
    assert!(encoded.contains("\"all_durable_committed\""));
    assert!(encoded.contains("\"in_doubt_workers\""));
    assert!(encoded.contains("\"uncommitted_dirty_cuts\""));
    assert!(encoded.contains("\"owner_fenced\""));
    let decoded: agentkit_runtime_host::ShutdownReport =
        serde_json::from_str(&encoded).expect("deserialize ShutdownReport");
    assert_eq!(decoded, report);
}

struct SingleToolCallModelProvider {
    calls: Arc<AtomicUsize>,
    call_id: String,
    tool_name: String,
}

impl ModelProvider for SingleToolCallModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let call_id = self.call_id.clone();
        let tool_name = self.tool_name.clone();
        Box::pin(async move {
            if call == 1 {
                let args = serde_json::json!({"cmd": "deploy --prod"});
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage {
                            role: MessageRole::Assistant,
                            content: vec![ContentBlock::ToolUse {
                                call_id: agentkit_runtime_core::ToolCallId::new(&call_id),
                                name: tool_name.clone(),
                                arguments: args.clone(),
                                extra: BTreeMap::new(),
                            }],
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        },
                        tool_calls: vec![agentkit_runtime_core::ToolCall {
                            call_id: agentkit_runtime_core::ToolCallId::new(&call_id),
                            name: tool_name,
                            arguments: args,
                            extra: BTreeMap::new(),
                        }],
                        stop_reason: Some("tool_use".to_string()),
                        usage: None,
                        provider_metadata: BTreeMap::new(),
                        extra: BTreeMap::new(),
                    }),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "unexpected second model call during shutdown",
                    ))),
                }
            }
        })
    }
}

struct HungRunToolRunner {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

impl agentkit_runtime_host::ToolRunner for HungRunToolRunner {
    fn run_tool(
        &self,
        _op: agentkit_runtime_core::RunToolOperation,
        _ctx: agentkit_runtime_host::ToolExecutionContext,
    ) -> BoxFuture<'_, Result<serde_json::Value, OperationError>> {
        let started = Arc::clone(&self.started);
        let release = Arc::clone(&self.release);
        Box::pin(async move {
            started.notify_one();
            // Deliberately ignore ctx.cancel to simulate a hung external side-effecting tool.
            release.notified().await;
            Ok(serde_json::json!({"late": true}))
        })
    }
}

struct CooperativeCancelToolRunner {
    started: Arc<Notify>,
}

impl agentkit_runtime_host::ToolRunner for CooperativeCancelToolRunner {
    fn run_tool(
        &self,
        _op: agentkit_runtime_core::RunToolOperation,
        ctx: agentkit_runtime_host::ToolExecutionContext,
    ) -> BoxFuture<'_, Result<serde_json::Value, OperationError>> {
        let started = Arc::clone(&self.started);
        Box::pin(async move {
            started.notify_one();
            ctx.cancel.cancelled().await;
            Err(OperationError::cancelled(
                "tool cancelled cooperatively during shutdown",
                SideEffectStatus::Unknown,
            ))
        })
    }
}

fn shutdown_temp_sqlite_path(label: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "agentkit-host-shutdown-{}-{seq}-{label}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let db_path = dir.join("session.sqlite");
    (dir, db_path)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_hung_run_tool_timeout_marks_unknown_commits_final_batch_and_never_leaves_in_flight_model()
 {
    let (dir, db_path) = shutdown_temp_sqlite_path("hung-run-tool");
    let mut cfg = RuntimeConfig::new(SessionId::new("shutdown-hung-tool"));
    cfg.tool_authorization_mode = agentkit_runtime_core::ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![agentkit_runtime_core::ToolSpec {
        name: "shell_exec".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];

    let root = ThreadId::new("root");
    let model_calls = Arc::new(AtomicUsize::new(0));
    let tool_started = Arc::new(Notify::new());
    let tool_release = Arc::new(Notify::new());

    {
        let store =
            Arc::new(agentkit_runtime_store::SqliteStore::open(&db_path).expect("open sqlite"));
        let runtime = Runtime::new(cfg.clone(), LogicalTime::from_millis(0)).expect("runtime");
        let provider = Arc::new(SingleToolCallModelProvider {
            calls: Arc::clone(&model_calls),
            call_id: "call_hung_tool".to_string(),
            tool_name: "shell_exec".to_string(),
        });
        let runner = Arc::new(HungRunToolRunner {
            started: Arc::clone(&tool_started),
            release: Arc::clone(&tool_release),
        });
        let mut host_cfg = HostConfig::new(OwnerEpoch(1));
        host_cfg.tool_runner = Some(runner);

        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            provider,
            host_cfg,
        );
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .expect("attach");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-hung-tool"),
            root.clone(),
            "run hung side-effecting tool",
        )))
        .await
        .expect("submit");

        // Wait until the non-read_only tool actually started (WAL barrier already committed!).
        tool_started.notified().await;

        // Graceful shutdown times out waiting for hung tool, aborts active run inside Runtime
        // marking the unreturned tool SideEffectStatus::Unknown, and STILL commits final CommitBatch!
        let report = tokio::time::timeout(
            Duration::from_secs(3),
            host.shutdown_graceful(Duration::from_millis(120)),
        )
        .await
        .expect("shutdown_graceful must finish within bound")
        .expect("shutdown report");

        assert_eq!(report.mode, ShutdownMode::Graceful);
        assert_eq!(report.outcome, ShutdownOutcome::TimedOut);
        assert!(
            report.all_durable_committed,
            "Stage 5 MUST still commit final CommitBatch after hung RunTool drain timeout; report={report:?}"
        );
        assert!(report.uncommitted_dirty_cuts.is_empty());
        assert!(
            report.in_doubt_workers.iter().any(|w| {
                w.operation_kind == OperationKind::RunTool
                    && w.side_effect_status == SideEffectStatus::Unknown
                    && w.cancel_ack == Some(CancelAck::Requested)
            }),
            "hung RunTool must be reported in in_doubt_workers: {:?}",
            report.in_doubt_workers
        );
        assert_eq!(model_calls.load(Ordering::SeqCst), 1);

        // Verify persisted SQLite checkpoint & transcript directly:
        // - status == Idle, active_run == None (NEVER bogus has_in_flight_model = true!)
        // - last_run_outcome == Aborted(SideEffectStatus::Unknown)
        // - transcript contains paired ToolResult with side_effect_status == "unknown"!
        let cp = store
            .load_checkpoint()
            .expect("load cp")
            .expect("checkpoint persisted");
        let root_snap = cp
            .threads
            .iter()
            .find(|t| t.thread_id == root)
            .expect("root snap");
        assert_eq!(root_snap.status, ThreadStatus::Idle);
        assert!(
            root_snap.active_run.is_none(),
            "persisted snapshot must NOT retain active_run / bogus has_in_flight_model after shutdown abort"
        );
        assert!(matches!(
            root_snap.last_run_outcome,
            Some(RunOutcome::Aborted {
                side_effect_status: SideEffectStatus::Unknown,
                ..
            })
        ));

        let stored = store
            .load_thread(&root)
            .expect("load thread")
            .expect("thread stored");
        let has_unknown_tool_result = stored.entries.iter().any(|e| {
            matches!(
                &e.kind,
                TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
                        && message.content.iter().any(|b| matches!(
                            b,
                            ContentBlock::ToolResult { call_id, is_error: true, extra, .. }
                                if call_id.as_str() == "call_hung_tool"
                                    && extra.get("side_effect_status").and_then(|v| v.as_str()) == Some("unknown")
                        ))
            )
        });
        assert!(
            has_unknown_tool_result,
            "persisted transcript MUST record paired ToolResult with side_effect_status=unknown; entries={:?}",
            stored.entries
        );
        drop(store);
    }

    // Reopen SQLite via Host::restore -> restores cleanly as Idle (NOT Interrupted)!
    let store2 =
        Arc::new(agentkit_runtime_store::SqliteStore::open(&db_path).expect("reopen sqlite"));
    let (host2, _out2) = Host::restore(
        cfg,
        Arc::clone(&store2) as Arc<dyn Store>,
        Arc::new(SingleToolCallModelProvider {
            calls: Arc::new(AtomicUsize::new(0)),
            call_id: "unused".to_string(),
            tool_name: "shell_exec".to_string(),
        }),
        HostConfig::new(OwnerEpoch(2)),
        RestorePolicy::PreserveValidApprovals,
    )
    .await
    .expect("restore");
    let view2 = host2
        .inspect_thread(root)
        .await
        .expect("inspect")
        .expect("root");
    assert_eq!(view2.status, ThreadStatus::Idle);
    assert!(matches!(
        view2.last_run_outcome,
        Some(RunOutcome::Aborted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        })
    ));
    host2.shutdown().await.expect("shutdown 2");

    tool_release.notify_one();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graceful_shutdown_cooperative_cancelled_run_tool_never_triggers_dropped_run_model_or_corrupted_snapshot()
 {
    let (dir, db_path) = shutdown_temp_sqlite_path("coop-cancel-tool");
    let mut cfg = RuntimeConfig::new(SessionId::new("shutdown-coop-tool"));
    cfg.tool_authorization_mode = agentkit_runtime_core::ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![agentkit_runtime_core::ToolSpec {
        name: "shell_exec".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];

    let root = ThreadId::new("root");
    let model_calls = Arc::new(AtomicUsize::new(0));
    let tool_started = Arc::new(Notify::new());

    {
        let store =
            Arc::new(agentkit_runtime_store::SqliteStore::open(&db_path).expect("open sqlite"));
        let runtime = Runtime::new(cfg.clone(), LogicalTime::from_millis(0)).expect("runtime");
        let provider = Arc::new(SingleToolCallModelProvider {
            calls: Arc::clone(&model_calls),
            call_id: "call_coop_tool".to_string(),
            tool_name: "shell_exec".to_string(),
        });
        let runner = Arc::new(CooperativeCancelToolRunner {
            started: Arc::clone(&tool_started),
        });
        let mut host_cfg = HostConfig::new(OwnerEpoch(1));
        host_cfg.tool_runner = Some(runner);

        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            provider,
            host_cfg,
        );
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .expect("attach");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-coop-tool"),
            root.clone(),
            "run cooperative tool",
        )))
        .await
        .expect("submit");

        tool_started.notified().await;

        let report = tokio::time::timeout(
            Duration::from_secs(3),
            host.shutdown_graceful(Duration::from_secs(2)),
        )
        .await
        .expect("shutdown_graceful must finish cleanly")
        .expect("shutdown report");

        assert_eq!(report.mode, ShutdownMode::Graceful);
        assert_eq!(report.outcome, ShutdownOutcome::Clean);
        assert!(report.all_durable_committed);
        assert!(report.uncommitted_dirty_cuts.is_empty());
        assert!(report.in_doubt_workers.is_empty());
        assert_eq!(
            model_calls.load(Ordering::SeqCst),
            1,
            "cooperative Cancelled RunTool during shutdown MUST NOT trigger a second RunModel"
        );

        let cp = store
            .load_checkpoint()
            .expect("load cp")
            .expect("checkpoint committed");
        let root_snap = cp
            .threads
            .iter()
            .find(|t| t.thread_id == root)
            .expect("root snap");
        assert_eq!(
            root_snap.status,
            ThreadStatus::Idle,
            "committed snapshot must be clean Idle, never Running with dropped RunModel; snap={root_snap:?}"
        );
        assert!(
            root_snap.active_run.is_none(),
            "committed snapshot MUST NOT have active_run / has_in_flight_model=true; snap={root_snap:?}"
        );
        assert!(matches!(
            root_snap.last_run_outcome,
            Some(RunOutcome::Aborted {
                side_effect_status: SideEffectStatus::Unknown,
                ..
            })
        ));

        let stored = store
            .load_thread(&root)
            .expect("load thread")
            .expect("thread stored");
        let has_unknown_tool_result = stored.entries.iter().any(|e| {
            matches!(
                &e.kind,
                TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
                        && message.content.iter().any(|b| matches!(
                            b,
                            ContentBlock::ToolResult { call_id, is_error: true, extra, .. }
                                if call_id.as_str() == "call_coop_tool"
                                    && extra.get("side_effect_status").and_then(|v| v.as_str()) == Some("unknown")
                        ))
            )
        });
        assert!(has_unknown_tool_result);
        drop(store);
    }

    // Reopen SQLite via Host::restore -> restores cleanly as Idle (NOT Interrupted/Errored)!
    let store2 =
        Arc::new(agentkit_runtime_store::SqliteStore::open(&db_path).expect("reopen sqlite"));
    let (host2, _out2) = Host::restore(
        cfg,
        Arc::clone(&store2) as Arc<dyn Store>,
        Arc::new(SingleToolCallModelProvider {
            calls: Arc::new(AtomicUsize::new(0)),
            call_id: "unused".to_string(),
            tool_name: "shell_exec".to_string(),
        }),
        HostConfig::new(OwnerEpoch(2)),
        RestorePolicy::PreserveValidApprovals,
    )
    .await
    .expect("restore");
    let view2 = host2
        .inspect_thread(root)
        .await
        .expect("inspect")
        .expect("root");
    assert_eq!(view2.status, ThreadStatus::Idle);
    assert!(matches!(
        view2.last_run_outcome,
        Some(RunOutcome::Aborted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        })
    ));
    host2.shutdown().await.expect("shutdown 2");

    let _ = std::fs::remove_dir_all(&dir);
}
