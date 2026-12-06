use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CommandId, CompactCommand,
    CompactContextOperation, CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock,
    LogicalTime, MessageRole, ModelFailureKind, ModelResponse, OperationError, OperationErrorKind,
    PersistenceMode, PromptCommand, RunModelOperation, RunOutcome, RunToolOperation, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload, SessionId,
    SetSystemPromptCommand, SideEffectStatus, ThreadId, ThreadStatus, ToolAuthorizationMode,
    ToolCall, ToolCallId, ToolSpec, TranscriptEntryKind, compute_compaction_context_hash,
};
use agentkit_runtime_host::{
    BoxFuture, CancelAck, CompactionExecutionContext, Compactor, Host, HostConfig,
    ModelExecutionContext, ModelExecutionOutput, ModelProvider, ShutdownOutcome,
    ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{OwnerEpoch, SqliteStore, Store};
use serde_json::{Value, json};
use tokio::sync::{Notify, broadcast};

struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir =
            std::env::temp_dir().join(format!("agentkit-host-compaction-{pid}-{seq}-{label}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        let db_path = dir.join("session.sqlite");
        Self { dir, db_path }
    }

    fn path(&self) -> &Path {
        &self.db_path
    }
}

impl Drop for TempSqliteDb {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

async fn recv_event_matching<F>(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    mut predicate: F,
) -> RuntimeEvent
where
    F: FnMut(&RuntimeEvent) -> bool,
{
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match rx.recv().await {
                Ok(ev) if predicate(&ev) => return ev,
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => {
                    panic!("event channel closed before matching event arrived")
                }
            }
        }
    })
    .await
    .expect("timed out waiting for matching RuntimeEvent")
}

struct ScriptedModel {
    handler: Arc<dyn Fn(RunModelOperation) -> ModelExecutionOutput + Send + Sync>,
    seen_ops: Mutex<Vec<RunModelOperation>>,
}

impl ScriptedModel {
    fn new<F>(f: F) -> Arc<Self>
    where
        F: Fn(RunModelOperation) -> ModelExecutionOutput + Send + Sync + 'static,
    {
        Arc::new(Self {
            handler: Arc::new(f),
            seen_ops: Mutex::new(Vec::new()),
        })
    }

    fn seen_ops(&self) -> Vec<RunModelOperation> {
        self.seen_ops.lock().expect("lock").clone()
    }
}

impl ModelProvider for ScriptedModel {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        self.seen_ops.lock().expect("lock").push(op.clone());
        let out = (self.handler)(op);
        Box::pin(async move { out })
    }
}

struct SimpleToolRunner;

impl ToolRunner for SimpleToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            Ok(json!({
                "tool": op.tool_name,
                "args": op.canonical_arguments,
                "ok": true
            }))
        })
    }
}

/// Fake model-backed summarizer implementing `Compactor` via the single `CompactContext` path.
struct FakeModelSummarizerCompactor {
    seen_ops: Mutex<Vec<CompactContextOperation>>,
    closed: AtomicBool,
}

impl FakeModelSummarizerCompactor {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            seen_ops: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
        })
    }

    fn seen_ops(&self) -> Vec<CompactContextOperation> {
        self.seen_ops.lock().expect("lock").clone()
    }

    fn was_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

impl Compactor for FakeModelSummarizerCompactor {
    fn compact_context(
        &self,
        op: CompactContextOperation,
        _ctx: CompactionExecutionContext,
    ) -> BoxFuture<'_, Result<CompactionSummary, OperationError>> {
        self.seen_ops.lock().expect("lock").push(op.clone());
        Box::pin(async move {
            let expected_hash = compute_compaction_context_hash(
                op.source_leaf_id,
                op.first_kept_entry_id,
                op.system_prompt.as_ref(),
                &op.messages,
            )
            .expect("jcs context_hash");
            assert_eq!(op.context_hash, expected_hash);
            Ok(CompactionSummary::from_text(format!(
                "[model_summary] summarized {} messages (reason={:?})",
                op.messages.len(),
                op.reason
            )))
        })
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

/// Fake dedicated remote `/responses/compact` endpoint returning an opaque provider compaction block.
struct FakeRemoteCompactEndpoint {
    seen_ops: Mutex<Vec<CompactContextOperation>>,
}

impl FakeRemoteCompactEndpoint {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            seen_ops: Mutex::new(Vec::new()),
        })
    }

    fn seen_ops(&self) -> Vec<CompactContextOperation> {
        self.seen_ops.lock().expect("lock").clone()
    }
}

impl Compactor for FakeRemoteCompactEndpoint {
    fn compact_context(
        &self,
        op: CompactContextOperation,
        _ctx: CompactionExecutionContext,
    ) -> BoxFuture<'_, Result<CompactionSummary, OperationError>> {
        self.seen_ops.lock().expect("lock").push(op.clone());
        Box::pin(async move {
            let opaque_msg = CanonicalMessage {
                role: MessageRole::Assistant,
                content: vec![ContentBlock::Unknown {
                    raw: json!({
                        "type": "compaction",
                        "encrypted_content": format!("enc_leaf_{}", op.source_leaf_id.0),
                        "compacted_count": op.messages.len(),
                    }),
                }],
                provider_metadata: BTreeMap::from([(
                    "endpoint".to_string(),
                    json!("/responses/compact"),
                )]),
                extra: BTreeMap::new(),
            };
            let mut summary = CompactionSummary::from_messages(vec![opaque_msg]);
            summary
                .provider_metadata
                .insert("endpoint".to_string(), json!("/responses/compact"));
            Ok(summary)
        })
    }
}

#[tokio::test]
async fn host_sqlite_e2e_model_backed_compactor_persists_barrier_and_continues_conversation() {
    let db = TempSqliteDb::new("model-summarizer");
    let store = Arc::new(SqliteStore::open(db.path()).expect("open sqlite"));
    let compactor = FakeModelSummarizerCompactor::new();
    let call_count = Arc::new(AtomicUsize::new(0));
    let model_calls = Arc::clone(&call_count);

    let model = ScriptedModel::new(move |_op| {
        let n = model_calls.fetch_add(1, Ordering::SeqCst);
        let resp = match n {
            0 => ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "turn 1 reply",
            )),
            1 => {
                // Turn 2 step 1: invoke a read_file tool so transcript has an atomic assistant-tool group.
                let call = ToolCall {
                    call_id: ToolCallId::new("call_read_1"),
                    name: "read_file".to_string(),
                    arguments: json!({"path": "README.md"}),
                    extra: BTreeMap::new(),
                };
                ModelResponse {
                    message: CanonicalMessage {
                        role: MessageRole::Assistant,
                        content: vec![ContentBlock::ToolUse {
                            call_id: call.call_id.clone(),
                            name: call.name.clone(),
                            arguments: call.arguments.clone(),
                            extra: BTreeMap::new(),
                        }],
                        provider_metadata: BTreeMap::new(),
                        extra: BTreeMap::new(),
                    },
                    tool_calls: vec![call],
                    stop_reason: Some("tool_use".to_string()),
                    usage: None,
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                }
            }
            2 => ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "turn 2 final after read",
            )),
            _ => ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "seamless reply after compaction",
            )),
        };
        ModelExecutionOutput {
            emitted_partial_output: false,
            outcome: Ok(resp),
        }
    });

    let mut rt_config = RuntimeConfig::new(SessionId::new("sess-host-compact-1"));
    rt_config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    rt_config.tools = vec![ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    // keep_recent_messages = 2 -> trailing messages are [Assistant(ToolUse), Tool(ToolResult), Assistant("turn 2 final")]
    // Keeping >= 2 messages MUST include the whole [Assistant(ToolUse), Tool(ToolResult)] atomic group!
    rt_config.compaction_policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(false)
        .with_keep_recent_messages(2);

    let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let mut host_cfg = HostConfig::new(OwnerEpoch::INITIAL);
    host_cfg.tool_runner = Some(Arc::new(SimpleToolRunner));
    host_cfg.compactor = Some(Arc::clone(&compactor) as Arc<dyn Compactor>);

    let host = Host::spawn(
        rt,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::clone(&model) as Arc<dyn ModelProvider>,
        host_cfg,
    );
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");

    // Pin versioned SystemPrompt.
    host.submit_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-1"), root.clone(), "Pinned host system"),
    ))
    .await
    .expect("sp1");

    // Turn 1.
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "turn 1 user",
    )))
    .await
    .expect("p1");
    recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        ) && e.command_id.as_ref() == Some(&CommandId::new("p1"))
    })
    .await;

    // Turn 2 (tool call + final reply).
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2"),
        root.clone(),
        "turn 2 user",
    )))
    .await
    .expect("p2");
    recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        ) && e.command_id.as_ref() == Some(&CommandId::new("p2"))
    })
    .await;

    // Manual Compaction.
    host.submit_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("cmd-compact"),
        thread_id: root.clone(),
    }))
    .await
    .expect("compact");
    let completed_ev = recv_event_matching(&mut events, |e| {
        matches!(e.payload, RuntimeEventPayload::CompactionCompleted { .. })
    })
    .await;
    let barrier_entry_id = match completed_ev.payload {
        RuntimeEventPayload::CompactionCompleted {
            barrier_entry_id, ..
        } => barrier_entry_id,
        other => panic!("unexpected {other:?}"),
    };

    // Wait for CommitPersisted covering the compaction barrier entry!
    recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::CommitPersisted {
                persisted_watermark: Some(wm),
                ..
            } if wm >= barrier_entry_id
        )
    })
    .await;

    // Verify compaction barrier is durably persisted on disk in SqliteStore!
    let reopened = SqliteStore::open(db.path()).expect("reopen sqlite");
    let stored_root = reopened
        .load_thread(&root)
        .expect("load_thread")
        .expect("root thread in sqlite");
    assert!(stored_root.entries.iter().any(|e| {
        e.entry_id == barrier_entry_id
            && matches!(
                &e.kind,
                TranscriptEntryKind::Compaction {
                    reason: CompactionReason::Manual,
                    pinned_system_prompt: Some(sp),
                    first_kept_entry_id: Some(_),
                    ..
                } if sp.content == "Pinned host system" && sp.version == 1
            )
    }));
    assert_eq!(compactor.seen_ops().len(), 1);

    // Continue seamlessly with Turn 3 after compaction!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p3"),
        root.clone(),
        "continue after sqlite compaction",
    )))
    .await
    .expect("p3");
    recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        ) && e.command_id.as_ref() == Some(&CommandId::new("p3"))
    })
    .await;

    let last_model_op = model.seen_ops().pop().expect("turn 3 RunModel");
    // Expected: [System("Pinned host system"), Summary, Assistant(ToolUse), Tool(ToolResult), Assistant("turn 2 final"), User("continue...")]
    assert_eq!(
        last_model_op.messages.len(),
        6,
        "got: {:?}",
        last_model_op.messages
    );
    assert_eq!(
        last_model_op.messages[0].content[0],
        ContentBlock::text("Pinned host system")
    );
    assert!(matches!(
        &last_model_op.messages[1].content[0],
        ContentBlock::Text { text, .. } if text.starts_with("[model_summary]")
    ));
    assert_eq!(last_model_op.messages[2].role, MessageRole::Assistant);
    assert!(matches!(
        &last_model_op.messages[2].content[0],
        ContentBlock::ToolUse { call_id, .. } if call_id == &ToolCallId::new("call_read_1")
    ));
    assert_eq!(last_model_op.messages[3].role, MessageRole::Tool);
    assert_eq!(
        last_model_op.messages[4].content[0],
        ContentBlock::text("turn 2 final after read")
    );
    assert_eq!(
        last_model_op.messages[5].content[0],
        ContentBlock::text("continue after sqlite compaction")
    );

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert!(compactor.was_closed(), "Host shutdown must close Compactor");
}

#[tokio::test]
async fn host_sqlite_e2e_remote_compact_endpoint_on_context_overflow_persists_opaque_item_and_resumes()
 {
    let db = TempSqliteDb::new("remote-endpoint-overflow");
    let store = Arc::new(SqliteStore::open(db.path()).expect("open sqlite"));
    let remote_compactor = FakeRemoteCompactEndpoint::new();

    let call_count = Arc::new(AtomicUsize::new(0));
    let model_calls = Arc::clone(&call_count);
    let model = ScriptedModel::new(move |_op| {
        let n = model_calls.fetch_add(1, Ordering::SeqCst);
        match n {
            0 => ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "reply 1",
                ))),
            },
            1 => ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Err(OperationError::model(
                    ModelFailureKind::ContextOverflow,
                    "context window exceeded on turn 2",
                )),
            },
            2 => ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "recovered via /responses/compact",
                ))),
            },
            _ => ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "turn 3 seamless",
                ))),
            },
        }
    });

    let mut rt_config = RuntimeConfig::new(SessionId::new("sess-remote-compact"));
    rt_config.compaction_policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(true)
        .with_keep_recent_messages(1);
    let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let mut host_cfg = HostConfig::new(OwnerEpoch::INITIAL);
    host_cfg.compactor = Some(Arc::clone(&remote_compactor) as Arc<dyn Compactor>);

    let host = Host::spawn(
        rt,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::clone(&model) as Arc<dyn ModelProvider>,
        host_cfg,
    );
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");

    // Turn 1 settles cleanly.
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "initial long context",
    )))
    .await
    .expect("p1");
    recv_event_matching(&mut events, |e| {
        matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
            && e.command_id.as_ref() == Some(&CommandId::new("p1"))
    })
    .await;

    // Turn 2 hits ContextOverflow -> auto-compacts via FakeRemoteCompactEndpoint -> auto-resumes -> settles!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2"),
        root.clone(),
        "turn 2 triggers overflow",
    )))
    .await
    .expect("p2");
    let ev_settled = recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        ) && e.command_id.as_ref() == Some(&CommandId::new("p2"))
    })
    .await;
    assert_eq!(ev_settled.thread_id, root);

    // Verify remote endpoint ran once with reason == Overflow and resumed model saw the opaque Unknown block!
    assert_eq!(remote_compactor.seen_ops().len(), 1);
    assert_eq!(
        remote_compactor.seen_ops()[0].reason,
        CompactionReason::Overflow
    );
    let ops = model.seen_ops();
    assert_eq!(ops.len(), 3);
    assert!(matches!(
        &ops[2].messages[0].content[0],
        ContentBlock::Unknown { raw } if raw["type"] == "compaction" && raw["encrypted_content"].is_string()
    ));
    assert_eq!(
        ops[2].messages[1].content[0],
        ContentBlock::text("turn 2 triggers overflow")
    );

    // Turn 3 continues seamlessly using the persisted opaque compaction barrier.
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p3"),
        root.clone(),
        "turn 3 after remote compact",
    )))
    .await
    .expect("p3");
    recv_event_matching(&mut events, |e| {
        matches!(
            e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        ) && e.command_id.as_ref() == Some(&CommandId::new("p3"))
    })
    .await;

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    // Verify opaque compaction barrier persisted intact in SqliteStore!
    let reopened = SqliteStore::open(db.path()).expect("reopen");
    let stored = reopened.load_thread(&root).unwrap().unwrap();
    assert!(stored.entries.iter().any(|e| matches!(
        &e.kind,
        TranscriptEntryKind::Compaction {
            reason: CompactionReason::Overflow,
            summary_messages,
            ..
        } if matches!(
            summary_messages.first().and_then(|m| m.content.first()),
            Some(ContentBlock::Unknown { raw }) if raw["type"] == "compaction"
        )
    )));
}

struct GatedCompactor {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    fail_with: Mutex<Option<OperationError>>,
    wait_for_cancel: bool,
}

impl Compactor for GatedCompactor {
    fn compact_context(
        &self,
        _op: CompactContextOperation,
        ctx: CompactionExecutionContext,
    ) -> BoxFuture<'_, Result<CompactionSummary, OperationError>> {
        let entered = Arc::clone(&self.entered);
        let release = Arc::clone(&self.release);
        let fail_with = self.fail_with.lock().expect("lock").clone();
        let wait_for_cancel = self.wait_for_cancel;
        Box::pin(async move {
            entered.notify_one();
            if wait_for_cancel {
                ctx.cancel.cancelled().await;
                return Err(OperationError::cancelled(
                    "cancelled",
                    SideEffectStatus::None,
                ));
            }
            release.notified().await;
            match fail_with {
                Some(err) => Err(err),
                None => Ok(CompactionSummary::from_text("ok")),
            }
        })
    }
}

#[tokio::test]
async fn host_sqlite_e2e_compaction_failure_and_abort_retains_child_notice_and_settles_queued_prompt()
 {
    for do_abort in [false, true] {
        let db = TempSqliteDb::new(if do_abort {
            "abort-closure"
        } else {
            "fail-closure"
        });
        let store = Arc::new(SqliteStore::open(db.path()).expect("open sqlite"));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let compactor = Arc::new(GatedCompactor {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            fail_with: Mutex::new(Some(OperationError::model(
                ModelFailureKind::Fatal,
                "remote compact 503",
            ))),
            wait_for_cancel: do_abort,
        });

        let root_id = ThreadId::new("root");
        let child_id = ThreadId::new("root/child-1");
        let child_gate = Arc::new(Notify::new());
        let child_gate_clone = Arc::clone(&child_gate);
        let root_calls = Arc::new(AtomicUsize::new(0));
        let root_calls_clone = Arc::clone(&root_calls);
        let root_id_clone = root_id.clone();

        struct MultiThreadModel {
            root_id: ThreadId,
            child_gate: Arc<Notify>,
            root_calls: Arc<AtomicUsize>,
            seen_root_ops: Mutex<Vec<RunModelOperation>>,
        }
        impl ModelProvider for MultiThreadModel {
            fn run_model(
                &self,
                op: RunModelOperation,
                _ctx: ModelExecutionContext,
            ) -> BoxFuture<'_, ModelExecutionOutput> {
                if op.thread_id == self.root_id {
                    self.seen_root_ops.lock().unwrap().push(op.clone());
                    let n = self.root_calls.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async move {
                        if n == 0 {
                            ModelExecutionOutput {
                                emitted_partial_output: false,
                                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                                    MessageRole::Assistant,
                                    "root turn 1",
                                ))),
                            }
                        } else if n == 1 {
                            ModelExecutionOutput {
                                emitted_partial_output: false,
                                outcome: Err(OperationError::model(
                                    ModelFailureKind::ContextOverflow,
                                    "overflow triggers compact",
                                )),
                            }
                        } else {
                            ModelExecutionOutput {
                                emitted_partial_output: false,
                                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                                    MessageRole::Assistant,
                                    "healthy recovery reply",
                                ))),
                            }
                        }
                    })
                } else {
                    let gate = Arc::clone(&self.child_gate);
                    Box::pin(async move {
                        gate.notified().await;
                        ModelExecutionOutput {
                            emitted_partial_output: false,
                            outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                                MessageRole::Assistant,
                                "child durable notice",
                            ))),
                        }
                    })
                }
            }
        }

        let model = Arc::new(MultiThreadModel {
            root_id: root_id_clone,
            child_gate: child_gate_clone,
            root_calls: root_calls_clone,
            seen_root_ops: Mutex::new(Vec::new()),
        });

        let mut rt_config = RuntimeConfig::new(SessionId::new(format!("sess-e2e-{do_abort}")));
        rt_config.enable_collab_tools = true;
        rt_config.compaction_policy = CompactionPolicy::default()
            .with_auto_compact_on_overflow(true)
            .with_keep_recent_messages(1);
        let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("rt");
        let mut host_cfg = HostConfig::new(OwnerEpoch::INITIAL);
        host_cfg.compactor = Some(Arc::clone(&compactor) as Arc<dyn Compactor>);

        let host = Host::spawn(
            rt,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::clone(&model) as Arc<dyn ModelProvider>,
            host_cfg,
        );
        let mut events = host.subscribe_events();

        host.attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .unwrap();
        let mut child_spec = AttachThreadSpec::new(child_id.clone(), PersistenceMode::Durable);
        child_spec.parent_thread_id = Some(root_id.clone());
        host.attach_thread(child_spec).await.unwrap();

        // Root turn 1.
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("root-p1"),
            root_id.clone(),
            "turn 1",
        )))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
                && e.command_id.as_ref() == Some(&CommandId::new("root-p1"))
        })
        .await;

        // Start child background task (blocked on child_gate).
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("child-p1"),
            child_id.clone(),
            "background work",
        )))
        .await
        .unwrap();

        // Trigger overflow compaction on root!
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("root-overflow"),
            root_id.clone(),
            "trigger overflow",
        )))
        .await
        .unwrap();
        entered.notified().await;
        assert_eq!(
            host.inspect_thread(root_id.clone())
                .await
                .unwrap()
                .unwrap()
                .status,
            ThreadStatus::Compacting
        );

        // Queue a Prompt on root AND let child complete so ChildNotice arrives while Compacting!
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("root-queued"),
            root_id.clone(),
            "queued while compacting",
        )))
        .await
        .unwrap();
        child_gate.notify_one();
        recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::SubagentCompleted { .. })
                && e.thread_id == root_id
        })
        .await;

        // Fail or Abort the compaction!
        if do_abort {
            host.submit_command(RuntimeCommand::Abort(AbortCommand {
                command_id: CommandId::new("abort-compact"),
                thread_id: root_id.clone(),
                reason: Some("user abort".to_string()),
            }))
            .await
            .unwrap();
        } else {
            release.notify_one();
        }

        let ev_queued = recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
                && e.command_id.as_ref() == Some(&CommandId::new("root-queued"))
        })
        .await;
        if do_abort {
            assert!(matches!(
                ev_queued.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            ));
        } else {
            assert!(matches!(
                ev_queued.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { ref error }
                } if error.kind == OperationErrorKind::CompactionFailed
            ));
        }

        // Verify NO extra RunModel was dispatched for root-queued!
        assert_eq!(root_calls.load(Ordering::SeqCst), 2);
        // Verify ChildNotice was RETAINED!
        let root_view = host.inspect_thread(root_id.clone()).await.unwrap().unwrap();
        assert_eq!(root_view.pending_child_notices.len(), 1);

        // Submit healthy prompt and verify retained ChildNotice is delivered!
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("root-healthy"),
            root_id.clone(),
            "fresh healthy turn",
        )))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(
                e.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            ) && e.command_id.as_ref() == Some(&CommandId::new("root-healthy"))
        })
        .await;

        let last_root_op = model.seen_root_ops.lock().unwrap().last().cloned().unwrap();
        let len = last_root_op.messages.len();
        assert_eq!(
            last_root_op.messages[len - 2]
                .extra
                .get("notification_type"),
            Some(&json!("subagent_completed"))
        );
        assert_eq!(
            last_root_op.messages[len - 1].content[0],
            ContentBlock::text("fresh healthy turn")
        );

        let report = host.shutdown().await.expect("shutdown");
        assert_eq!(report.outcome, ShutdownOutcome::Clean);
    }
}

#[tokio::test]
async fn host_fails_closed_without_compactor_and_isolates_compactor_panic_without_permit_leak() {
    // Part A: No compactor configured -> fail closed with CompactionFailed.
    {
        let db = TempSqliteDb::new("no-compactor");
        let store = Arc::new(SqliteStore::open(db.path()).unwrap());
        let model = ScriptedModel::new(|_| ModelExecutionOutput {
            emitted_partial_output: false,
            outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "ok",
            ))),
        });
        let mut rt_config = RuntimeConfig::new(SessionId::new("sess-no-compactor"));
        rt_config.compaction_policy.keep_recent_messages = 1;
        let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();
        let host = Host::spawn(
            rt,
            store,
            model,
            HostConfig::new(OwnerEpoch::INITIAL), // compactor = None
        );
        let mut events = host.subscribe_events();
        let root = ThreadId::new("root");
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .unwrap();
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "hello",
        )))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
        })
        .await;

        host.submit_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("c1"),
            thread_id: root.clone(),
        }))
        .await
        .unwrap();
        let ev = recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::CompactionFailed { .. })
        })
        .await;
        assert!(matches!(
            ev.payload,
            RuntimeEventPayload::CompactionFailed { ref error, .. }
                if error.kind == OperationErrorKind::CompactionFailed
        ));
        let report = host.shutdown().await.unwrap();
        assert_eq!(report.outcome, ShutdownOutcome::Clean);
    }

    // Part B: Panicking Compactor with max_concurrent_workers = 1 isolates cleanly & leaks zero permits.
    {
        struct PanickingCompactor;
        impl Compactor for PanickingCompactor {
            fn compact_context(
                &self,
                _op: CompactContextOperation,
                _ctx: CompactionExecutionContext,
            ) -> BoxFuture<'_, Result<CompactionSummary, OperationError>> {
                Box::pin(async move {
                    panic!("compactor exploded");
                })
            }
        }

        let db = TempSqliteDb::new("panic-compactor");
        let store = Arc::new(SqliteStore::open(db.path()).unwrap());
        let model = ScriptedModel::new(|_| ModelExecutionOutput {
            emitted_partial_output: false,
            outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "still alive",
            ))),
        });
        let mut rt_config = RuntimeConfig::new(SessionId::new("sess-panic-compactor"));
        rt_config.compaction_policy.keep_recent_messages = 1;
        let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();
        let mut host_cfg = HostConfig::new(OwnerEpoch::INITIAL);
        host_cfg.max_concurrent_workers = 1;
        host_cfg.compactor = Some(Arc::new(PanickingCompactor));

        let host = Host::spawn(rt, store, model, host_cfg);
        let mut events = host.subscribe_events();
        let root = ThreadId::new("root");
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .unwrap();

        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "hello",
        )))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
        })
        .await;

        host.submit_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("c-panic"),
            thread_id: root.clone(),
        }))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(
                e.payload,
                RuntimeEventPayload::CompactionFailed { ref error, .. }
                    if error.kind == OperationErrorKind::CompactionFailed
                        && error.message.contains("compactor exploded")
            )
        })
        .await;

        // If worker permit leaked, max_concurrent_workers == 1 would deadlock this Prompt!
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-after-panic"),
            root.clone(),
            "verify permit released",
        )))
        .await
        .unwrap();
        recv_event_matching(&mut events, |e| {
            matches!(
                e.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            ) && e.command_id.as_ref() == Some(&CommandId::new("p-after-panic"))
        })
        .await;

        let report = host.shutdown().await.unwrap();
        assert_eq!(report.outcome, ShutdownOutcome::Clean);
    }
}

#[tokio::test(start_paused = true)]
async fn host_sqlite_e2e_compaction_timeout_fires_via_next_wakeup_cancels_worker_and_settles_queued_prompt()
 {
    let db = TempSqliteDb::new("timeout-closure");
    let store = Arc::new(SqliteStore::open(db.path()).expect("open sqlite"));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let compactor = Arc::new(GatedCompactor {
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
        fail_with: Mutex::new(None),
        wait_for_cancel: true,
    });

    let model_calls = Arc::new(AtomicUsize::new(0));
    let model_calls_clone = Arc::clone(&model_calls);
    let model = ScriptedModel::new(move |_| {
        model_calls_clone.fetch_add(1, Ordering::SeqCst);
        ModelExecutionOutput {
            emitted_partial_output: false,
            outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "ok",
            ))),
        }
    });

    let mut rt_config = RuntimeConfig::new(SessionId::new("sess-host-compact-timeout"));
    rt_config.compaction_policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(false)
        .with_keep_recent_messages(1)
        .with_compaction_timeout_ms(500);
    let rt = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("rt");
    let mut host_cfg = HostConfig::new(OwnerEpoch::INITIAL);
    host_cfg.compactor = Some(Arc::clone(&compactor) as Arc<dyn Compactor>);

    let host = Host::spawn(rt, store, model, host_cfg);
    let mut events = host.subscribe_events();
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .unwrap();

    // Seed one turn.
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "seed turn",
    )))
    .await
    .unwrap();
    recv_event_matching(&mut events, |e| {
        matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
            && e.command_id.as_ref() == Some(&CommandId::new("p1"))
    })
    .await;

    // Trigger manual compaction with 500ms timeout and queue a Prompt while Compacting.
    host.submit_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("c-timeout"),
        thread_id: root.clone(),
    }))
    .await
    .unwrap();
    entered.notified().await;
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-queued-timeout"),
        root.clone(),
        "queued before timeout",
    )))
    .await
    .unwrap();

    // Advance paused Tokio clock by 500ms -> Host next_wakeup fires compaction timeout!
    tokio::time::advance(Duration::from_millis(500)).await;

    let ev_settled = recv_event_matching(&mut events, |e| {
        matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
            && e.command_id.as_ref() == Some(&CommandId::new("p-queued-timeout"))
    })
    .await;
    assert!(matches!(
        ev_settled.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Failed { ref error }
        } if error.kind == OperationErrorKind::CompactionFailed
    ));
    // Queued prompt MUST NOT have triggered RunModel (only the initial seed turn ran).
    assert_eq!(model_calls.load(Ordering::SeqCst), 1);

    let acks = host.cancel_acks().await.unwrap();
    assert!(acks.iter().any(|a| {
        a.target_operation_kind == agentkit_runtime_core::OperationKind::CompactContext
            && a.ack == CancelAck::Requested
    }));

    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
}
