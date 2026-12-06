use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    ApprovalDecision, ApprovalResolutionOutcome, AttachThreadSpec, AuthorizeToolOperation,
    CanonicalMessage, CommandId, ContentBlock, CoreError, FollowUpCommand, LogicalTime,
    MessageRole, ModelResponse, OperationError, OperationKind, PersistenceMode, PromptCommand,
    RequestApprovalOperation, ResolveApprovalCommand, RunId, RunModelOperation, RunOutcome,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload,
    SessionId, SteerCommand, ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolCall,
    ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
use agentkit_runtime_host::{
    ApprovalHandler, BoxFuture, Host, HostConfig, HostError, ModelExecutionContext,
    ModelExecutionOutput, ModelProvider, ShutdownOutcome, ToolAuthorizationContext, ToolAuthorizer,
    ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{MemoryStore, OwnerEpoch, SqliteStore, Store};
use serde_json::{Value, json};
use tokio::sync::{Notify, broadcast, mpsc};

static TEMP_DB_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSqliteDb {
    path: PathBuf,
}

impl TempSqliteDb {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_DB_SEQ.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("agentkit_runtime_host_{prefix}_{pid}_{seq}.sqlite"));
        let _ = std::fs::remove_file(&path);
        Self { path }
    }

    fn open(&self) -> Arc<SqliteStore> {
        Arc::new(SqliteStore::open(&self.path).expect("open SqliteStore"))
    }
}

impl Drop for TempSqliteDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(format!("{}-wal", self.path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", self.path.display()));
    }
}

fn read_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn write_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn assistant_tool_calls(calls: Vec<ToolCall>) -> ModelResponse {
    let content = calls
        .iter()
        .map(|c| ContentBlock::ToolUse {
            call_id: c.call_id.clone(),
            name: c.name.clone(),
            arguments: c.arguments.clone(),
            extra: BTreeMap::new(),
        })
        .collect();
    ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
        tool_calls: calls,
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

/// Strict transcript invariant checker:
/// - Every Assistant message containing `ToolUse` blocks `[id_0, ..., id_{k-1}]` MUST be
///   immediately followed by EXACTLY `k` `MessageRole::Tool` messages whose `ToolResult.call_id`s
///   match `[id_0, ..., id_{k-1}]` in EXACT call order (zero missing, zero extra, zero reordered).
/// - No orphan `MessageRole::Tool` message may ever appear outside a paired Assistant group.
fn assert_complete_transcript_tool_pairing(entries: &[TranscriptEntry]) {
    let messages: Vec<&CanonicalMessage> = entries
        .iter()
        .filter_map(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => Some(message),
            TranscriptEntryKind::SystemPrompt { .. }
            | TranscriptEntryKind::ToolStarted { .. }
            | TranscriptEntryKind::ApprovalRequested { .. }
            | TranscriptEntryKind::ApprovalResolved { .. }
            | TranscriptEntryKind::Compaction { .. }
            | _ => None,
        })
        .collect();

    let mut i = 0usize;
    while i < messages.len() {
        let msg = messages[i];
        assert_ne!(
            msg.role,
            MessageRole::Tool,
            "orphan Tool message at message index {i}: {msg:?}"
        );
        if msg.role == MessageRole::Assistant {
            let expected_call_ids: Vec<ToolCallId> = msg
                .content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::ToolUse { call_id, .. } => Some(call_id.clone()),
                    _ => None,
                })
                .collect();
            i += 1;
            for (offset, expected_id) in expected_call_ids.iter().enumerate() {
                assert!(
                    i < messages.len(),
                    "missing paired ToolResult for call `{expected_id}` (offset {offset})"
                );
                let tool_msg = messages[i];
                assert_eq!(
                    tool_msg.role,
                    MessageRole::Tool,
                    "expected ToolResult message for `{expected_id}` at index {i}, got {:?}",
                    tool_msg.role
                );
                assert_eq!(
                    tool_msg.content.len(),
                    1,
                    "each Tool message must hold exactly one ToolResult block"
                );
                match &tool_msg.content[0] {
                    ContentBlock::ToolResult { call_id, .. } => {
                        assert_eq!(
                            call_id, expected_id,
                            "tool result pairing order mismatch at index {i}"
                        );
                    }
                    other => panic!("expected ToolResult block, got {other:?}"),
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

async fn wait_for_run_settled(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    thread_id: &ThreadId,
    command_id: &CommandId,
) -> (RunOutcome, RunId, Vec<RuntimeEvent>) {
    let mut collected = Vec::new();
    let (outcome, run_id) = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = rx.recv().await.expect("event stream open");
            collected.push(ev.clone());
            if &ev.thread_id == thread_id
                && ev.command_id.as_ref() == Some(command_id)
                && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
            {
                return (outcome, ev.run_id.expect("run_id on RunSettled"));
            }
        }
    })
    .await
    .expect("timed out waiting for RunSettled");
    (outcome, run_id, collected)
}

struct AllowAllAuthorizer;

impl ToolAuthorizer for AllowAllAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(
            async move { Ok(ToolAuthorizationDecision::allow(op.raw_arguments).expect("allow")) },
        )
    }
}

struct RecordingToolRunner {
    executed: Arc<Mutex<Vec<ToolCallId>>>,
}

impl ToolRunner for RecordingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let executed = Arc::clone(&self.executed);
        Box::pin(async move {
            executed.lock().expect("lock").push(op.call_id.clone());
            Ok(json!({"executed": op.call_id.as_str()}))
        })
    }
}

// ---------------------------------------------------------------------------
// Test 1: Concurrent Steer + multiple FollowUps on real Host + real SqliteStore
// ---------------------------------------------------------------------------

struct SteerAndFollowUpModelProvider {
    step1_entered: Arc<Notify>,
    step1_release: Arc<Notify>,
    calls: AtomicUsize,
    recorded_ops: Arc<Mutex<Vec<RunModelOperation>>>,
}

impl ModelProvider for SteerAndFollowUpModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let step1_entered = Arc::clone(&self.step1_entered);
        let step1_release = Arc::clone(&self.step1_release);
        let recorded_ops = Arc::clone(&self.recorded_ops);
        Box::pin(async move {
            recorded_ops.lock().expect("lock").push(op.clone());
            match call {
                1 => {
                    // Hold step 1 so concurrent tasks can submit Steer + FollowUp #1 + FollowUp #2!
                    step1_entered.notify_one();
                    step1_release.notified().await;
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(assistant_tool_calls(vec![
                            ToolCall {
                                call_id: ToolCallId::new("skip_0"),
                                name: "read_file".to_string(),
                                arguments: json!({"path": "a.rs"}),
                                extra: BTreeMap::new(),
                            },
                            ToolCall {
                                call_id: ToolCallId::new("skip_1"),
                                name: "write_file".to_string(),
                                arguments: json!({"path": "b.rs"}),
                                extra: BTreeMap::new(),
                            },
                            ToolCall {
                                call_id: ToolCallId::new("skip_2"),
                                name: "read_file".to_string(),
                                arguments: json!({"path": "c.rs"}),
                                extra: BTreeMap::new(),
                            },
                        ])),
                    }
                }
                2 => {
                    // Steered step: runs one real tool.
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(assistant_tool_calls(vec![ToolCall {
                            call_id: ToolCallId::new("steered_read"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "Cargo.toml"}),
                            extra: BTreeMap::new(),
                        }])),
                    }
                }
                3 => {
                    // Tool-free reply after steered tool -> triggers FollowUp #1!
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "steered work finished",
                        ))),
                    }
                }
                4 => {
                    // FollowUp #1 triggers a real tool call!
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(assistant_tool_calls(vec![ToolCall {
                            call_id: ToolCallId::new("fu1_tool"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "lib.rs"}),
                            extra: BTreeMap::new(),
                        }])),
                    }
                }
                5 => {
                    // Tool-free reply for FollowUp #1 -> triggers FollowUp #2!
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "follow-up 1 done",
                        ))),
                    }
                }
                6 => {
                    // Tool-free reply for FollowUp #2 -> settles Prompt 1!
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "follow-up 2 done",
                        ))),
                    }
                }
                _ => {
                    // Prompt 2 on RunId(2)
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "prompt 2 settled",
                        ))),
                    }
                }
            }
        })
    }
}

#[tokio::test]
async fn host_e2e_concurrent_steer_and_followup_preserve_complete_tool_pairing_and_terminal_prompt_outcome()
 {
    let db = TempSqliteDb::new("steer_followup_e2e");
    let store = db.open();

    let mut rt_config = RuntimeConfig::new(SessionId::new("host-steer-fu-sqlite"));
    rt_config.tools = vec![read_tool_spec("read_file"), write_tool_spec("write_file")];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");

    let step1_entered = Arc::new(Notify::new());
    let step1_release = Arc::new(Notify::new());
    let recorded_ops = Arc::new(Mutex::new(Vec::new()));
    let executed_tools = Arc::new(Mutex::new(Vec::new()));

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(AllowAllAuthorizer));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed_tools),
    }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(SteerAndFollowUpModelProvider {
            step1_entered: Arc::clone(&step1_entered),
            step1_release: Arc::clone(&step1_release),
            calls: AtomicUsize::new(0),
            recorded_ops: Arc::clone(&recorded_ops),
        }),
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

    // Submit Prompt 1.
    let prompt1_cmd = CommandId::new("p1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt1_cmd.clone(),
        root.clone(),
        "initial prompt",
    )))
    .await
    .expect("submit p1");

    // Wait until RunModel step 1 is actively executing in off-loop worker.
    step1_entered.notified().await;

    // Concurrent Prompt MUST be rejected with busy while RunId(1) is active!
    let busy_err = host
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-rejected-busy"),
            root.clone(),
            "should be busy",
        )))
        .await
        .unwrap_err();
    assert!(matches!(
        busy_err,
        HostError::Core(CoreError::ThreadBusy { .. })
    ));

    // Submit Steer + FollowUp #1 + FollowUp #2 concurrently across tasks while step 1 is in flight.
    let h1 = host.clone();
    let h2 = host.clone();
    let h3 = host.clone();
    let r1 = root.clone();
    let r2 = root.clone();
    let r3 = root.clone();

    let t_steer = tokio::spawn(async move {
        h1.submit_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-1"),
            r1,
            "skip step 1 tools and inspect Cargo.toml",
        )))
        .await
        .expect("admit steer")
    });
    // Ensure deterministic FollowUp FIFO order (#1 before #2) while still racing against Steer.
    let t_fu = tokio::spawn(async move {
        h2.submit_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("fu-1"),
            r2,
            "follow-up 1: read lib.rs",
        )))
        .await
        .expect("admit fu-1");
        h3.submit_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("fu-2"),
            r3,
            "follow-up 2: final wrap-up",
        )))
        .await
        .expect("admit fu-2");
    });

    let _ = t_steer.await.expect("join steer");
    t_fu.await.expect("join fu");

    // Release step 1 RunModel now that Steer & both FollowUps are queued!
    step1_release.notify_one();

    // Wait for Prompt 1 to settle after Steer + FollowUp #1 + FollowUp #2 all complete on RunId(1).
    let (outcome1, run_id1, _) = wait_for_run_settled(&mut events, &root, &prompt1_cmd).await;
    assert!(matches!(outcome1, RunOutcome::Settled { .. }));
    assert_eq!(run_id1, RunId(1));

    // Verify skipped step 1 tools NEVER executed; ONLY steered_read & fu1_tool ran!
    assert_eq!(
        *executed_tools.lock().expect("lock"),
        vec![ToolCallId::new("steered_read"), ToolCallId::new("fu1_tool")]
    );

    // Verify all 6 model calls for Prompt 1 shared RunId(1) and FollowUp order was strictly FIFO.
    {
        let ops = recorded_ops.lock().expect("lock");
        assert_eq!(ops.len(), 6);
        for op in ops.iter() {
            assert_eq!(op.run_id, RunId(1));
        }
        assert_eq!(
            ops[1].messages.last().unwrap().content,
            vec![ContentBlock::text(
                "skip step 1 tools and inspect Cargo.toml"
            )]
        );
        assert_eq!(
            ops[3].messages.last().unwrap().content,
            vec![ContentBlock::text("follow-up 1: read lib.rs")]
        );
        assert_eq!(
            ops[5].messages.last().unwrap().content,
            vec![ContentBlock::text("follow-up 2: final wrap-up")]
        );
    }

    // Submit Prompt 2 after RunId(1) settled -> starts RunId(2) and reaches explicit Settled outcome.
    let prompt2_cmd = CommandId::new("p2");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt2_cmd.clone(),
        root.clone(),
        "second prompt",
    )))
    .await
    .expect("submit p2");
    let (outcome2, run_id2, _) = wait_for_run_settled(&mut events, &root, &prompt2_cmd).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));
    assert_eq!(run_id2, RunId(2));

    // Graceful shutdown flushes Durable SqliteStore cleanly.
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    // Load directly from SqliteStore and verify 100% intact 1-to-1 Assistant<->Tool pairing!
    let stored = store
        .load_thread(&root)
        .expect("load sqlite")
        .expect("thread stored");
    assert_complete_transcript_tool_pairing(&stored.entries);
}

// ---------------------------------------------------------------------------
// Test 2: Steer cancels slow AuthorizeTool while waiting for in-flight RunTool
// ---------------------------------------------------------------------------

struct SlowToolAndSlowAuthModelProvider {
    calls: AtomicUsize,
    step2_messages: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for SlowToolAndSlowAuthModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let step2_messages = Arc::clone(&self.step2_messages);
        Box::pin(async move {
            if call == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new("s0_running"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "fast.rs"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("s1_slow_auth"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "slow_auth.rs"}),
                            extra: BTreeMap::new(),
                        },
                    ])),
                }
            } else {
                *step2_messages.lock().expect("lock") = op.messages;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "settled after cancelling slow auth and awaiting s0",
                    ))),
                }
            }
        })
    }
}

struct MixedSpeedAuthorizer {
    s1_auth_entered: Arc<Notify>,
    s1_auth_cancelled: Arc<Notify>,
}

impl ToolAuthorizer for MixedSpeedAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        let s1_auth_entered = Arc::clone(&self.s1_auth_entered);
        let s1_auth_cancelled = Arc::clone(&self.s1_auth_cancelled);
        Box::pin(async move {
            if op.call_id == ToolCallId::new("s0_running") {
                Ok(ToolAuthorizationDecision::allow(op.raw_arguments).expect("allow"))
            } else {
                s1_auth_entered.notify_one();
                ctx.cancel.cancelled().await;
                s1_auth_cancelled.notify_one();
                Err(OperationError::cancelled(
                    "auth cancelled by steer",
                    agentkit_runtime_core::SideEffectStatus::None,
                ))
            }
        })
    }
}

struct GatedToolRunner {
    s0_entered: Arc<Notify>,
    s0_release: Arc<Notify>,
    executed: Arc<Mutex<Vec<ToolCallId>>>,
}

impl ToolRunner for GatedToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let s0_entered = Arc::clone(&self.s0_entered);
        let s0_release = Arc::clone(&self.s0_release);
        let executed = Arc::clone(&self.executed);
        Box::pin(async move {
            executed.lock().expect("lock").push(op.call_id.clone());
            s0_entered.notify_one();
            s0_release.notified().await;
            Ok(json!({"content": "s0 completed cleanly"}))
        })
    }
}

#[tokio::test]
async fn host_e2e_steer_cancels_slow_authorizer_waits_for_in_flight_tool_and_commits_in_order() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-steer-cancel-auth"));
    rt_config.tools = vec![read_tool_spec("read_file")];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());

    let s1_auth_entered = Arc::new(Notify::new());
    let s1_auth_cancelled = Arc::new(Notify::new());
    let s0_entered = Arc::new(Notify::new());
    let s0_release = Arc::new(Notify::new());
    let executed = Arc::new(Mutex::new(Vec::new()));
    let step2_messages = Arc::new(Mutex::new(Vec::new()));

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(MixedSpeedAuthorizer {
        s1_auth_entered: Arc::clone(&s1_auth_entered),
        s1_auth_cancelled: Arc::clone(&s1_auth_cancelled),
    }));
    host_config.tool_runner = Some(Arc::new(GatedToolRunner {
        s0_entered: Arc::clone(&s0_entered),
        s0_release: Arc::clone(&s0_release),
        executed: Arc::clone(&executed),
    }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(SlowToolAndSlowAuthModelProvider {
            calls: AtomicUsize::new(0),
            step2_messages: Arc::clone(&step2_messages),
        }),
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

    let prompt_cmd = CommandId::new("p1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "read both",
    )))
    .await
    .expect("prompt");

    // Wait until s0 is actively executing RunTool AND s1 is actively blocked in AuthorizeTool!
    tokio::join!(s0_entered.notified(), s1_auth_entered.notified());

    // Submit Steer -> MUST cancel s1's AuthorizeTool while letting s0 continue running!
    host.submit_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-cancel-auth"),
        root.clone(),
        "skip s1 and continue once s0 finishes",
    )))
    .await
    .expect("steer");

    // Cooperative cancel signal reaches s1 authorizer promptly!
    tokio::time::timeout(Duration::from_secs(5), s1_auth_cancelled.notified())
        .await
        .expect("s1 authorizer should be cancelled by Steer");

    // Verify Host recorded CancelAck targeting AuthorizeTool (and NOT RunTool!).
    let acks = host.cancel_acks().await.expect("cancel acks");
    assert_eq!(acks.len(), 1);
    assert_eq!(acks[0].target_operation_kind, OperationKind::AuthorizeTool);

    // Release s0 RunTool -> run settles with exact call-order commit [s0 ok, s1 skipped_by_steer] + Steer!
    s0_release.notify_one();
    let (outcome, _, _) = wait_for_run_settled(&mut events, &root, &prompt_cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Only s0 executed; s1 never ran.
    assert_eq!(
        *executed.lock().expect("lock"),
        vec![ToolCallId::new("s0_running")]
    );

    // Verify step 2 messages: [User, Assistant(s0,s1), Tool(s0 ok), Tool(s1 skipped_by_steer), User(steer)].
    {
        let msgs = step2_messages.lock().expect("lock");
        assert_eq!(msgs.len(), 5);
        match &msgs[2].content[0] {
            ContentBlock::ToolResult {
                call_id, is_error, ..
            } => {
                assert_eq!(call_id, &ToolCallId::new("s0_running"));
                assert!(!is_error);
            }
            other => panic!("expected ToolResult s0, got {other:?}"),
        }
        match &msgs[3].content[0] {
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => {
                assert_eq!(call_id, &ToolCallId::new("s1_slow_auth"));
                assert!(*is_error);
                assert_eq!(content["code"], "skipped_by_steer");
                assert_eq!(extra.get("side_effect_status"), Some(&json!("none")));
            }
            other => panic!("expected ToolResult s1, got {other:?}"),
        }
        assert_eq!(
            msgs[4].content,
            vec![ContentBlock::text("skip s1 and continue once s0 finishes")]
        );
    }

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    let stored = store.load_thread(&root).unwrap().unwrap();
    assert_complete_transcript_tool_pairing(&stored.entries);
}

// ---------------------------------------------------------------------------
// Test 3: Steer exits WaitingApproval + FollowUp stays queued + late ResolveApproval rejected
// ---------------------------------------------------------------------------

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        let _ = self.tx.send(op);
    }
}

struct RequireApprovalAuthorizer;

impl ToolAuthorizer for RequireApprovalAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            Ok(
                ToolAuthorizationDecision::require_approval(op.raw_arguments, "pol-v1")
                    .expect("require_approval")
                    .with_approval_timeout_ms(60_000),
            )
        })
    }
}

struct ApprovalSteerModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for ApprovalSteerModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Box::pin(async move {
            match call {
                1 => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new("appr_0"),
                            name: "shell".to_string(),
                            arguments: json!({"cmd": "rm -rf build"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("appr_1"),
                            name: "shell".to_string(),
                            arguments: json!({"cmd": "cargo build"}),
                            extra: BTreeMap::new(),
                        },
                    ])),
                },
                2 => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "ok skipped shell commands per steer",
                    ))),
                },
                _ => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "answered queued follow-up too",
                    ))),
                },
            }
        })
    }
}

#[tokio::test]
async fn host_e2e_steer_exits_waiting_approval_rejects_late_resolve_and_clears_shutdown_pending_approvals()
 {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-steer-approval"));
    rt_config.tools = vec![write_tool_spec("shell")];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let executed = Arc::new(Mutex::new(Vec::new()));
    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed),
    }));
    host_config.approval_handler = Some(Arc::new(ChannelApprovalHandler { tx: appr_tx }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(ApprovalSteerModelProvider {
            calls: AtomicUsize::new(0),
        }),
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

    let prompt_cmd = CommandId::new("p-appr");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "clean and rebuild",
    )))
    .await
    .expect("prompt");

    // Wait for ApprovalHandler to receive RequestApproval for appr_0.
    let req = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("timeout waiting for approval")
        .expect("channel open");
    assert_eq!(req.call_id, ToolCallId::new("appr_0"));
    assert_eq!(
        host.inspect_thread(root.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::WaitingApproval
    );

    // FollowUp during WaitingApproval MUST NOT interrupt approval!
    host.submit_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        CommandId::new("fu-in-approval"),
        root.clone(),
        "also report git status after",
    )))
    .await
    .expect("followup in WaitingApproval");
    let still_waiting = host.inspect_thread(root.clone()).await.unwrap().unwrap();
    assert_eq!(still_waiting.status, ThreadStatus::WaitingApproval);
    assert_eq!(still_waiting.pending_approvals.len(), 1);

    // Steer exits WaitingApproval immediately, skips appr_0 & appr_1, then FollowUp drains after Steer!
    host.submit_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-in-approval"),
        root.clone(),
        "skip clean & rebuild",
    )))
    .await
    .expect("steer in WaitingApproval");

    // Late ResolveApproval MUST be rejected!
    let late_err = host
        .submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-resolve"),
            thread_id: root.clone(),
            runtime_incarnation: req.runtime_incarnation,
            operation_id: req.operation_id,
            call_id: req.call_id,
            args_hash: req.args_hash,
            policy_version: req.policy_version,
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .await
        .unwrap_err();
    assert!(matches!(
        late_err,
        HostError::Core(CoreError::InvalidStateForCommand { .. })
    ));

    let (outcome, run_id, collected) = wait_for_run_settled(&mut events, &root, &prompt_cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert_eq!(run_id, RunId(1));
    assert!(executed.lock().expect("lock").is_empty(), "zero tools ran");
    assert!(collected.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::ApprovalResolved {
                outcome: ApprovalResolutionOutcome::Steered,
                ..
            }
        )
    }));

    // Graceful shutdown MUST report 0 pending approvals and complete pairing!
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert!(report.pending_approvals.is_empty());

    let stored = store.load_thread(&root).unwrap().unwrap();
    assert_complete_transcript_tool_pairing(&stored.entries);
}

// ---------------------------------------------------------------------------
// Test 4: High-concurrency Prompt / Steer / FollowUp storm on real Host
// ---------------------------------------------------------------------------

struct StormModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for StormModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            // Alternate between tool calls (when last message was User) and tool-free answers
            // (when last message was Tool) so every turn terminates cleanly in bounded steps.
            let last_is_user = op
                .messages
                .last()
                .is_some_and(|m| m.role == MessageRole::User);
            if last_is_user && call <= 12 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new(format!("storm_call_{call}_a")),
                            name: "read_file".to_string(),
                            arguments: json!({"step": call, "idx": 0}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new(format!("storm_call_{call}_b")),
                            name: "write_file".to_string(),
                            arguments: json!({"step": call, "idx": 1}),
                            extra: BTreeMap::new(),
                        },
                    ])),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        format!("storm reply {call}"),
                    ))),
                }
            }
        })
    }
}

struct FastSlowToolRunner;

impl ToolRunner for FastSlowToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(4)).await;
            Ok(json!({"ok": op.call_id.as_str()}))
        })
    }
}

#[tokio::test]
async fn host_e2e_concurrent_spam_of_prompt_steer_followup_never_corrupts_pairing_and_every_accepted_prompt_settles()
 {
    let db = TempSqliteDb::new("steer_followup_storm");
    let store = db.open();

    let mut rt_config = RuntimeConfig::new(SessionId::new("host-storm"));
    rt_config.tools = vec![read_tool_spec("read_file"), write_tool_spec("write_file")];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(AllowAllAuthorizer));
    host_config.tool_runner = Some(Arc::new(FastSlowToolRunner));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(StormModelProvider {
            calls: AtomicUsize::new(0),
        }),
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

    // Collect every RunSettled command_id observed across the entire test.
    let settled_prompt_cmds = Arc::new(Mutex::new(BTreeSet::new()));
    let settled_collector = Arc::clone(&settled_prompt_cmds);
    let collector_task = tokio::spawn(async move {
        loop {
            match events.recv().await {
                Ok(ev) => {
                    if let RuntimeEventPayload::RunSettled { .. } = ev.payload
                        && let Some(cid) = ev.command_id
                    {
                        settled_collector.lock().expect("lock").insert(cid);
                    }
                }
                Err(broadcast::error::RecvError::Closed) => break,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
            }
        }
    });

    let accepted_prompts = Arc::new(Mutex::new(BTreeSet::new()));

    // First prompt is guaranteed admitted.
    let p0 = CommandId::new("storm-prompt-0");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p0.clone(),
        root.clone(),
        "kick off storm",
    )))
    .await
    .expect("p0 admitted");
    accepted_prompts.lock().expect("lock").insert(p0);

    // Spawn 18 concurrent tasks firing Prompts, Steers, and FollowUps!
    let mut handles = Vec::new();
    for i in 1..=6usize {
        let h = host.clone();
        let tid = root.clone();
        let accepted = Arc::clone(&accepted_prompts);
        handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((i as u64) * 3)).await;
            let cid = CommandId::new(format!("storm-prompt-{i}"));
            match h
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    cid.clone(),
                    tid,
                    format!("concurrent prompt {i}"),
                )))
                .await
            {
                Ok(_) => {
                    accepted.lock().expect("lock").insert(cid);
                }
                Err(HostError::Core(CoreError::ThreadBusy { .. })) => {}
                Err(other) => panic!("unexpected Prompt error: {other:?}"),
            }
        }));

        let h = host.clone();
        let tid = root.clone();
        handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((i as u64) * 2)).await;
            let _ = h
                .submit_command(RuntimeCommand::Steer(SteerCommand::text(
                    CommandId::new(format!("storm-steer-{i}")),
                    tid,
                    format!("concurrent steer {i}"),
                )))
                .await;
        }));

        let h = host.clone();
        let tid = root.clone();
        handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((i as u64) * 2 + 1)).await;
            let _ = h
                .submit_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
                    CommandId::new(format!("storm-fu-{i}")),
                    tid,
                    format!("concurrent follow-up {i}"),
                )))
                .await;
        }));
    }

    for h in handles {
        h.await.expect("join storm task");
    }

    // Wait until the thread settles cleanly back to Idle.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let view = host.inspect_thread(root.clone()).await.unwrap().unwrap();
            if view.status == ThreadStatus::Idle {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("thread should settle back to Idle");

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    collector_task.await.expect("join event collector");

    // EVERY accepted Prompt MUST have reached an explicit terminal RunSettled!
    let expected = accepted_prompts.lock().expect("lock").clone();
    let observed = settled_prompt_cmds.lock().expect("lock").clone();
    assert_eq!(
        observed, expected,
        "every accepted Prompt must reach a terminal RunSettled outcome"
    );

    // Persisted SqliteStore transcript MUST have 100% intact 1-to-1 Assistant<->Tool pairing!
    let stored = store.load_thread(&root).unwrap().unwrap();
    assert_complete_transcript_tool_pairing(&stored.entries);
}
