use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    ApprovalDecision, AttachThreadSpec, CanonicalMessage, CheckpointId, CommandId, ContentBlock,
    LogicalTime, MessageRole, ModelResponse, PersistenceMode, PromptCommand,
    RequestApprovalOperation, ResolveApprovalCommand, RunModelOperation, RunOutcome,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload,
    SessionId, SteerCommand, ThreadId, ThreadStatus, ToolAuthorizationMode, ToolCall, ToolCallId,
    ToolSpec, TranscriptEntryKind,
};
use agentkit_runtime_host::{
    ApprovalHandler, BoxFuture, Host, HostConfig, ModelExecutionContext, ModelExecutionOutput,
    ModelProvider, ShutdownOutcome, ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{
    CommitExtension, CommitReceipt, OwnerEpoch, SqliteStore, Store, StoreError, StoredThread,
};
use serde_json::{Value, json};
use tokio::sync::{Notify, broadcast, mpsc};

struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("agentkit-host-collab-{pid}-{seq}-{label}"));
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

struct ObservingSqliteStore {
    inner: SqliteStore,
    create_calls: AtomicUsize,
    fork_calls: AtomicUsize,
    commit_calls: AtomicUsize,
    observed_epochs: Mutex<Vec<OwnerEpoch>>,
}

impl ObservingSqliteStore {
    fn open(path: &Path) -> Arc<Self> {
        Arc::new(Self {
            inner: SqliteStore::open(path).expect("open sqlite store"),
            create_calls: AtomicUsize::new(0),
            fork_calls: AtomicUsize::new(0),
            commit_calls: AtomicUsize::new(0),
            observed_epochs: Mutex::new(Vec::new()),
        })
    }

    fn create_calls(&self) -> usize {
        self.create_calls.load(Ordering::SeqCst)
    }

    fn fork_calls(&self) -> usize {
        self.fork_calls.load(Ordering::SeqCst)
    }

    fn observed_epochs(&self) -> Vec<OwnerEpoch> {
        self.observed_epochs.lock().expect("lock").clone()
    }
}

impl Store for ObservingSqliteStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &agentkit_runtime_core::CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        self.commit_calls.fetch_add(1, Ordering::SeqCst);
        self.observed_epochs.lock().expect("lock").push(owner_epoch);
        self.inner.commit_batch(owner_epoch, batch, extension)
    }

    fn load_checkpoint(
        &self,
    ) -> Result<Option<agentkit_runtime_core::RuntimeSnapshot>, StoreError> {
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
        self.create_calls.fetch_add(1, Ordering::SeqCst);
        self.observed_epochs.lock().expect("lock").push(owner_epoch);
        self.inner.create_thread(owner_epoch, thread)
    }

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError> {
        self.fork_calls.fetch_add(1, Ordering::SeqCst);
        self.observed_epochs.lock().expect("lock").push(owner_epoch);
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

    fn load_commit_extension(
        &self,
        checkpoint_id: CheckpointId,
    ) -> Result<Option<CommitExtension>, StoreError> {
        self.inner.load_commit_extension(checkpoint_id)
    }
}

fn read_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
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

struct ReadToolRunner {
    invoked_tools: Mutex<Vec<String>>,
}

impl ReadToolRunner {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            invoked_tools: Mutex::new(Vec::new()),
        })
    }

    fn invoked_tools(&self) -> Vec<String> {
        self.invoked_tools.lock().expect("lock").clone()
    }
}

impl ToolRunner for ReadToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, agentkit_runtime_core::OperationError>> {
        self.invoked_tools
            .lock()
            .expect("lock")
            .push(op.tool_name.clone());
        Box::pin(async move {
            Ok(json!({"file": op.canonical_arguments["path"], "body": "fn main() {}"}))
        })
    }
}

async fn wait_for_run_settled(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    thread_id: &ThreadId,
    command_id: &CommandId,
) -> (RunOutcome, Vec<RuntimeEvent>) {
    let mut collected = Vec::new();
    let outcome = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = rx.recv().await.expect("event stream open");
            collected.push(ev.clone());
            if &ev.thread_id == thread_id
                && ev.command_id.as_ref() == Some(command_id)
                && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
            {
                return outcome;
            }
        }
    })
    .await
    .expect("timed out waiting for RunSettled");
    (outcome, collected)
}

// ---------------------------------------------------------------------------
// Test 1: E2E Host + SqliteStore: Durable Fork + Ephemeral Fresh + wait_agents
// ---------------------------------------------------------------------------

struct CollabE2eProvider {
    root_step: AtomicUsize,
    seen_child_messages: Mutex<BTreeMap<ThreadId, Vec<CanonicalMessage>>>,
    seen_wait_result: Mutex<Option<Value>>,
}

impl CollabE2eProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            root_step: AtomicUsize::new(0),
            seen_child_messages: Mutex::new(BTreeMap::new()),
            seen_wait_result: Mutex::new(None),
        })
    }
}

impl ModelProvider for CollabE2eProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let tid = op.thread_id.clone();
        if tid == ThreadId::new("root") {
            let step = self.root_step.fetch_add(1, Ordering::SeqCst) + 1;
            if step == 4 {
                // Capture the wait_agents ToolResult delivered to root step 4.
                for msg in op.messages.iter().rev() {
                    if msg.role == MessageRole::Tool {
                        for blk in &msg.content {
                            if let ContentBlock::ToolResult {
                                call_id, content, ..
                            } = blk
                                && call_id.as_str() == "call_wait_both"
                            {
                                *self.seen_wait_result.lock().expect("lock") =
                                    Some(content.clone());
                            }
                        }
                    }
                }
            }
            Box::pin(async move {
                let response = match step {
                    1 => assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("call_read_seed"),
                        name: "read_file".to_string(),
                        arguments: json!({"path": "src/lib.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                    2 => assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new("call_spawn_fork_dur"),
                            name: "spawn_agent".to_string(),
                            arguments: json!({
                                "mode": "fork",
                                "persistence_mode": "durable",
                                "task": "analyze forked context"
                            }),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("call_spawn_fresh_eph"),
                            name: "spawn_agent".to_string(),
                            arguments: json!({
                                "mode": "fresh",
                                "persistence_mode": "ephemeral",
                                "task": "run quick ephemeral check"
                            }),
                            extra: BTreeMap::new(),
                        },
                    ]),
                    3 => {
                        // Extract spawned thread IDs from the paired spawn_agent tool results.
                        let mut fork_id = String::new();
                        let mut fresh_id = String::new();
                        for msg in &op.messages {
                            if msg.role == MessageRole::Tool {
                                for blk in &msg.content {
                                    if let ContentBlock::ToolResult {
                                        call_id, content, ..
                                    } = blk
                                    {
                                        if call_id.as_str() == "call_spawn_fork_dur" {
                                            fork_id =
                                                content["thread_id"].as_str().unwrap().to_string();
                                        } else if call_id.as_str() == "call_spawn_fresh_eph" {
                                            fresh_id =
                                                content["thread_id"].as_str().unwrap().to_string();
                                        }
                                    }
                                }
                            }
                        }
                        assert!(!fork_id.is_empty());
                        assert!(!fresh_id.is_empty());
                        // Intentionally wait in caller order [fresh, fork, fresh] to verify dedup & ordering!
                        assistant_tool_calls(vec![ToolCall {
                            call_id: ToolCallId::new("call_wait_both"),
                            name: "wait_agents".to_string(),
                            arguments: json!({
                                "targets": [fresh_id, fork_id, fresh_id],
                                "mode": "all"
                            }),
                            extra: BTreeMap::new(),
                        }])
                    }
                    _ => ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "aggregated durable fork + ephemeral fresh results",
                    )),
                };
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(response),
                }
            })
        } else {
            self.seen_child_messages
                .lock()
                .expect("lock")
                .insert(tid.clone(), op.messages.clone());
            Box::pin(async move {
                let reply = if tid.as_str().ends_with("child-1") {
                    "durable fork analysis complete"
                } else {
                    "ephemeral fresh check passed"
                };
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        reply,
                    ))),
                }
            })
        }
    }
}

#[tokio::test]
async fn host_sqlite_e2e_spawn_durable_fork_and_ephemeral_fresh_wait_agents_and_settle_parent_run()
{
    let tmp = TempSqliteDb::new("collab-e2e");
    let store = ObservingSqliteStore::open(tmp.path());

    let mut cfg = RuntimeConfig::new(SessionId::new("sess-host-collab"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![read_tool_spec()];

    let mut runtime = Runtime::new(cfg, LogicalTime::from_millis(100)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .unwrap();

    let provider = CollabE2eProvider::new();
    let tool_runner = ReadToolRunner::new();
    let mut host_cfg = HostConfig::new(OwnerEpoch(1));
    host_cfg.tool_runner = Some(tool_runner.clone());

    let host = Host::spawn(runtime, store.clone(), provider.clone(), host_cfg);
    let mut events_rx = host.subscribe_events();

    let cmd_id = CommandId::new("cmd-collab-e2e");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_id.clone(),
        root.clone(),
        "orchestrate durable fork and ephemeral fresh subagents",
    )))
    .await
    .unwrap();

    let (outcome, _events) = wait_for_run_settled(&mut events_rx, &root, &cmd_id).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Graceful shutdown must commit all dirty cuts cleanly.
    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    // Built-in collab tools MUST NEVER have reached external ToolRunner!
    assert_eq!(tool_runner.invoked_tools(), vec!["read_file".to_string()]);

    // Verify caller-ordered deduplicated WaitResult delivered to parent!
    let wait_res = provider
        .seen_wait_result
        .lock()
        .expect("lock")
        .clone()
        .expect("root step 4 must have received wait_agents ToolResult");
    let fork_tid = ThreadId::new("root/child-1");
    let fresh_tid = ThreadId::new("root/child-2");
    assert_eq!(wait_res["status"], "completed");
    assert_eq!(
        wait_res["targets"],
        json!([fresh_tid.as_str(), fork_tid.as_str()])
    );
    assert_eq!(
        wait_res["snapshots"][0]["final_text"],
        "ephemeral fresh check passed"
    );
    assert_eq!(
        wait_res["snapshots"][1]["final_text"],
        "durable fork analysis complete"
    );

    // Verify forked child saw exact atomic prefix [User, Assistant(ToolUse read_file), Tool(read_file), User(opening task)]
    // and ZERO dangling spawn_agent ToolUse!
    let child_msgs = provider.seen_child_messages.lock().expect("lock");
    let fork_msgs = child_msgs.get(&fork_tid).expect("fork child ran");
    assert_eq!(
        fork_msgs.iter().map(|m| m.role).collect::<Vec<_>>(),
        vec![
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::User,
        ]
    );
    let fresh_msgs = child_msgs.get(&fresh_tid).expect("fresh child ran");
    assert_eq!(
        fresh_msgs.iter().map(|m| m.role).collect::<Vec<_>>(),
        vec![MessageRole::User]
    );

    // Verify SQLite persistence on disk:
    // - Forked Durable child exists in SQLite with full atomic seed + its own run transcript!
    // - Ephemeral Fresh child has ZERO rows in SQLite!
    assert_eq!(store.fork_calls(), 1);
    assert_eq!(store.create_calls(), 0);
    assert!(store.observed_epochs().iter().all(|e| *e == OwnerEpoch(1)));

    let stored_fork = store
        .load_thread(&fork_tid)
        .unwrap()
        .expect("durable fork child must be persisted in SqliteStore");
    assert_eq!(stored_fork.parent_thread_id, Some(root.clone()));
    assert!(stored_fork.entries.len() >= 5);
    assert!(
        !stored_fork.entries.iter().any(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => message.content.iter().any(|b| matches!(
                b,
                ContentBlock::ToolUse { name, .. } if name == "spawn_agent"
            )),
            _ => false,
        }),
        "persisted fork child must never contain parent's dangling spawn_agent ToolUse"
    );

    assert_eq!(
        store.load_thread(&fresh_tid).unwrap(),
        None,
        "ephemeral child must emit zero storage operations and leave zero rows in SqliteStore"
    );
    assert!(store.load_thread(&root).unwrap().is_some());
}

// ---------------------------------------------------------------------------
// Test 2: Host + SqliteStore: wait_timeout via next_wakeup + subagent_completed
// ---------------------------------------------------------------------------

struct SlowChildTimeoutProvider {
    root_step: AtomicUsize,
    release_child: Arc<Notify>,
    child_started: Arc<Notify>,
    seen_root_followup_messages: Mutex<Vec<CanonicalMessage>>,
}

impl ModelProvider for SlowChildTimeoutProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let tid = op.thread_id.clone();
        if tid == ThreadId::new("root") {
            let step = self.root_step.fetch_add(1, Ordering::SeqCst) + 1;
            if step == 4 {
                *self.seen_root_followup_messages.lock().expect("lock") = op.messages.clone();
            }
            Box::pin(async move {
                let response = match step {
                    1 => assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("sp_slow"),
                        name: "spawn_agent".to_string(),
                        arguments: json!({
                            "mode": "fresh",
                            "persistence_mode": "durable",
                            "task": "slow durable work",
                            "suppress_parent_notify": false
                        }),
                        extra: BTreeMap::new(),
                    }]),
                    2 => assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("wt_short"),
                        name: "wait_agents".to_string(),
                        arguments: json!({
                            "targets": ["root/child-1"],
                            "mode": "all",
                            "timeout_ms": 50
                        }),
                        extra: BTreeMap::new(),
                    }]),
                    3 => ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "wait timed out, continuing later",
                    )),
                    _ => ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "received background subagent completion",
                    )),
                };
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(response),
                }
            })
        } else {
            let started = Arc::clone(&self.child_started);
            let release = Arc::clone(&self.release_child);
            Box::pin(async move {
                started.notify_one();
                release.notified().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "slow child finished after timeout",
                    ))),
                }
            })
        }
    }
}

#[tokio::test]
async fn host_sqlite_e2e_wait_timeout_delivers_subagent_completed_on_child_settlement() {
    let tmp = TempSqliteDb::new("wait-timeout-notify");
    let store = ObservingSqliteStore::open(tmp.path());

    let mut cfg = RuntimeConfig::new(SessionId::new("sess-wait-timeout"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .unwrap();

    let release_child = Arc::new(Notify::new());
    let child_started = Arc::new(Notify::new());
    let provider = Arc::new(SlowChildTimeoutProvider {
        root_step: AtomicUsize::new(0),
        release_child: Arc::clone(&release_child),
        child_started: Arc::clone(&child_started),
        seen_root_followup_messages: Mutex::new(Vec::new()),
    });

    let host = Host::spawn(
        runtime,
        store.clone(),
        provider.clone(),
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events_rx = host.subscribe_events();

    let p1 = CommandId::new("p-root-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "spawn slow child and wait briefly",
    )))
    .await
    .unwrap();

    // Parent times out at 50ms and settles p1 WITHOUT aborting child!
    let (outcome1, events1) = wait_for_run_settled(&mut events_rx, &root, &p1).await;
    assert!(matches!(outcome1, RunOutcome::Settled { .. }));
    assert!(events1.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. } if result.timed_out
    )));
    assert_eq!(store.create_calls(), 1);

    // Child is STILL running (was NOT aborted by wait_timeout)!
    let child_tid = ThreadId::new("root/child-1");
    assert_eq!(
        host.inspect_thread(child_tid.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Running
    );

    // Release slow child -> observe SubagentCompleted event on root, zero duplicate WaitCompleted!
    release_child.notify_one();
    let mut saw_subagent_completed = false;
    let mut saw_dup_wait = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Ok(ev) = events_rx.recv().await {
            if matches!(ev.payload, RuntimeEventPayload::WaitCompleted { .. }) {
                saw_dup_wait = true;
            }
            if ev.thread_id == root
                && matches!(
                    &ev.payload,
                    RuntimeEventPayload::SubagentCompleted {
                        child_thread_id,
                        final_text,
                        ..
                    } if child_thread_id == &child_tid
                        && final_text.as_deref() == Some("slow child finished after timeout")
                )
            {
                saw_subagent_completed = true;
                break;
            }
        }
    })
    .await
    .expect("timed out waiting for SubagentCompleted");
    assert!(saw_subagent_completed);
    assert!(!saw_dup_wait);

    // Next Prompt on root injects the background ChildNotice into RunModel!
    let p2 = CommandId::new("p-root-2");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p2.clone(),
        root.clone(),
        "summarize what arrived",
    )))
    .await
    .unwrap();
    let (outcome2, _) = wait_for_run_settled(&mut events_rx, &root, &p2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));

    let followup_msgs = provider
        .seen_root_followup_messages
        .lock()
        .expect("lock")
        .clone();
    assert!(
        followup_msgs.iter().any(|m| {
            m.extra.get("notification_type") == Some(&json!("subagent_completed"))
                && m.extra.get("child_thread_id") == Some(&json!("root/child-1"))
        }),
        "next RunModel must include injected subagent_completed notice: {followup_msgs:?}"
    );

    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
}

// ---------------------------------------------------------------------------
// Test 3: Host + SqliteStore: Steer during WaitingAgents + require_approval_for_spawn
// ---------------------------------------------------------------------------

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        let _ = self.tx.send(op);
    }
}

struct SteerAndApprovalProvider {
    root_step: AtomicUsize,
    release_child: Arc<Notify>,
}

impl ModelProvider for SteerAndApprovalProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        if op.thread_id == ThreadId::new("root") {
            let step = self.root_step.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                let response = match step {
                    1 => assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("sp_appr"),
                        name: "spawn_agent".to_string(),
                        arguments: json!({
                            "mode": "fresh",
                            "persistence_mode": "durable",
                            "task": "background task"
                        }),
                        extra: BTreeMap::new(),
                    }]),
                    2 => assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("wt_steer_orig"),
                        name: "wait_agents".to_string(),
                        arguments: json!({
                            "targets": ["root/child-1"],
                            "mode": "all"
                        }),
                        extra: BTreeMap::new(),
                    }]),
                    _ => ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "steered away from wait cleanly",
                    )),
                };
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(response),
                }
            })
        } else {
            let release = Arc::clone(&self.release_child);
            Box::pin(async move {
                release.notified().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "child finished undisturbed",
                    ))),
                }
            })
        }
    }
}

#[tokio::test]
async fn host_sqlite_e2e_spawn_approval_then_steer_during_waiting_agents() {
    let tmp = TempSqliteDb::new("spawn-approval-steer");
    let store = ObservingSqliteStore::open(tmp.path());

    let mut cfg = RuntimeConfig::new(SessionId::new("sess-appr-steer"));
    cfg.enable_collab_tools = true;
    cfg.require_approval_for_spawn = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .unwrap();

    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();
    let release_child = Arc::new(Notify::new());
    let provider = Arc::new(SteerAndApprovalProvider {
        root_step: AtomicUsize::new(0),
        release_child: Arc::clone(&release_child),
    });

    let mut host_cfg = HostConfig::new(OwnerEpoch(1));
    host_cfg.approval_handler = Some(Arc::new(ChannelApprovalHandler { tx: appr_tx }));

    let host = Host::spawn(runtime, store.clone(), provider, host_cfg);
    let mut events_rx = host.subscribe_events();

    let p1 = CommandId::new("p-root");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "spawn with approval then wait",
    )))
    .await
    .unwrap();

    // 1. Wait for spawn_agent RequestApproval via ApprovalHandler!
    let req = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("timed out waiting for RequestApproval")
        .expect("approval channel open");
    assert_eq!(req.tool_name, "spawn_agent");
    assert_eq!(req.call_id, ToolCallId::new("sp_appr"));

    // Approve spawn_agent -> Host executes CreateThread on SQLite -> child runs -> parent enters WaitingAgents!
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-spawn"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id,
        args_hash: req.args_hash,
        policy_version: req.policy_version,
        decision: ApprovalDecision::Approve,
        reason: Some("approved".to_string()),
    }))
    .await
    .unwrap();

    // Wait until parent enters WaitingAgents (WaitStarted event).
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Ok(ev) = events_rx.recv().await {
            if ev.thread_id == root && matches!(ev.payload, RuntimeEventPayload::WaitStarted { .. })
            {
                return;
            }
        }
    })
    .await
    .expect("timed out waiting for WaitStarted");

    // 2. Steer parent during WaitingAgents!
    host.submit_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-wait"),
        root.clone(),
        "don't wait, respond immediately",
    )))
    .await
    .unwrap();

    let (outcome, _) = wait_for_run_settled(&mut events_rx, &root, &p1).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Verify paired interrupted_by_steer ToolResult with original call_id `wt_steer_orig` in root transcript!
    let root_view = host.inspect_thread(root.clone()).await.unwrap().unwrap();
    let has_paired_steer = root_view.transcript.iter().any(|e| match &e.kind {
        TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool => {
            message.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::ToolResult {
                        call_id,
                        is_error: true,
                        content,
                        ..
                    } if call_id.as_str() == "wt_steer_orig"
                        && content["code"] == "interrupted_by_steer"
                )
            })
        }
        _ => false,
    });
    assert!(
        has_paired_steer,
        "must contain paired interrupted_by_steer tool_result"
    );

    // Child MUST still be Running (not aborted by Steer), then finishes cleanly!
    let child_tid = ThreadId::new("root/child-1");
    assert_eq!(
        host.inspect_thread(child_tid.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Running
    );
    release_child.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Ok(ev) = events_rx.recv().await {
            if ev.thread_id == root
                && matches!(
                    &ev.payload,
                    RuntimeEventPayload::SubagentCompleted { child_thread_id, .. }
                        if child_thread_id == &child_tid
                )
            {
                return;
            }
        }
    })
    .await
    .expect("child should finish cleanly and emit SubagentCompleted");

    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
}

// ---------------------------------------------------------------------------
// Test 4: Host + SqliteStore: PendingCreate queues first Prompt on slow CreateThread
// ---------------------------------------------------------------------------

struct GatedCreateSqliteStore {
    inner: SqliteStore,
    create_entered: std::sync::mpsc::Sender<ThreadId>,
    allow_create_finish: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}

impl Store for GatedCreateSqliteStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &agentkit_runtime_core::CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        self.inner.commit_batch(owner_epoch, batch, extension)
    }

    fn load_checkpoint(
        &self,
    ) -> Result<Option<agentkit_runtime_core::RuntimeSnapshot>, StoreError> {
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
        let _ = self.create_entered.send(thread.thread_id.clone());
        let rx = self.allow_create_finish.lock().expect("lock").take();
        if let Some(rx) = rx {
            let _ = rx.recv();
        }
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

    fn load_commit_extension(
        &self,
        checkpoint_id: CheckpointId,
    ) -> Result<Option<CommitExtension>, StoreError> {
        self.inner.load_commit_extension(checkpoint_id)
    }
}

struct SpawnEmptyDurableProvider {
    root_step: AtomicUsize,
}

impl ModelProvider for SpawnEmptyDurableProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        if op.thread_id == ThreadId::new("root") {
            let step = self.root_step.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                let response = if step == 1 {
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("sp_empty"),
                        name: "spawn_agent".to_string(),
                        arguments: json!({
                            "mode": "fresh",
                            "persistence_mode": "durable"
                        }),
                        extra: BTreeMap::new(),
                    }])
                } else {
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "spawned empty durable child",
                    ))
                };
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(response),
                }
            })
        } else {
            Box::pin(async move {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "queued prompt completed on durable child",
                    ))),
                }
            })
        }
    }
}

#[tokio::test]
async fn host_sqlite_e2e_pending_create_admits_one_prompt_and_runs_after_create_completes() {
    let tmp = TempSqliteDb::new("pending-create-prompt");
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();

    let store = Arc::new(GatedCreateSqliteStore {
        inner: SqliteStore::open(tmp.path()).expect("open sqlite"),
        create_entered: entered_tx,
        allow_create_finish: Mutex::new(Some(release_rx)),
    });

    let mut cfg = RuntimeConfig::new(SessionId::new("sess-pending-create"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut runtime = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .unwrap();

    let provider = Arc::new(SpawnEmptyDurableProvider {
        root_step: AtomicUsize::new(0),
    });
    let host = Host::spawn(
        runtime,
        store.clone(),
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events_rx = host.subscribe_events();

    let p_root = CommandId::new("p-root");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p_root.clone(),
        root.clone(),
        "spawn empty durable child",
    )))
    .await
    .unwrap();

    // Wait until SQLite create_thread is blocked in flight!
    let child_tid = tokio::task::spawn_blocking(move || {
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("create_thread entered")
    })
    .await
    .unwrap();
    assert_eq!(
        host.inspect_thread(child_tid.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::PendingCreate
    );

    // First Prompt during PendingCreate is ADMITTED; second Prompt is rejected with ThreadBusy(PendingCreate)!
    let p_child = CommandId::new("p-child-queued");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p_child.clone(),
        child_tid.clone(),
        "run as soon as created",
    )))
    .await
    .expect("first Prompt on PendingCreate must be admitted");

    let second_err = host
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-child-dup"),
            child_tid.clone(),
            "second must fail",
        )))
        .await
        .unwrap_err();
    assert!(matches!(
        second_err,
        agentkit_runtime_host::HostError::Core(agentkit_runtime_core::CoreError::ThreadBusy {
            status: ThreadStatus::PendingCreate,
            ..
        })
    ));

    // Release SQLite create_thread -> BOTH child queued prompt AND parent run settle cleanly!
    let _ = release_tx.send(());

    let mut root_settled = false;
    let mut child_settled = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        while !(root_settled && child_settled) {
            let ev = events_rx.recv().await.expect("event stream open");
            if let RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. },
            } = ev.payload
            {
                if ev.thread_id == root && ev.command_id.as_ref() == Some(&p_root) {
                    root_settled = true;
                } else if ev.thread_id == child_tid && ev.command_id.as_ref() == Some(&p_child) {
                    child_settled = true;
                }
            }
        }
    })
    .await
    .expect("both root and child runs must settle");

    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    let stored_child = store
        .load_thread(&child_tid)
        .unwrap()
        .expect("durable child persisted in SqliteStore");
    assert_eq!(stored_child.entries.len(), 2); // queued user prompt + assistant reply
}
