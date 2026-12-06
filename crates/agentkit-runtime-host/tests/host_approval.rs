use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    ApprovalDecision, AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, LogicalTime,
    MessageRole, ModelResponse, OperationError, PersistenceMode, PromptCommand,
    RequestApprovalOperation, ResolveApprovalCommand, RunModelOperation, RunOutcome, RunPhase,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload,
    SessionId, ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolCall, ToolCallId, ToolSpec,
    jcs_sha256_value_hex,
};
use agentkit_runtime_host::{
    ApprovalHandler, BoxFuture, Host, HostConfig, ModelExecutionContext, ModelExecutionOutput,
    ModelProvider, ShutdownOutcome, ToolAuthorizationContext, ToolAuthorizer, ToolExecutionContext,
    ToolRunner,
};
use agentkit_runtime_store::{MemoryStore, OwnerEpoch, Store};
use serde_json::{Value, json};
use tokio::sync::{Notify, broadcast, mpsc};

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

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
    closed: Arc<AtomicBool>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        let _ = self.tx.send(op);
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
    }
}

// ---------------------------------------------------------------------------
// Test 1: Full E2E AuthorizeTool -> RequestApproval -> ResolveApproval -> RunTool -> Settled
// ---------------------------------------------------------------------------

struct ShellApprovalModelProvider {
    calls: AtomicUsize,
    step2_messages: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for ShellApprovalModelProvider {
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
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("call_shell_e2e"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "cargo test"}),
                        extra: BTreeMap::new(),
                    }])),
                }
            } else {
                *step2_messages.lock().expect("lock") = op.messages;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "approval e2e settled",
                    ))),
                }
            }
        })
    }
}

struct RequireApprovalAuthorizer {
    timeout_ms: u64,
}

impl ToolAuthorizer for RequireApprovalAuthorizer {
    fn authorize_tool(
        &self,
        op: agentkit_runtime_core::AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        let timeout_ms = self.timeout_ms;
        Box::pin(async move {
            let canonical = json!({
                "cmd": op.raw_arguments["cmd"],
                "sandbox": "/workspace/repo",
            });
            Ok(
                ToolAuthorizationDecision::require_approval(canonical, "pol-e2e-v1")
                    .expect("require_approval")
                    .with_target_scope("shell:/workspace/repo")
                    .with_approval_timeout_ms(timeout_ms)
                    .with_metadata("tier", json!("elevated")),
            )
        })
    }
}

struct RecordingToolRunner {
    executed: Arc<Mutex<Vec<(ToolCallId, Value)>>>,
}

impl ToolRunner for RecordingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let executed = Arc::clone(&self.executed);
        Box::pin(async move {
            executed
                .lock()
                .expect("lock")
                .push((op.call_id, op.canonical_arguments));
            Ok(json!({"exit_code": 0, "stdout": "all green"}))
        })
    }
}

#[tokio::test]
async fn host_e2e_authorize_request_approval_resolve_approve_run_tool_and_durable_settled() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-approval-e2e"));
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.2".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let step2_messages = Arc::new(Mutex::new(Vec::new()));
    let executed = Arc::new(Mutex::new(Vec::new()));

    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();
    let handler_closed = Arc::new(AtomicBool::new(false));

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer { timeout_ms: 60_000 }));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed),
    }));
    host_config.approval_handler = Some(Arc::new(ChannelApprovalHandler {
        tx: appr_tx,
        closed: Arc::clone(&handler_closed),
    }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(ShellApprovalModelProvider {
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

    let prompt_cmd = CommandId::new("p-approval-e2e");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "run cargo test",
    )))
    .await
    .expect("submit prompt");

    // Host delivers frozen RequestApprovalOperation to ApprovalHandler.
    let req = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("timed out waiting for RequestApproval")
        .expect("channel open");
    assert_eq!(req.thread_id, root);
    assert_eq!(req.call_id, ToolCallId::new("call_shell_e2e"));
    assert_eq!(req.schema_version.as_deref(), Some("1.2"));
    assert_eq!(req.policy_version, "pol-e2e-v1");
    assert_eq!(req.target_scope.as_deref(), Some("shell:/workspace/repo"));
    assert_eq!(
        req.args_hash,
        jcs_sha256_value_hex(&req.canonical_arguments).unwrap()
    );

    // ToolRunner MUST NOT have run yet; thread is WaitingApproval and slot is released!
    assert!(executed.lock().expect("lock").is_empty());
    let waiting_view = host.inspect_thread(root.clone()).await.unwrap().unwrap();
    assert_eq!(waiting_view.status, ThreadStatus::WaitingApproval);
    assert_eq!(waiting_view.pending_approvals.len(), 1);
    assert_eq!(host.inspect_graph().await.unwrap().active_main_runs, 0);

    // Human approves exclusively through RuntimeCommand::ResolveApproval!
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("cmd-approve-e2e"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id.clone(),
        args_hash: req.args_hash.clone(),
        policy_version: req.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: Some("approved by operator".to_string()),
    }))
    .await
    .expect("submit resolve approval");

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &prompt_cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Verify ToolRunner ran once with exact frozen canonical args!
    let exec_log = executed.lock().expect("lock").clone();
    assert_eq!(exec_log.len(), 1);
    assert_eq!(exec_log[0].0, ToolCallId::new("call_shell_e2e"));
    assert_eq!(exec_log[0].1, req.canonical_arguments);

    // Graceful shutdown flushes Durable MemoryStore, closes ApprovalHandler, and reports 0 pending approvals!
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert!(report.pending_approvals.is_empty());
    assert!(handler_closed.load(Ordering::SeqCst));

    let stored = store
        .load_thread(&root)
        .expect("load")
        .expect("thread stored");
    // Durable transcript contains 4 messages (User, Assistant, ToolResult, Final Assistant)
    // plus the 3 WAL barrier audit entries (ApprovalRequested, ApprovalResolved, ToolStarted).
    assert_eq!(stored.entries.len(), 7);
    assert!(matches!(
        stored.entries[2].kind,
        agentkit_runtime_core::TranscriptEntryKind::ApprovalRequested { .. }
    ));
    assert!(matches!(
        stored.entries[3].kind,
        agentkit_runtime_core::TranscriptEntryKind::ApprovalResolved {
            outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Approved,
            ..
        }
    ));
    assert!(matches!(
        stored.entries[4].kind,
        agentkit_runtime_core::TranscriptEntryKind::ToolStarted {
            read_only: false,
            ..
        }
    ));
}

// ---------------------------------------------------------------------------
// Test 2: Headless fail-closed when Host has no ApprovalHandler configured
// ---------------------------------------------------------------------------

#[tokio::test]
async fn host_headless_mode_fails_closed_when_no_approval_handler_is_configured() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-headless-fail-closed"));
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let step2_messages = Arc::new(Mutex::new(Vec::new()));
    let executed = Arc::new(Mutex::new(Vec::new()));

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer { timeout_ms: 60_000 }));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed),
    }));
    // Deliberately `approval_handler: None` (headless mode)!
    assert!(host_config.approval_handler.is_none());

    let host = Host::spawn(
        runtime,
        store,
        Arc::new(ShellApprovalModelProvider {
            calls: AtomicUsize::new(0),
            step2_messages: Arc::clone(&step2_messages),
        }),
        host_config,
    );
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-headless");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "run shell headless",
    )))
    .await
    .expect("submit");

    // Must fail closed immediately (NOT hang for 60_000ms) and settle with approval_denied!
    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert!(
        executed.lock().expect("lock").is_empty(),
        "ToolRunner MUST NEVER execute in headless fail-closed mode"
    );

    let msgs = step2_messages.lock().expect("lock").clone();
    let tool_msg = msgs.iter().find(|m| m.role == MessageRole::Tool).unwrap();
    match &tool_msg.content[0] {
        ContentBlock::ToolResult {
            content,
            is_error,
            extra,
            ..
        } => {
            assert!(*is_error);
            assert_eq!(content["code"], "approval_denied");
            assert_eq!(extra.get("side_effect_status"), Some(&json!("none")));
        }
        other => panic!("expected ToolResult, got {other:?}"),
    }

    let report = host.shutdown().await.expect("shutdown");
    assert!(report.pending_approvals.is_empty());
}

// ---------------------------------------------------------------------------
// Test 3: Panicking ApprovalHandler isolates panic and fails closed
// ---------------------------------------------------------------------------

struct PanickingApprovalHandler;

impl ApprovalHandler for PanickingApprovalHandler {
    fn on_approval_requested(&self, _op: RequestApprovalOperation) {
        panic!("simulated approval UI crash");
    }
}

#[tokio::test]
async fn host_panicking_approval_handler_isolates_panic_and_fails_closed() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-approval-handler-panic"));
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let step2_messages = Arc::new(Mutex::new(Vec::new()));
    let executed = Arc::new(Mutex::new(Vec::new()));

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer { timeout_ms: 60_000 }));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed),
    }));
    host_config.approval_handler = Some(Arc::new(PanickingApprovalHandler));

    let host = Host::spawn(
        runtime,
        store,
        Arc::new(ShellApprovalModelProvider {
            calls: AtomicUsize::new(0),
            step2_messages: Arc::clone(&step2_messages),
        }),
        host_config,
    );
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-panic-handler");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "trigger handler panic",
    )))
    .await
    .expect("submit");

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert!(executed.lock().expect("lock").is_empty());

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.pending_approvals.is_empty());
}

// ---------------------------------------------------------------------------
// Test 4: ShutdownReport::pending_approvals accuracy with multi-approval shared batch
// ---------------------------------------------------------------------------

struct DualApprovalModelProvider;

impl ModelProvider for DualApprovalModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(assistant_tool_calls(vec![
                    ToolCall {
                        call_id: ToolCallId::new("shared_a"),
                        name: "fetch_doc".to_string(),
                        arguments: json!({"cmd": "a"}),
                        extra: BTreeMap::new(),
                    },
                    ToolCall {
                        call_id: ToolCallId::new("shared_b"),
                        name: "fetch_doc".to_string(),
                        arguments: json!({"cmd": "b"}),
                        extra: BTreeMap::new(),
                    },
                ])),
            }
        })
    }
}

#[tokio::test]
async fn host_shutdown_report_reports_only_unresolved_pending_approvals_with_full_frozen_fields() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-shutdown-approvals"));
    rt_config.tools = vec![ToolSpec {
        name: "fetch_doc".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer { timeout_ms: 60_000 }));
    host_config.approval_handler = Some(Arc::new(ChannelApprovalHandler {
        tx: appr_tx,
        closed: Arc::new(AtomicBool::new(false)),
    }));

    let host = Host::spawn(
        runtime,
        store,
        Arc::new(DualApprovalModelProvider),
        host_config,
    );
    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach");

    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-dual"),
        root.clone(),
        "fetch two docs",
    )))
    .await
    .expect("submit");

    // Receive BOTH parallel approval requests.
    let req1 = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("req1 timeout")
        .expect("req1");
    let req2 = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("req2 timeout")
        .expect("req2");

    // Deny req1 while leaving req2 pending!
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("deny-1"),
        thread_id: root.clone(),
        runtime_incarnation: req1.runtime_incarnation,
        operation_id: req1.operation_id,
        call_id: req1.call_id.clone(),
        args_hash: req1.args_hash.clone(),
        policy_version: req1.policy_version.clone(),
        decision: ApprovalDecision::Deny,
        reason: Some("nope".to_string()),
    }))
    .await
    .expect("deny req1");

    // Graceful shutdown while req2 is still pending -> ShutdownReport MUST list ONLY req2!
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert_eq!(report.pending_approvals.len(), 1);
    let pa = &report.pending_approvals[0];
    assert_eq!(pa.thread_id, root);
    assert_eq!(pa.operation_id, Some(req2.operation_id));
    assert_eq!(pa.run_id, Some(req2.run_id));
    assert_eq!(pa.call_id, Some(req2.call_id));
    assert_eq!(pa.tool_name.as_deref(), Some("fetch_doc"));
    assert_eq!(pa.args_hash.as_deref(), Some(req2.args_hash.as_str()));
    assert_eq!(
        pa.policy_version.as_deref(),
        Some(req2.policy_version.as_str())
    );
    assert_eq!(pa.approval_deadline, Some(req2.approval_deadline));
}

// ---------------------------------------------------------------------------
// Test 5: Host E2E slot queueing (AwaitingSlot) & next_wakeup approval expiration
// ---------------------------------------------------------------------------

struct SlotAndExpiryModelProvider {
    thread_b_started: Arc<Notify>,
    release_thread_b: Arc<Notify>,
    thread_a_calls: AtomicUsize,
    thread_c_calls: AtomicUsize,
    thread_c_step2: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for SlotAndExpiryModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let tid = op.thread_id.as_str().to_string();
        let b_started = Arc::clone(&self.thread_b_started);
        let release_b = Arc::clone(&self.release_thread_b);
        let c_step2 = Arc::clone(&self.thread_c_step2);
        let a_call = if tid == "a" {
            self.thread_a_calls.fetch_add(1, Ordering::SeqCst) + 1
        } else {
            0
        };
        let c_call = if tid == "c" {
            self.thread_c_calls.fetch_add(1, Ordering::SeqCst) + 1
        } else {
            0
        };
        Box::pin(async move {
            match tid.as_str() {
                "a" if a_call == 1 => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("call_a"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "echo a"}),
                        extra: BTreeMap::new(),
                    }])),
                },
                "a" => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "a settled after awaiting slot",
                    ))),
                },
                "b" => {
                    b_started.notify_one();
                    release_b.notified().await;
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "b settled",
                        ))),
                    }
                }
                "c" if c_call == 1 => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("call_c_expire"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "echo c"}),
                        extra: BTreeMap::new(),
                    }])),
                },
                _ => {
                    *c_step2.lock().expect("lock") = op.messages;
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "c recovered from approval expiration",
                        ))),
                    }
                }
            }
        })
    }
}

#[tokio::test]
async fn host_e2e_slot_queueing_on_approve_and_next_wakeup_approval_deadline_expiration() {
    tokio::time::pause();

    let mut rt_config = RuntimeConfig::new(SessionId::new("host-slot-and-expiry"));
    rt_config.max_active_main_runs = 1;
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());

    let b_started = Arc::new(Notify::new());
    let release_b = Arc::new(Notify::new());
    let c_step2 = Arc::new(Mutex::new(Vec::new()));
    let executed = Arc::new(Mutex::new(Vec::new()));
    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer { timeout_ms: 500 }));
    host_config.tool_runner = Some(Arc::new(RecordingToolRunner {
        executed: Arc::clone(&executed),
    }));
    host_config.approval_handler = Some(Arc::new(ChannelApprovalHandler {
        tx: appr_tx,
        closed: Arc::new(AtomicBool::new(false)),
    }));

    let host = Host::spawn(
        runtime,
        store,
        Arc::new(SlotAndExpiryModelProvider {
            thread_b_started: Arc::clone(&b_started),
            release_thread_b: Arc::clone(&release_b),
            thread_a_calls: AtomicUsize::new(0),
            thread_c_calls: AtomicUsize::new(0),
            thread_c_step2: Arc::clone(&c_step2),
        }),
        host_config,
    );
    let mut events = host.subscribe_events();

    let ta = ThreadId::new("a");
    let tb = ThreadId::new("b");
    let tc = ThreadId::new("c");
    for tid in [&ta, &tb, &tc] {
        host.attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");
    }

    // Part A: Thread A enters WaitingApproval -> releases sole slot -> Thread B fills slot ->
    // Thread A approves -> enters Running(AwaitingSlot) -> Thread B finishes -> Thread A runs tool & settles!
    let cmd_a = CommandId::new("pa");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_a.clone(),
        ta.clone(),
        "a",
    )))
    .await
    .expect("pa");
    let req_a = appr_rx.recv().await.expect("req_a");
    assert_eq!(req_a.thread_id, ta);

    let cmd_b = CommandId::new("pb");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_b.clone(),
        tb.clone(),
        "b",
    )))
    .await
    .expect("pb");
    b_started.notified().await;

    // Approve A while B holds the sole main slot!
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-a"),
        thread_id: ta.clone(),
        runtime_incarnation: req_a.runtime_incarnation,
        operation_id: req_a.operation_id,
        call_id: req_a.call_id.clone(),
        args_hash: req_a.args_hash.clone(),
        policy_version: req_a.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .await
    .expect("approve a while slot full");

    let view_a = host.inspect_thread(ta.clone()).await.unwrap().unwrap();
    assert_eq!(view_a.status, ThreadStatus::Running);
    assert_eq!(view_a.run_phase, Some(RunPhase::AwaitingSlot));
    assert!(executed.lock().expect("lock").is_empty());

    // Release B -> B settles -> A automatically acquires slot, executes RunTool, and settles!
    release_b.notify_one();
    let (out_b, _) = wait_for_run_settled(&mut events, &tb, &cmd_b).await;
    assert!(matches!(out_b, RunOutcome::Settled { .. }));
    let (out_a, _) = wait_for_run_settled(&mut events, &ta, &cmd_a).await;
    assert!(matches!(out_a, RunOutcome::Settled { .. }));
    assert_eq!(executed.lock().expect("lock").len(), 1);

    // Part B: Thread C enters WaitingApproval with 500ms deadline; virtual clock advances ->
    // Host's next_wakeup timer automatically fires expiration and settles C without executing tool!
    let cmd_c = CommandId::new("pc");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_c.clone(),
        tc.clone(),
        "c",
    )))
    .await
    .expect("pc");
    let req_c = appr_rx.recv().await.expect("req_c");
    assert_eq!(req_c.thread_id, tc);

    tokio::time::advance(Duration::from_millis(500)).await;
    let (out_c, _) = wait_for_run_settled(&mut events, &tc, &cmd_c).await;
    assert!(matches!(out_c, RunOutcome::Settled { .. }));
    // Still only 1 tool execution total (A's, never C's)!
    assert_eq!(executed.lock().expect("lock").len(), 1);

    let c_msgs = c_step2.lock().expect("lock").clone();
    let c_tool = c_msgs.iter().find(|m| m.role == MessageRole::Tool).unwrap();
    match &c_tool.content[0] {
        ContentBlock::ToolResult {
            content, is_error, ..
        } => {
            assert!(*is_error);
            assert_eq!(content["code"], "approval_expired");
        }
        other => panic!("expected ToolResult, got {other:?}"),
    }

    host.shutdown().await.expect("shutdown");
}
