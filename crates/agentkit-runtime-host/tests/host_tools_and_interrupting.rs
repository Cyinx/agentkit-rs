use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, AuthorizeToolOperation, CanonicalMessage, CommandId,
    ContentBlock, LogicalTime, MessageRole, ModelResponse, OperationError, OperationKind,
    PersistenceMode, PromptCommand, RunModelOperation, RunOutcome, RunToolOperation, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload, SessionId, SideEffectStatus,
    ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolCall, ToolCallId, ToolFailureKind,
    ToolSpec,
};
use agentkit_runtime_host::{
    BoxFuture, CancelAck, Host, HostConfig, ModelExecutionContext, ModelExecutionOutput,
    ModelProvider, ShutdownOutcome, ToolAuthorizationContext, ToolAuthorizer, ToolExecutionContext,
    ToolRunner,
};
use agentkit_runtime_store::{MemoryStore, OwnerEpoch, Store};
use serde_json::{Value, json};
use tokio::sync::{Notify, broadcast};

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

// ---------------------------------------------------------------------------
// Test 1: Shared multi-tool batch + AuthorizeTool rewrite/deny + out-of-order + Durable MemoryStore
// ---------------------------------------------------------------------------

struct SharedBatchModelProvider {
    calls: AtomicUsize,
    second_step_messages: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for SharedBatchModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let second_step_messages = Arc::clone(&self.second_step_messages);
        Box::pin(async move {
            if call_num == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new("c0_denied"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "./secret.env"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("c1_slow"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "./slow.rs"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("c2_fast"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "./fast.rs"}),
                            extra: BTreeMap::new(),
                        },
                    ])),
                }
            } else {
                *second_step_messages.lock().expect("lock") = op.messages;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "all shared tools processed",
                    ))),
                }
            }
        })
    }
}

struct RewriteAndDenyAuthorizer;

impl ToolAuthorizer for RewriteAndDenyAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            let path = op.raw_arguments["path"].as_str().unwrap_or("");
            if path.contains("secret") {
                Ok(
                    ToolAuthorizationDecision::deny("secret file blocked by hook")
                        .with_code("hook_denied")
                        .with_policy_version("pol-v1"),
                )
            } else {
                let rewritten = json!({
                    "path": format!("/sandbox/{}", path.trim_start_matches("./")),
                    "canonical": true,
                });
                Ok(ToolAuthorizationDecision::allow(rewritten)
                    .expect("jcs allow")
                    .with_target_scope("workspace:/sandbox")
                    .with_policy_version("pol-v1"))
            }
        })
    }
}

struct OutOfOrderSharedToolRunner {
    fast_finished: Arc<Notify>,
    executed_calls: Arc<Mutex<Vec<(ToolCallId, Value)>>>,
}

impl ToolRunner for OutOfOrderSharedToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let fast_finished = Arc::clone(&self.fast_finished);
        let executed = Arc::clone(&self.executed_calls);
        Box::pin(async move {
            executed
                .lock()
                .expect("lock")
                .push((op.call_id.clone(), op.canonical_arguments.clone()));
            if op.call_id == ToolCallId::new("c1_slow") {
                // Wait until c2_fast finishes to force deterministic out-of-order completion.
                fast_finished.notified().await;
                Ok(json!({"file": op.canonical_arguments["path"], "order": "slow"}))
            } else if op.call_id == ToolCallId::new("c2_fast") {
                let result = Ok(json!({"file": op.canonical_arguments["path"], "order": "fast"}));
                fast_finished.notify_one();
                result
            } else {
                panic!("denied tool {} must NEVER execute!", op.call_id);
            }
        })
    }
}

#[tokio::test]
async fn host_e2e_shared_tool_batch_with_authorize_rewrite_deny_out_of_order_and_durable_persist() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-shared-tools"));
    rt_config.tools = vec![ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());

    let second_step_messages = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(SharedBatchModelProvider {
        calls: AtomicUsize::new(0),
        second_step_messages: Arc::clone(&second_step_messages),
    });
    let executed_calls = Arc::new(Mutex::new(Vec::new()));
    let runner = Arc::new(OutOfOrderSharedToolRunner {
        fast_finished: Arc::new(Notify::new()),
        executed_calls: Arc::clone(&executed_calls),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 4;
    host_config.tool_authorizer = Some(Arc::new(RewriteAndDenyAuthorizer));
    host_config.tool_runner = Some(runner);

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        model,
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

    let cmd = CommandId::new("p-shared-e2e");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "read three files concurrently",
    )))
    .await
    .expect("submit");

    let (outcome, observed_events) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Verify denied tool NEVER reached ToolRunner, and allowed tools received rewritten canonical args!
    let exec_log = executed_calls.lock().expect("lock").clone();
    assert_eq!(exec_log.len(), 2);
    assert!(
        !exec_log
            .iter()
            .any(|(cid, _)| cid == &ToolCallId::new("c0_denied"))
    );
    for (cid, args) in &exec_log {
        assert_eq!(args["canonical"], json!(true));
        if cid == &ToolCallId::new("c1_slow") {
            assert_eq!(args["path"], "/sandbox/slow.rs");
        } else if cid == &ToolCallId::new("c2_fast") {
            assert_eq!(args["path"], "/sandbox/fast.rs");
        }
    }

    // Verify completion events carry call_index and c2_fast completed BEFORE c1_slow!
    let completion_indices: Vec<usize> = observed_events
        .iter()
        .filter_map(|ev| match ev.payload {
            RuntimeEventPayload::ToolCallCompleted { call_index, .. } => Some(call_index),
            _ => None,
        })
        .collect();
    let pos_fast = completion_indices
        .iter()
        .position(|&idx| idx == 2)
        .expect("call_index 2 completed");
    let pos_slow = completion_indices
        .iter()
        .position(|&idx| idx == 1)
        .expect("call_index 1 completed");
    assert!(
        pos_fast < pos_slow,
        "expected out-of-order completion (call_index 2 before 1), got {completion_indices:?}"
    );

    // Verify step 2 RunModel received all 3 ToolResults in STRICT assistant call order [c0, c1, c2]!
    let step2_msgs = second_step_messages.lock().expect("lock").clone();
    let tool_ids: Vec<ToolCallId> = step2_msgs
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .map(|m| match &m.content[0] {
            ContentBlock::ToolResult { call_id, .. } => call_id.clone(),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect();
    assert_eq!(
        tool_ids,
        vec![
            ToolCallId::new("c0_denied"),
            ToolCallId::new("c1_slow"),
            ToolCallId::new("c2_fast"),
        ]
    );

    // Graceful shutdown flushes final Durable CommitBatch and reports Clean!
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    let stored = store
        .load_thread(&root)
        .expect("load")
        .expect("thread stored");
    // User + Assistant + 3 ToolResults + Final Assistant = 6 entries!
    assert_eq!(stored.entries.len(), 6);
}

// ---------------------------------------------------------------------------
// Test 2: RunInterruptingTool (error returns to model; clean completion -> WaitingInput -> resume)
// ---------------------------------------------------------------------------

struct AskUserModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for AskUserModelProvider {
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
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("ask_bad"),
                        name: "ask_user".to_string(),
                        arguments: json!({"question": ""}),
                        extra: BTreeMap::new(),
                    }])),
                },
                2 => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("ask_good"),
                        name: "ask_user".to_string(),
                        arguments: json!({"question": "Which environment?"}),
                        extra: BTreeMap::new(),
                    }])),
                },
                _ => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "Deploying to staging now.",
                    ))),
                },
            }
        })
    }
}

struct AllowAllAuthorizer;

impl ToolAuthorizer for AllowAllAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move { Ok(ToolAuthorizationDecision::allow(op.raw_arguments).unwrap()) })
    }
}

struct AskUserToolRunner;

impl ToolRunner for AskUserToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            let q = op.canonical_arguments["question"].as_str().unwrap_or("");
            if q.trim().is_empty() {
                Err(OperationError::tool(
                    ToolFailureKind::MalformedArguments,
                    "question must be non-empty",
                    SideEffectStatus::None,
                ))
            } else {
                Ok(json!({"asked": q}))
            }
        })
    }
}

#[tokio::test]
async fn host_e2e_run_interrupting_tool_error_returns_to_model_and_success_enters_waiting_input() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-ask-user"));
    rt_config.tools = vec![ToolSpec {
        name: "ask_user".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: true,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");
    let store = Arc::new(MemoryStore::new());
    let model = Arc::new(AskUserModelProvider {
        calls: AtomicUsize::new(0),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(AllowAllAuthorizer));
    host_config.tool_runner = Some(Arc::new(AskUserToolRunner));
    let host = Host::spawn(runtime, store, model.clone(), host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    // Run 1: ask_user errors once (returns to model!), then succeeds -> InputRequired -> WaitingInput!
    let cmd1 = CommandId::new("p-ask-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "deploy app",
    )))
    .await
    .expect("submit 1");

    let (outcome1, _) = wait_for_run_settled(&mut events, &root, &cmd1).await;
    assert!(matches!(
        outcome1,
        RunOutcome::InputRequired {
            final_entry_id: Some(_)
        }
    ));
    assert_eq!(
        model.calls.load(Ordering::SeqCst),
        2,
        "RunInterruptingTool must NOT invoke a 3rd model step after clean completion"
    );

    let waiting_view = host.inspect_thread(root.clone()).await.unwrap().unwrap();
    assert_eq!(waiting_view.status, ThreadStatus::WaitingInput);

    // Run 2: User replies with fresh Prompt -> resumes cleanly and settles!
    let cmd2 = CommandId::new("p-ask-2");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd2.clone(),
        root.clone(),
        "staging",
    )))
    .await
    .expect("submit 2 from WaitingInput");

    let (outcome2, _) = wait_for_run_settled(&mut events, &root, &cmd2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));
    assert_eq!(model.calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        host.inspect_thread(root).await.unwrap().unwrap().status,
        ThreadStatus::Idle
    );

    host.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Test 3: Panic isolation in ToolAuthorizer & ToolRunner without permit leak
// ---------------------------------------------------------------------------

struct PanicBatchModelProvider {
    calls: AtomicUsize,
    step2_msgs: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for PanicBatchModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let step2_msgs = Arc::clone(&self.step2_msgs);
        Box::pin(async move {
            if call == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![
                        ToolCall {
                            call_id: ToolCallId::new("auth_panic"),
                            name: "shell".to_string(),
                            arguments: json!({"cmd": "auth-boom"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("tool_panic"),
                            name: "shell".to_string(),
                            arguments: json!({"cmd": "tool-boom"}),
                            extra: BTreeMap::new(),
                        },
                        ToolCall {
                            call_id: ToolCallId::new("tool_ok"),
                            name: "shell".to_string(),
                            arguments: json!({"cmd": "echo hi"}),
                            extra: BTreeMap::new(),
                        },
                    ])),
                }
            } else {
                *step2_msgs.lock().expect("lock") = op.messages;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "recovered from tool panics",
                    ))),
                }
            }
        })
    }
}

struct PanickingAuthorizer;

impl ToolAuthorizer for PanickingAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            if op.call_id == ToolCallId::new("auth_panic") {
                panic!("simulated authorizer panic");
            }
            Ok(ToolAuthorizationDecision::allow(op.raw_arguments).unwrap())
        })
    }
}

struct PanickingToolRunner;

impl ToolRunner for PanickingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            if op.call_id == ToolCallId::new("tool_panic") {
                panic!("simulated tool runner panic");
            }
            Ok(json!({"stdout": "hi"}))
        })
    }
}

#[tokio::test]
async fn host_e2e_tool_authorizer_and_runner_panics_isolate_cleanly_without_permit_leak() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-tool-panic"));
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
    let step2_msgs = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(PanicBatchModelProvider {
        calls: AtomicUsize::new(0),
        step2_msgs: Arc::clone(&step2_msgs),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 1; // Tight cap proves zero permit leak after panics!
    host_config.tool_authorizer = Some(Arc::new(PanickingAuthorizer));
    host_config.tool_runner = Some(Arc::new(PanickingToolRunner));

    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-panic-batch");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "run 3 commands",
    )))
    .await
    .expect("submit");

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    let msgs = step2_msgs.lock().expect("lock").clone();
    let tool_results: Vec<_> = msgs
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .map(|m| match &m.content[0] {
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => (
                call_id.0.clone(),
                *is_error,
                content["code"].as_str().map(str::to_string),
                extra
                    .get("side_effect_status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            ),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect();

    assert_eq!(
        tool_results,
        vec![
            (
                "auth_panic".to_string(),
                true,
                Some("worker_panic".to_string()),
                "none".to_string()
            ),
            (
                "tool_panic".to_string(),
                true,
                Some("worker_panic".to_string()),
                "unknown".to_string()
            ),
            ("tool_ok".to_string(), false, None, "committed".to_string()),
        ]
    );

    host.shutdown().await.expect("shutdown");
}

// ---------------------------------------------------------------------------
// Test 4: Abort during hung RunTool tracks CancelAck + InDoubtWorker and unblocks next Prompt
// ---------------------------------------------------------------------------

struct HungToolModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for HungToolModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Box::pin(async move {
            if call == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("hung_call"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "sleep 999"}),
                        extra: BTreeMap::new(),
                    }])),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "fresh prompt settled while old tool still hung",
                    ))),
                }
            }
        })
    }
}

struct HungToolRunner {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

impl ToolRunner for HungToolRunner {
    fn run_tool(
        &self,
        _op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let started = Arc::clone(&self.started);
        let release = Arc::clone(&self.release);
        Box::pin(async move {
            started.notify_one();
            // Deliberately ignore cancel signal until released by test!
            release.notified().await;
            Ok(json!({"late": true}))
        })
    }
}

#[tokio::test]
async fn host_e2e_abort_during_hung_run_tool_tracks_in_doubt_worker_and_admits_next_prompt() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-hung-tool"));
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
    let model = Arc::new(HungToolModelProvider {
        calls: AtomicUsize::new(0),
    });

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let runner = Arc::new(HungToolRunner {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.max_concurrent_workers = 4;
    host_config.tool_authorizer = Some(Arc::new(AllowAllAuthorizer));
    host_config.tool_runner = Some(runner);

    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd1 = CommandId::new("p-hung-1");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "run slow command",
    )))
    .await
    .expect("submit 1");

    // Wait until hung RunTool has physically started.
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .expect("tool should start");

    // Abort immediately unbinds the run without waiting for hung tool!
    host.submit_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-hung-tool"),
        thread_id: root.clone(),
        reason: Some("user aborted hung tool".to_string()),
    }))
    .await
    .expect("submit abort");

    let (outcome1, _) = wait_for_run_settled(&mut events, &root, &cmd1).await;
    assert!(matches!(
        outcome1,
        RunOutcome::Aborted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        }
    ));

    // Verify Host tracks hung RunTool as InDoubtWorker with CancelAck::Requested!
    let in_doubt = host.in_doubt_workers().await.expect("in_doubt");
    assert_eq!(in_doubt.len(), 1);
    assert_eq!(in_doubt[0].operation_kind, OperationKind::RunTool);
    assert_eq!(in_doubt[0].cancel_ack, Some(CancelAck::Requested));
    assert_eq!(in_doubt[0].side_effect_status, SideEffectStatus::Unknown);

    // A fresh Prompt settles immediately while the old tool is STILL hung!
    let cmd2 = CommandId::new("p-fresh-2");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd2.clone(),
        root.clone(),
        "do something else",
    )))
    .await
    .expect("submit 2");
    let (outcome2, _) = wait_for_run_settled(&mut events, &root, &cmd2).await;
    assert!(matches!(outcome2, RunOutcome::Settled { .. }));

    // Release the hung worker and verify in-doubt clears cleanly.
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if host.in_doubt_workers().await.unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("in_doubt worker should drain after physical exit");

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
}

// ---------------------------------------------------------------------------
// Test 5: Missing ToolAuthorizer fails closed without hanging or calling ToolRunner
// ---------------------------------------------------------------------------

struct FailClosedModelProvider {
    calls: AtomicUsize,
    step2_msgs: Arc<Mutex<Vec<CanonicalMessage>>>,
}

impl ModelProvider for FailClosedModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let step2_msgs = Arc::clone(&self.step2_msgs);
        Box::pin(async move {
            if call == 1 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("unauth_call"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "ls"}),
                        extra: BTreeMap::new(),
                    }])),
                }
            } else {
                *step2_msgs.lock().expect("lock") = op.messages;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "acknowledged fail-closed denial",
                    ))),
                }
            }
        })
    }
}

struct PanicIfCalledToolRunner;

impl ToolRunner for PanicIfCalledToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            panic!(
                "tool runner must NEVER be invoked when tool_authorizer is None (called for {})",
                op.call_id
            );
        })
    }
}

#[tokio::test]
async fn host_fails_closed_when_no_tool_authorizer_is_configured() {
    let mut rt_config = RuntimeConfig::new(SessionId::new("host-fail-closed"));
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
    let step2_msgs = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(FailClosedModelProvider {
        calls: AtomicUsize::new(0),
        step2_msgs: Arc::clone(&step2_msgs),
    });

    let mut host_config = HostConfig::new(OwnerEpoch(1));
    assert!(host_config.tool_authorizer.is_none());
    host_config.tool_runner = Some(Arc::new(PanicIfCalledToolRunner));

    let host = Host::spawn(runtime, store, model, host_config);
    let mut events = host.subscribe_events();

    let root = ThreadId::new("root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach");

    let cmd = CommandId::new("p-fail-closed");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "run shell without authorizer",
    )))
    .await
    .expect("submit");

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    let msgs = step2_msgs.lock().expect("lock").clone();
    let tool_msg = msgs
        .iter()
        .find(|m| m.role == MessageRole::Tool)
        .expect("paired tool result");
    match &tool_msg.content[0] {
        ContentBlock::ToolResult {
            call_id,
            content,
            is_error,
            extra,
        } => {
            assert_eq!(call_id, &ToolCallId::new("unauth_call"));
            assert!(*is_error);
            assert_eq!(content["code"], "no_tool_authorizer");
            assert_eq!(extra.get("side_effect_status"), Some(&json!("none")));
        }
        other => panic!("expected ToolResult, got {other:?}"),
    }

    host.shutdown().await.expect("shutdown");
}
