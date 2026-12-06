use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, CompactionPolicy, LogicalTime, MessageRole,
    ModelResponse, ModelRetryPolicy, OperationError, PersistenceMode, PromptCommand,
    RunModelOperation, RunOutcome, RunToolOperation, Runtime, RuntimeConfig, SessionId,
    SystemPrompt, ThreadId, ThreadStatus, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    jcs_canonicalize_value, jcs_sha256_value_hex,
};
use agentkit_runtime_host::{
    AllowAllAuthorizer, BoxFuture, Host, HostConfig, HostError, ModelExecutionContext,
    ModelExecutionOutput, ModelProvider, ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{MemoryStore, OwnerEpoch};
use serde_json::{Value, json};
use tokio::sync::Notify;

struct ImmediateModelProvider;

impl ModelProvider for ImmediateModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async move {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    format!("ok step {}", op.step_id.0),
                ))),
            }
        })
    }
}

struct SingleToolThenAnswerModel {
    tool_name: String,
    raw_args: Value,
    turns: AtomicUsize,
}

impl ModelProvider for SingleToolThenAnswerModel {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let turn = self.turns.fetch_add(1, Ordering::SeqCst);
        let tool_name = self.tool_name.clone();
        let raw_args = self.raw_args.clone();
        Box::pin(async move {
            if turn == 0 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage::text(MessageRole::Assistant, "calling tool"),
                        tool_calls: vec![ToolCall {
                            call_id: ToolCallId::new("call-dx-1"),
                            name: tool_name,
                            arguments: raw_args,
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
                        "done after tool",
                    ))),
                }
            }
        })
    }
}

struct RecordingToolRunner {
    recorded: Arc<std::sync::Mutex<Vec<(Value, String)>>>,
}

impl ToolRunner for RecordingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let recorded = Arc::clone(&self.recorded);
        Box::pin(async move {
            recorded
                .lock()
                .expect("lock recorded")
                .push((op.canonical_arguments.clone(), op.args_hash.clone()));
            Ok(json!({ "ok": true, "args_hash": op.args_hash }))
        })
    }
}

struct BlockingModelProvider {
    started: Arc<Notify>,
    honor_cancel: bool,
}

impl ModelProvider for BlockingModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let started = Arc::clone(&self.started);
        let honor_cancel = self.honor_cancel;
        Box::pin(async move {
            started.notify_one();
            if honor_cancel {
                ctx.cancel.cancelled().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Err(OperationError::cancelled(
                        "cancelled by host",
                        agentkit_runtime_core::SideEffectStatus::None,
                    )),
                }
            } else {
                std::future::pending::<ModelExecutionOutput>().await
            }
        })
    }

    fn supports_cancel(&self) -> bool {
        self.honor_cancel
    }
}

#[tokio::test]
async fn allow_all_authorizer_canonicalizes_jcs_args_and_runs_tool() {
    let raw_args: Value =
        serde_json::from_str(r#"{"z":true,"b":[{"y":2,"x":1}],"a":-0.0}"#).expect("parse raw");
    let expected_canonical = jcs_canonicalize_value(&raw_args).expect("jcs");
    let expected_hash = jcs_sha256_value_hex(&raw_args).expect("hash");

    let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
    let rt_config = RuntimeConfig::new(SessionId::new("dx-allow-all")).with_tool(ToolSpec {
        name: "inspect".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    });
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");

    let host_config = HostConfig::default()
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer))
        .with_tool_runner(Arc::new(RecordingToolRunner {
            recorded: Arc::clone(&recorded),
        }));

    let handle = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        Arc::new(SingleToolThenAnswerModel {
            tool_name: "inspect".to_string(),
            raw_args,
            turns: AtomicUsize::new(0),
        }),
        host_config,
    );

    let tid = ThreadId::new("root");
    handle
        .attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

    let outcome = handle
        .prompt_and_wait(PromptCommand::text(
            CommandId::new("cmd-allow-all"),
            tid,
            "run inspect",
        ))
        .await
        .expect("prompt_and_wait");
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    {
        let seen = recorded.lock().expect("lock recorded");
        assert_eq!(seen.len(), 1);
        assert_eq!(
            jcs_canonicalize_value(&seen[0].0).expect("canonical"),
            expected_canonical
        );
        assert_eq!(seen[0].1, expected_hash);
    }

    handle.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn prompt_and_wait_handles_immediate_settle_repeatedly_with_zero_race() {
    let runtime = Runtime::new(RuntimeConfig::default(), LogicalTime::from_millis(0)).expect("rt");
    let handle = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        Arc::new(ImmediateModelProvider),
        HostConfig::new(OwnerEpoch::INITIAL),
    );

    let tid = ThreadId::new("root");
    handle
        .attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

    for i in 0..10 {
        let outcome = handle
            .prompt_and_wait(PromptCommand::text(
                CommandId::new(format!("p-{i}")),
                tid.clone(),
                format!("hello {i}"),
            ))
            .await
            .expect("prompt_and_wait");
        assert!(
            matches!(
                outcome,
                RunOutcome::Settled {
                    final_entry_id: Some(_)
                }
            ),
            "iteration {i}: expected Settled, got {outcome:?}"
        );
    }

    handle.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn prompt_and_wait_returns_input_required_for_interrupting_tool() {
    let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
    let rt_config = RuntimeConfig::new(SessionId::new("dx-input-required")).with_tool(ToolSpec {
        name: "ask_user".to_string(),
        read_only: true,
        sequential: true,
        interrupts_run: true,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    });
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");

    let host_config = HostConfig::new(OwnerEpoch::INITIAL)
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer))
        .with_tool_runner(Arc::new(RecordingToolRunner {
            recorded: Arc::clone(&recorded),
        }));

    let handle = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        Arc::new(SingleToolThenAnswerModel {
            tool_name: "ask_user".to_string(),
            raw_args: json!({"question": "Proceed?"}),
            turns: AtomicUsize::new(0),
        }),
        host_config,
    );

    let tid = ThreadId::new("root");
    handle
        .attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

    let outcome = handle
        .prompt_and_wait(PromptCommand::text(
            CommandId::new("cmd-ask"),
            tid.clone(),
            "ask me",
        ))
        .await
        .expect("prompt_and_wait");
    assert!(
        matches!(outcome, RunOutcome::InputRequired { .. }),
        "expected InputRequired, got {outcome:?}"
    );

    let view = handle
        .inspect_thread(tid)
        .await
        .expect("inspect")
        .expect("thread");
    assert_eq!(view.status, ThreadStatus::WaitingInput);

    handle.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn prompt_and_wait_returns_host_stopped_when_host_forces_shutdown_while_waiting() {
    let started = Arc::new(Notify::new());
    let runtime = Runtime::new(RuntimeConfig::default(), LogicalTime::from_millis(0)).expect("rt");
    let handle = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        Arc::new(BlockingModelProvider {
            started: Arc::clone(&started),
            honor_cancel: false,
        }),
        HostConfig::new(OwnerEpoch::INITIAL),
    );

    let tid = ThreadId::new("root");
    handle
        .attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

    let wait_handle = handle.clone();
    let waiter = tokio::spawn(async move {
        wait_handle
            .prompt_and_wait(PromptCommand::text(
                CommandId::new("cmd-stuck"),
                tid,
                "hang forever",
            ))
            .await
    });

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("model started");

    handle.shutdown_forced().await.expect("forced shutdown");

    let result = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter finished")
        .expect("join ok");
    assert!(
        matches!(result, Err(HostError::HostStopped)),
        "expected HostError::HostStopped on forced shutdown, got {result:?}"
    );
}

#[tokio::test]
async fn prompt_and_wait_returns_aborted_when_host_gracefully_shuts_down_while_waiting() {
    let started = Arc::new(Notify::new());
    let runtime = Runtime::new(RuntimeConfig::default(), LogicalTime::from_millis(0)).expect("rt");
    let handle = Host::spawn(
        runtime,
        Arc::new(MemoryStore::new()),
        Arc::new(BlockingModelProvider {
            started: Arc::clone(&started),
            honor_cancel: true,
        }),
        HostConfig::new(OwnerEpoch::INITIAL),
    );

    let tid = ThreadId::new("root");
    handle
        .attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .await
        .expect("attach");

    let wait_handle = handle.clone();
    let waiter = tokio::spawn(async move {
        wait_handle
            .prompt_and_wait(PromptCommand::text(
                CommandId::new("cmd-graceful"),
                tid,
                "wait for cancel",
            ))
            .await
    });

    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("model started");

    handle
        .shutdown_graceful(Duration::from_secs(2))
        .await
        .expect("graceful shutdown");

    let result = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter finished")
        .expect("join ok");
    assert!(
        matches!(result, Ok(RunOutcome::Aborted { .. })),
        "expected RunOutcome::Aborted on graceful shutdown, got {result:?}"
    );
}

#[test]
fn fluent_builders_configure_runtime_and_host_configs() {
    let rt_cfg = RuntimeConfig::default()
        .with_session_id(SessionId::new("builder-sess"))
        .with_default_system_prompt(SystemPrompt::new("be helpful"))
        .with_model_retry_policy(
            ModelRetryPolicy::default()
                .with_max_retries(4)
                .with_initial_backoff_ms(100)
                .with_max_backoff_ms(2_000)
                .with_backoff_multiplier(3),
        )
        .with_run_timeout_ms(30_000)
        .with_model_timeout_ms(5_000)
        .with_default_approval_timeout_ms(60_000)
        .with_tool_authorization_mode(ToolAuthorizationMode::Always)
        .with_max_active_main_runs(2)
        .with_max_active_sub_runs(3)
        .with_max_persist_retries(5)
        .with_persist_retry_initial_backoff_ms(50)
        .with_persist_retry_max_backoff_ms(1_000)
        .with_closing_persist_timeout_ms(10_000)
        .with_enable_collab_tools(true)
        .with_max_depth(4)
        .with_max_children_per_parent(6)
        .with_require_approval_for_spawn(true)
        .with_suppress_parent_notify(true)
        .with_default_wait_timeout_ms(15_000)
        .with_compaction_policy(
            CompactionPolicy::default()
                .with_auto_compact_on_overflow(true)
                .with_auto_compact_threshold_tokens(12_000)
                .with_keep_recent_messages(3)
                .with_compaction_timeout_ms(4_000),
        );

    assert_eq!(rt_cfg.session_id, SessionId::new("builder-sess"));
    assert_eq!(rt_cfg.model_retry_policy.max_retries, 4);
    assert_eq!(rt_cfg.compaction_policy.keep_recent_messages, 3);
    assert!(rt_cfg.enable_collab_tools);

    let host_cfg = HostConfig::default()
        .with_max_concurrent_workers(16)
        .with_event_channel_capacity(512)
        .with_stream_channel_capacity(128)
        .with_default_shutdown_timeout(Duration::from_secs(10))
        .with_max_shutdown_persist_retries(7)
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer));

    assert_eq!(host_cfg.max_concurrent_workers, 16);
    assert_eq!(host_cfg.event_channel_capacity, 512);
    assert_eq!(host_cfg.stream_channel_capacity, 128);
    assert_eq!(host_cfg.default_shutdown_timeout, Duration::from_secs(10));
    assert_eq!(host_cfg.max_shutdown_persist_retries, 7);
    assert!(host_cfg.tool_authorizer.is_some());
}
