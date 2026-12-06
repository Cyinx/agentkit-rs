#![cfg(feature = "host")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agentkit_runtime::*;
use serde_json::{Value, json};

struct ToolThenAnswerModel {
    turn: AtomicUsize,
}

impl ModelProvider for ToolThenAnswerModel {
    fn run_model(
        &self,
        _op: agentkit_runtime::core::RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let step = self.turn.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if step == 0 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage::text(MessageRole::Assistant, "calling echo"),
                        tool_calls: vec![ToolCall {
                            call_id: ToolCallId::new("call-1"),
                            name: "echo".to_string(),
                            arguments: json!({"b": 2, "a": 1}),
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
                        "final answer via facade",
                    ))),
                }
            }
        })
    }
}

struct EchoToolRunner;

impl ToolRunner for EchoToolRunner {
    fn run_tool(
        &self,
        op: agentkit_runtime::core::RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            Ok(json!({
                "tool": op.tool_name,
                "canonical_arguments": op.canonical_arguments,
                "args_hash": op.args_hash,
            }))
        })
    }
}

#[tokio::test]
async fn umbrella_facade_end_to_end_with_tools_and_prompt_and_wait() {
    let runtime_config = RuntimeConfig::new(SessionId::new("facade-smoke")).with_tool(ToolSpec {
        name: "echo".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    });
    let runtime = Runtime::new(runtime_config, LogicalTime::from_millis(0)).expect("runtime");

    let store: Arc<dyn Store> = Arc::new(MemoryStore::new());
    let model: Arc<dyn ModelProvider> = Arc::new(ToolThenAnswerModel {
        turn: AtomicUsize::new(0),
    });
    let host_config = HostConfig::new(OwnerEpoch::INITIAL)
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer))
        .with_tool_runner(Arc::new(EchoToolRunner));

    let handle = Host::spawn(runtime, store, model, host_config);

    let thread_id = ThreadId::new("main");
    handle
        .attach_thread(AttachThreadSpec::new(
            thread_id.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .expect("attach thread");

    let outcome = handle
        .prompt_and_wait(PromptCommand::text(
            CommandId::new("cmd-1"),
            thread_id.clone(),
            "hello facade",
        ))
        .await
        .expect("prompt_and_wait");

    assert!(
        matches!(outcome, RunOutcome::Settled { .. }),
        "expected Settled, got {outcome:?}"
    );

    let view = handle
        .inspect_thread(thread_id)
        .await
        .expect("inspect")
        .expect("thread exists");
    assert_eq!(view.status, ThreadStatus::Idle);
    assert!(view.persisted_watermark.is_some());

    let report: ShutdownReport = handle.shutdown().await.expect("shutdown");
    assert!(report.all_durable_committed);
}
