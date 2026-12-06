//! Minimal end-to-end agent turn using the `agentkit-runtime` umbrella crate.
//!
//! Run with:
//! `cargo run -p agentkit-runtime --example basic_turn`

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use agentkit_runtime::core::{RunModelOperation, RunToolOperation};
use agentkit_runtime::*;
use serde_json::{Value, json};

struct DemoModel {
    turn: AtomicUsize,
}

impl ModelProvider for DemoModel {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let step = self.turn.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if step == 0 {
                println!(
                    "[model] turn 1: requesting tool `add` with non-canonical key order {{b: 19, a: 23}}"
                );
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage {
                            role: MessageRole::Assistant,
                            content: vec![ContentBlock::ToolUse {
                                call_id: ToolCallId::new("call-add-1"),
                                name: "add".to_string(),
                                arguments: json!({"b": 19, "a": 23}),
                                extra: BTreeMap::new(),
                            }],
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        },
                        tool_calls: vec![ToolCall {
                            call_id: ToolCallId::new("call-add-1"),
                            name: "add".to_string(),
                            arguments: json!({"b": 19, "a": 23}),
                            extra: BTreeMap::new(),
                        }],
                        stop_reason: Some("tool_use".to_string()),
                        usage: None,
                        provider_metadata: BTreeMap::new(),
                        extra: BTreeMap::new(),
                    }),
                }
            } else {
                println!(
                    "[model] turn 2: received {} canonical messages (incl. paired tool result)",
                    op.messages.len()
                );
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "23 + 19 = 42.",
                    ))),
                }
            }
        })
    }
}

struct AddToolRunner;

impl ToolRunner for AddToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            let a = op.canonical_arguments["a"].as_i64().unwrap_or_default();
            let b = op.canonical_arguments["b"].as_i64().unwrap_or_default();
            let sum = a + b;
            println!(
                "[tool]  executed `{}` with JCS args_hash={} -> sum={sum}",
                op.tool_name, op.args_hash
            );
            Ok(json!({ "sum": sum }))
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime_config =
        RuntimeConfig::new(SessionId::new("example-basic-turn")).with_tool(ToolSpec {
            name: "add".to_string(),
            read_only: true,
            sequential: false,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        });
    let runtime = Runtime::new(runtime_config, LogicalTime::from_millis(0))?;

    let store: Arc<dyn Store> = Arc::new(MemoryStore::new());
    let model: Arc<dyn ModelProvider> = Arc::new(DemoModel {
        turn: AtomicUsize::new(0),
    });

    // Note: AllowAllAuthorizer is for local prototypes/demos only.
    // Production deployments must implement real policy checks in ToolAuthorizer.
    let host_config = HostConfig::new(OwnerEpoch::INITIAL)
        .with_tool_authorizer(Arc::new(AllowAllAuthorizer))
        .with_tool_runner(Arc::new(AddToolRunner));

    let handle = Host::spawn(runtime, store, model, host_config);

    let thread_id = ThreadId::new("main");
    handle
        .attach_thread(AttachThreadSpec::new(
            thread_id.clone(),
            PersistenceMode::Durable,
        ))
        .await?;

    let outcome = handle
        .prompt_and_wait(PromptCommand::text(
            CommandId::new("cmd-1"),
            thread_id.clone(),
            "What is 23 + 19?",
        ))
        .await?;
    println!("[host]  run finished with outcome: {outcome:?}");

    let view = handle
        .inspect_thread(thread_id)
        .await?
        .expect("thread exists");
    println!(
        "[host]  thread status={:?}, persisted_watermark={:?}",
        view.status, view.persisted_watermark
    );

    let report = handle.shutdown().await?;
    println!(
        "[host]  shutdown outcome={:?}, all_durable_committed={}",
        report.outcome, report.all_durable_committed
    );
    assert!(report.all_durable_committed);
    Ok(())
}
