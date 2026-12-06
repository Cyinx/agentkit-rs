//! Demonstrates pre-execution `ToolAuthorization`, first-class `WaitingApproval` with frozen
//! RFC 8785 (JCS) argument hashes, slot release while waiting, and single-entry resolution via
//! `RuntimeCommand::ResolveApproval` (ADR-0002 & ADR-0003).
//!
//! Run with:
//! `cargo run -p agentkit-runtime --example human_approval`

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use agentkit_runtime::core::{
    ApprovalDecision, AuthorizeToolOperation, RequestApprovalOperation, RunModelOperation,
    RunToolOperation, RuntimeEventPayload, ToolAuthorizationDecision,
};
use agentkit_runtime::host::ToolAuthorizationContext;
use agentkit_runtime::*;
use serde_json::{Value, json};
use tokio::sync::mpsc;

struct DeployModel {
    turn: AtomicUsize,
}

impl ModelProvider for DeployModel {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let step = self.turn.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if step == 0 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage {
                            role: MessageRole::Assistant,
                            content: vec![ContentBlock::ToolUse {
                                call_id: ToolCallId::new("call-deploy-1"),
                                name: "deploy".to_string(),
                                arguments: json!({"env": "staging", "version": "1.4.2"}),
                                extra: BTreeMap::new(),
                            }],
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        },
                        tool_calls: vec![ToolCall {
                            call_id: ToolCallId::new("call-deploy-1"),
                            name: "deploy".to_string(),
                            arguments: json!({"env": "staging", "version": "1.4.2"}),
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
                        "Staging deployment of v1.4.2 succeeded.",
                    ))),
                }
            }
        })
    }
}

struct StrictDeployAuthorizer;

impl ToolAuthorizer for StrictDeployAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            // Arguments may be normalized/rewritten ONLY before approval freezes args_hash.
            let canonical = json!({
                "env": op.raw_arguments["env"],
                "version": op.raw_arguments["version"],
                "dry_run": false,
            });
            let decision = ToolAuthorizationDecision::require_approval(canonical, "deploy-pol-v1")
                .expect("canonical args must be valid JSON")
                .with_target_scope("cluster:staging")
                .with_approval_timeout_ms(60_000);
            Ok(decision)
        })
    }
}

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        let _ = self.tx.send(op);
    }
}

struct DeployToolRunner;

impl ToolRunner for DeployToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            println!(
                "[tool]     executing `{}` (scope={:?}, policy={:?}, args_hash={})",
                op.tool_name, op.target_scope, op.policy_version, op.args_hash
            );
            Ok(json!({ "status": "deployed", "args": op.canonical_arguments }))
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime_config = RuntimeConfig::new(SessionId::new("example-approval"))
        .with_max_active_main_runs(1)
        .with_tool(ToolSpec {
            name: "deploy".to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        });
    let runtime = Runtime::new(runtime_config, LogicalTime::from_millis(0))?;

    let (approval_tx, mut approval_rx) = mpsc::unbounded_channel();
    let host_config = HostConfig::new(OwnerEpoch::INITIAL)
        .with_tool_authorizer(Arc::new(StrictDeployAuthorizer))
        .with_tool_runner(Arc::new(DeployToolRunner))
        .with_approval_handler(Arc::new(ChannelApprovalHandler { tx: approval_tx }));

    let store: Arc<dyn Store> = Arc::new(MemoryStore::new());
    let model: Arc<dyn ModelProvider> = Arc::new(DeployModel {
        turn: AtomicUsize::new(0),
    });
    let handle = Host::spawn(runtime, store, model, host_config);
    let mut events = handle.subscribe_events();

    let thread_id = ThreadId::new("ops-main");
    handle
        .attach_thread(AttachThreadSpec::new(
            thread_id.clone(),
            PersistenceMode::Durable,
        ))
        .await?;

    let prompt_cmd = CommandId::new("cmd-deploy");
    handle
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            prompt_cmd.clone(),
            thread_id.clone(),
            "Deploy version 1.4.2 to staging",
        )))
        .await?;

    let req = tokio::time::timeout(Duration::from_secs(5), approval_rx.recv())
        .await?
        .expect("approval channel open");
    let view = handle
        .inspect_thread(thread_id.clone())
        .await?
        .expect("thread exists");
    let graph = handle.inspect_graph().await?;

    println!(
        "[approval] thread status={:?}, active_main_runs={} (slot released while waiting!)",
        view.status, graph.active_main_runs
    );
    println!(
        "[approval] frozen request: tool={}, scope={:?}, policy={}, args_hash={}",
        req.tool_name, req.target_scope, req.policy_version, req.args_hash
    );
    assert_eq!(view.status, ThreadStatus::WaitingApproval);
    assert_eq!(graph.active_main_runs, 0);

    // Operator approves exclusively through RuntimeCommand::ResolveApproval.
    handle
        .submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cmd-approve-1"),
            thread_id: thread_id.clone(),
            runtime_incarnation: req.runtime_incarnation,
            operation_id: req.operation_id,
            call_id: req.call_id,
            args_hash: req.args_hash,
            policy_version: req.policy_version,
            decision: ApprovalDecision::Approve,
            reason: Some("verified release tag".to_string()),
        }))
        .await?;

    let outcome = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = events.recv().await.expect("event stream open");
            if ev.thread_id == thread_id
                && ev.command_id.as_ref() == Some(&prompt_cmd)
                && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
            {
                return outcome;
            }
        }
    })
    .await?;
    println!("[host]     run settled: {outcome:?}");
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    let report = handle.shutdown().await?;
    assert!(report.all_durable_committed);
    println!("[host]     graceful shutdown complete");
    Ok(())
}
