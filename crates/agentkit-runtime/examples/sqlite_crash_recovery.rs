//! Demonstrates atomic SQLite (WAL) persistence barriers and seamless crash recovery across a
//! simulated daemon restart using `Host::restore` (ADR-0001 & ADR-0003).
//!
//! Run with:
//! `cargo run -p agentkit-runtime --example sqlite_crash_recovery`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agentkit_runtime::core::{
    ApprovalDecision, AuthorizeToolOperation, RequestApprovalOperation, RestorePolicy,
    RunModelOperation, RunToolOperation, RuntimeEventPayload, ToolAuthorizationDecision,
};
use agentkit_runtime::host::ToolAuthorizationContext;
use agentkit_runtime::*;
use serde_json::{Value, json};
use tokio::sync::mpsc;

struct RestartDemoModel {
    phase: &'static str,
    turn: AtomicUsize,
}

impl ModelProvider for RestartDemoModel {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let phase = self.phase;
        let step = self.turn.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if phase == "before-restart" && step == 0 {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse {
                        message: CanonicalMessage {
                            role: MessageRole::Assistant,
                            content: vec![ContentBlock::ToolUse {
                                call_id: ToolCallId::new("call-migrate-1"),
                                name: "run_migration".to_string(),
                                arguments: json!({"target": "0004_add_index"}),
                                extra: BTreeMap::new(),
                            }],
                            provider_metadata: BTreeMap::new(),
                            extra: BTreeMap::new(),
                        },
                        tool_calls: vec![ToolCall {
                            call_id: ToolCallId::new("call-migrate-1"),
                            name: "run_migration".to_string(),
                            arguments: json!({"target": "0004_add_index"}),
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
                    "[model:{phase}] turn {} saw {} durable messages in transcript",
                    step + 1,
                    op.messages.len()
                );
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        format!("Completed cleanly in phase `{phase}` (turn {}).", step + 1),
                    ))),
                }
            }
        })
    }
}

struct MigrationAuthorizer;

impl ToolAuthorizer for MigrationAuthorizer {
    fn authorize_tool(
        &self,
        op: AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            Ok(
                ToolAuthorizationDecision::require_approval(op.raw_arguments, "db-policy-v1")
                    .expect("valid JSON args")
                    .with_target_scope("db:primary")
                    .with_approval_timeout_ms(300_000),
            )
        })
    }
}

struct MigrationRunner;

impl ToolRunner for MigrationRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        Box::pin(async move {
            println!(
                "[tool]     ran `{}` with args={} (after restart!)",
                op.tool_name, op.canonical_arguments
            );
            Ok(json!({ "applied": true }))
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

fn runtime_config() -> RuntimeConfig {
    RuntimeConfig::new(SessionId::new("example-sqlite-recovery")).with_tool(ToolSpec {
        name: "run_migration".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    })
}

fn temp_db_path() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "agentkit-runtime-example-{}-{nanos}.sqlite",
        std::process::id()
    ))
}

fn cleanup_sqlite_files(path: &PathBuf) {
    let _ = std::fs::remove_file(path);
    let mut wal = path.as_os_str().to_os_string();
    wal.push("-wal");
    let _ = std::fs::remove_file(wal);
    let mut shm = path.as_os_str().to_os_string();
    shm.push("-shm");
    let _ = std::fs::remove_file(shm);
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db_path = temp_db_path();
    let thread_id = ThreadId::new("db-ops");

    // --- Instance 1: commits WAL barrier and pauses in WaitingApproval ---
    let epoch_1 = OwnerEpoch::INITIAL;
    {
        let store: Arc<dyn Store> = Arc::new(SqliteStore::open(&db_path)?);
        let runtime = Runtime::new(runtime_config(), LogicalTime::from_millis(0))?;
        let (tx, mut rx) = mpsc::unbounded_channel();

        let host_config = HostConfig::new(epoch_1)
            .with_tool_authorizer(Arc::new(MigrationAuthorizer))
            .with_tool_runner(Arc::new(MigrationRunner))
            .with_approval_handler(Arc::new(ChannelApprovalHandler { tx }));

        let handle = Host::spawn(
            runtime,
            store,
            Arc::new(RestartDemoModel {
                phase: "before-restart",
                turn: AtomicUsize::new(0),
            }),
            host_config,
        );
        handle
            .attach_thread(AttachThreadSpec::new(
                thread_id.clone(),
                PersistenceMode::Durable,
            ))
            .await?;

        handle
            .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("cmd-migrate"),
                thread_id.clone(),
                "Apply migration 0004_add_index",
            )))
            .await?;

        let first_req = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await?
            .expect("approval request received");
        println!(
            "[host #1]  approval durably committed in WAL: incarnation={}, op_id={}",
            first_req.runtime_incarnation, first_req.operation_id
        );

        // Simulate abrupt restart while operator is still reviewing the approval prompt.
        let report = handle.shutdown_forced().await?;
        println!(
            "[host #1]  forced shutdown (simulated restart): pending_approvals={}",
            report.pending_approvals.len()
        );
    }

    // --- Instance 2: reopen same SQLite file with incremented OwnerEpoch ---
    let epoch_2 = epoch_1.next();
    {
        let store: Arc<dyn Store> = Arc::new(SqliteStore::open(&db_path)?);
        let (tx, mut rx) = mpsc::unbounded_channel();

        let host_config = HostConfig::new(epoch_2)
            .with_tool_authorizer(Arc::new(MigrationAuthorizer))
            .with_tool_runner(Arc::new(MigrationRunner))
            .with_approval_handler(Arc::new(ChannelApprovalHandler { tx }));

        let (handle, restore_output) = Host::restore(
            runtime_config(),
            store,
            Arc::new(RestartDemoModel {
                phase: "after-restart",
                turn: AtomicUsize::new(0),
            }),
            host_config,
            RestorePolicy::PreserveValidApprovals,
        )
        .await?;
        println!(
            "[host #2]  restored from SQLite: {} recovery events, {} recovery ops",
            restore_output.events.len(),
            restore_output.operations.len()
        );

        let mut events = handle.subscribe_events();
        let re_emitted = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await?
            .expect("preserved approval re-emitted");
        println!(
            "[host #2]  preserved approval re-emitted: incarnation={}, new op_id={}, args_hash={}",
            re_emitted.runtime_incarnation, re_emitted.operation_id, re_emitted.args_hash
        );

        // Operator approves under the new RuntimeIncarnation.
        handle
            .submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
                command_id: CommandId::new("cmd-approve-after-restart"),
                thread_id: thread_id.clone(),
                runtime_incarnation: re_emitted.runtime_incarnation,
                operation_id: re_emitted.operation_id,
                call_id: re_emitted.call_id,
                args_hash: re_emitted.args_hash,
                policy_version: re_emitted.policy_version,
                decision: ApprovalDecision::Approve,
                reason: Some("approved after restart".to_string()),
            }))
            .await?;

        let resumed_outcome = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let ev = events.recv().await.expect("event stream open");
                if ev.thread_id == thread_id
                    && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
                {
                    return outcome;
                }
            }
        })
        .await?;
        println!("[host #2]  resumed run settled: {resumed_outcome:?}");
        assert!(matches!(resumed_outcome, RunOutcome::Settled { .. }));

        // Continue conversation seamlessly on the same durable thread.
        let follow_up_outcome = handle
            .prompt_and_wait(PromptCommand::text(
                CommandId::new("cmd-follow-up"),
                thread_id.clone(),
                "Confirm current migration status.",
            ))
            .await?;
        println!("[host #2]  follow-up run settled: {follow_up_outcome:?}");
        assert!(matches!(follow_up_outcome, RunOutcome::Settled { .. }));

        let report = handle.shutdown().await?;
        assert!(report.all_durable_committed);
        println!("[host #2]  graceful shutdown complete (all durable commits persisted)");
    }

    cleanup_sqlite_files(&db_path);
    Ok(())
}
