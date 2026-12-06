use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    ApprovalDecision, AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, EntryId,
    LogicalTime, MessageRole, ModelResponse, Operation, OperationError, PersistenceMode,
    PromptCommand, RequestApprovalOperation, ResolveApprovalCommand, RestorePolicy,
    RunModelOperation, RunOutcome, RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, RuntimeEventPayload, RuntimeIncarnation, SessionId, SideEffectStatus, ThreadId,
    ThreadStatus, ToolAuthorizationDecision, ToolCall, ToolCallId, ToolSpec, TranscriptEntry,
    TranscriptEntryKind,
};
use agentkit_runtime_host::{
    ApprovalHandler, BoxFuture, Clock, EventListener, Host, HostConfig, HostError,
    ModelExecutionContext, ModelExecutionOutput, ModelProvider, ShutdownOutcome,
    ToolAuthorizationContext, ToolAuthorizer, ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{OwnerEpoch, SqliteStore, Store, StoredThread};
use serde_json::{Value, json};
use tokio::sync::Notify;

struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("agentkit-host-restore-{pid}-{seq}-{label}"));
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

struct ManualClock {
    now_ms: AtomicU64,
}

impl ManualClock {
    fn new(start_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(start_ms),
        }
    }

    fn set(&self, ms: u64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> LogicalTime {
        LogicalTime::from_millis(self.now_ms.load(Ordering::SeqCst))
    }
}

struct ScriptedModelProvider {
    responses: Mutex<VecDeque<ModelResponse>>,
    seen_ops: Mutex<Vec<RunModelOperation>>,
    call_count: AtomicUsize,
}

impl ScriptedModelProvider {
    fn new(responses: Vec<ModelResponse>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            seen_ops: Mutex::new(Vec::new()),
            call_count: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.call_count.load(Ordering::SeqCst)
    }

    fn seen_ops(&self) -> Vec<RunModelOperation> {
        self.seen_ops.lock().unwrap().clone()
    }
}

impl ModelProvider for ScriptedModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        self.seen_ops.lock().unwrap().push(op);
        let next = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted model response");
        Box::pin(async move {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(next),
            }
        })
    }
}

struct ScriptedAuthorizer {
    decision_fn: Box<
        dyn Fn(&agentkit_runtime_core::AuthorizeToolOperation) -> ToolAuthorizationDecision
            + Send
            + Sync,
    >,
    call_count: AtomicUsize,
}

impl ScriptedAuthorizer {
    fn allow_all() -> Self {
        Self {
            decision_fn: Box::new(|op| {
                ToolAuthorizationDecision::allow(op.raw_arguments.clone()).expect("allow")
            }),
            call_count: AtomicUsize::new(0),
        }
    }

    fn require_approval(policy_version: &'static str, timeout_ms: u64) -> Self {
        Self {
            decision_fn: Box::new(move |op| {
                ToolAuthorizationDecision::require_approval(
                    op.raw_arguments.clone(),
                    policy_version,
                )
                .expect("require_approval")
                .with_target_scope("prod:deploy")
                .with_approval_timeout_ms(timeout_ms)
            }),
            call_count: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.call_count.load(Ordering::SeqCst)
    }
}

impl ToolAuthorizer for ScriptedAuthorizer {
    fn authorize_tool(
        &self,
        op: agentkit_runtime_core::AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        let decision = (self.decision_fn)(&op);
        Box::pin(async move { Ok(decision) })
    }
}

struct HungOnEnterToolRunner {
    entered: Arc<Notify>,
    release: Arc<Notify>,
    call_count: AtomicUsize,
}

impl HungOnEnterToolRunner {
    fn new() -> (Self, Arc<Notify>, Arc<Notify>) {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        (
            Self {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
                call_count: AtomicUsize::new(0),
            },
            entered,
            release,
        )
    }
}

impl ToolRunner for HungOnEnterToolRunner {
    fn run_tool(
        &self,
        _op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        let entered = Arc::clone(&self.entered);
        let release = Arc::clone(&self.release);
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            Ok(json!({"should_never_land_before_crash": true}))
        })
    }
}

struct RecordingToolRunner {
    seen_ops: Mutex<Vec<RunToolOperation>>,
    call_count: AtomicUsize,
    result_value: Value,
}

impl RecordingToolRunner {
    fn new(result_value: Value) -> Self {
        Self {
            seen_ops: Mutex::new(Vec::new()),
            call_count: AtomicUsize::new(0),
            result_value,
        }
    }

    fn calls(&self) -> usize {
        self.call_count.load(Ordering::SeqCst)
    }

    fn seen_ops(&self) -> Vec<RunToolOperation> {
        self.seen_ops.lock().unwrap().clone()
    }
}

impl ToolRunner for RecordingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        self.seen_ops.lock().unwrap().push(op);
        let val = self.result_value.clone();
        Box::pin(async move { Ok(val) })
    }
}

struct RecordingApprovalHandler {
    requests: Mutex<Vec<RequestApprovalOperation>>,
    notify: Notify,
}

impl RecordingApprovalHandler {
    fn new() -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            notify: Notify::new(),
        }
    }

    fn requests(&self) -> Vec<RequestApprovalOperation> {
        self.requests.lock().unwrap().clone()
    }

    async fn wait_for_count(&self, expected: usize) -> Vec<RequestApprovalOperation> {
        loop {
            let current = self.requests();
            if current.len() >= expected {
                return current;
            }
            self.notify.notified().await;
        }
    }
}

impl ApprovalHandler for RecordingApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        self.requests.lock().unwrap().push(op);
        self.notify.notify_waiters();
    }
}

struct RecordingEventListener {
    events: Mutex<Vec<RuntimeEvent>>,
    notify: Notify,
}

impl RecordingEventListener {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
            notify: Notify::new(),
        }
    }

    fn events(&self) -> Vec<RuntimeEvent> {
        self.events.lock().unwrap().clone()
    }

    async fn wait_until<F>(&self, mut predicate: F)
    where
        F: FnMut(&[RuntimeEvent]) -> bool,
    {
        loop {
            {
                let guard = self.events.lock().unwrap();
                if predicate(&guard) {
                    return;
                }
            }
            self.notify.notified().await;
        }
    }
}

impl EventListener for RecordingEventListener {
    fn on_event(&self, event: &RuntimeEvent) {
        self.events.lock().unwrap().push(event.clone());
        self.notify.notify_waiters();
    }
}

fn assistant_tool_call(call_id: &str, name: &str, args: Value) -> ModelResponse {
    ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolUse {
                call_id: ToolCallId::new(call_id),
                name: name.to_string(),
                arguments: args.clone(),
                extra: BTreeMap::new(),
            }],
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
        tool_calls: vec![ToolCall {
            call_id: ToolCallId::new(call_id),
            name: name.to_string(),
            arguments: args,
            extra: BTreeMap::new(),
        }],
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn non_read_only_tool(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_restart_sqlite_crash_mid_non_read_only_run_tool_exposes_unknown_side_effect_and_continues()
 {
    let db = TempSqliteDb::new("crash-mid-tool");
    let session_id = SessionId::new("sess-sqlite-crash-tool");
    let root = ThreadId::new("root");

    let mut runtime_config = RuntimeConfig::new(session_id);
    runtime_config.tools = vec![non_read_only_tool("write_file")];

    // --- Process Life 1: Run until non-read_only tool starts after WAL ToolStarted, then CRASH ---
    let (hung_runner, tool_entered, release_hung_tool) = HungOnEnterToolRunner::new();
    let hung_runner = Arc::new(hung_runner);
    {
        let store1 = Arc::new(SqliteStore::open(db.path()).expect("open sqlite 1"));
        let mut rt1 =
            Runtime::new(runtime_config.clone(), LogicalTime::from_millis(100)).expect("rt1");
        rt1.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach root");

        let provider1 = Arc::new(ScriptedModelProvider::new(vec![assistant_tool_call(
            "call-write-1",
            "write_file",
            json!({"path": "src/main.rs", "content": "fn main() {}"}),
        )]));
        let auth1 = Arc::new(ScriptedAuthorizer::allow_all());

        let mut host_cfg1 = HostConfig::new(OwnerEpoch(1));
        host_cfg1.clock = Some(Arc::new(ManualClock::new(100)));
        host_cfg1.tool_authorizer = Some(auth1);
        host_cfg1.tool_runner = Some(Arc::clone(&hung_runner) as Arc<dyn ToolRunner>);

        let host1 = Host::spawn(
            rt1,
            Arc::clone(&store1) as Arc<dyn Store>,
            provider1,
            host_cfg1,
        );

        host1
            .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("cmd-write-1"),
                root.clone(),
                "write src/main.rs",
            )))
            .await
            .expect("submit prompt");

        // Wait until the non-read_only tool worker has physically started (proving WAL ToolStarted
        // already committed to SQLite before RunTool was dispatched!).
        tokio::time::timeout(Duration::from_secs(5), tool_entered.notified())
            .await
            .expect("tool runner must enter after WAL barrier");

        // Simulate abrupt process crash: forced shutdown without waiting for tool result or final commit!
        let forced = host1.shutdown_forced().await.expect("forced shutdown");
        assert_eq!(forced.outcome, ShutdownOutcome::Forced);
        drop(host1);
        drop(store1);
    }
    // Release the orphaned hung worker task from Process Life 1 after Process Life 1 is dead.
    release_hung_tool.notify_one();

    // --- Process Life 2: Reopen SAME SQLite file and restore fresh Host instance ---
    let store2 = Arc::new(SqliteStore::open(db.path()).expect("reopen sqlite 2"));
    let provider2 = Arc::new(ScriptedModelProvider::new(vec![
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "Verified interrupted write and completed follow-up safely.",
        )),
    ]));
    let auth2 = Arc::new(ScriptedAuthorizer::allow_all());
    let runner2 = Arc::new(RecordingToolRunner::new(json!({"ok": true})));
    let listener2 = Arc::new(RecordingEventListener::new());

    let mut host_cfg2 = HostConfig::new(OwnerEpoch(2));
    host_cfg2.clock = Some(Arc::new(ManualClock::new(5_000)));
    host_cfg2.tool_authorizer = Some(Arc::clone(&auth2) as Arc<dyn ToolAuthorizer>);
    host_cfg2.tool_runner = Some(Arc::clone(&runner2) as Arc<dyn ToolRunner>);
    host_cfg2
        .event_listeners
        .push(Arc::clone(&listener2) as Arc<dyn EventListener>);

    let (host2, restore_out) = Host::restore(
        runtime_config,
        Arc::clone(&store2) as Arc<dyn Store>,
        Arc::clone(&provider2) as Arc<dyn ModelProvider>,
        host_cfg2,
        RestorePolicy::PreserveValidApprovals,
    )
    .await
    .expect("Host::restore from SQLite");

    // 1. ZERO replay of RunModel / AuthorizeTool / RunTool during restore!
    for op in &restore_out.operations {
        assert!(
            !matches!(
                op,
                Operation::RunModel(_) | Operation::AuthorizeTool(_) | Operation::RunTool(_)
            ),
            "restore must not replay external work, emitted {op:?}"
        );
    }
    assert_eq!(provider2.calls(), 0);
    assert_eq!(auth2.calls(), 0);
    assert_eq!(runner2.calls(), 0);

    // 2. Wait for recovery CommitBatch (containing synthesized interrupted/unknown ToolResult)
    //    to commit cleanly to SQLite.
    tokio::time::timeout(
        Duration::from_secs(5),
        listener2.wait_until(|evs| {
            evs.iter()
                .any(|e| matches!(e.payload, RuntimeEventPayload::CommitPersisted { .. }))
        }),
    )
    .await
    .expect("recovery commit persisted");

    // 3. Verify RuntimeIncarnation bumped & Unknown side effect is honestly visible!
    let graph2 = host2.inspect_graph().await.expect("graph2");
    assert_eq!(graph2.runtime_incarnation, RuntimeIncarnation(2));

    let view2 = host2
        .inspect_thread(root.clone())
        .await
        .expect("inspect root")
        .expect("root exists");
    assert_eq!(view2.status, ThreadStatus::Errored);
    assert_eq!(view2.persisted_watermark, view2.leaf_id);
    assert!(matches!(
        view2.last_run_outcome,
        Some(RunOutcome::Interrupted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        })
    ));

    // Confirm paired ToolResult with `side_effect_status == "unknown"` and `error_code == "interrupted"`!
    let tool_result_block = view2
        .transcript
        .iter()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool => {
                message.content.iter().find_map(|b| match b {
                    ContentBlock::ToolResult {
                        call_id,
                        is_error,
                        extra,
                        ..
                    } => Some((call_id.clone(), *is_error, extra.clone())),
                    _ => None,
                })
            }
            _ => None,
        })
        .expect("synthesized interrupted paired ToolResult must exist in transcript");
    assert_eq!(tool_result_block.0, ToolCallId::new("call-write-1"));
    assert!(tool_result_block.1);
    assert_eq!(
        tool_result_block
            .2
            .get("side_effect_status")
            .and_then(Value::as_str),
        Some("unknown")
    );
    assert_eq!(
        tool_result_block
            .2
            .get("error_code")
            .and_then(Value::as_str),
        Some("interrupted")
    );

    // 4. Submit a follow-up Prompt on Host 2 and verify continuous history & clean Settled!
    host2
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-followup-after-crash"),
            root.clone(),
            "check status and wrap up",
        )))
        .await
        .expect("submit post-crash prompt");

    tokio::time::timeout(
        Duration::from_secs(5),
        listener2.wait_until(|evs| {
            evs.iter().any(|e| {
                e.command_id.as_ref().map(CommandId::as_str) == Some("cmd-followup-after-crash")
                    && matches!(
                        e.payload,
                        RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Settled { .. }
                        }
                    )
            })
        }),
    )
    .await
    .expect("post-crash prompt settled");

    let seen_models = provider2.seen_ops();
    assert_eq!(seen_models.len(), 1);
    let roles: Vec<MessageRole> = seen_models[0].messages.iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        vec![
            MessageRole::User,      // original prompt from Process Life 1
            MessageRole::Assistant, // ToolUse from Process Life 1
            MessageRole::Tool,      // synthesized interrupted(Unknown) ToolResult
            MessageRole::User,      // new prompt in Process Life 2
        ]
    );

    let report2 = host2.shutdown().await.expect("clean shutdown host2");
    assert_eq!(report2.outcome, ShutdownOutcome::Clean);
    assert!(report2.all_durable_committed);
    drop(host2);
    drop(store2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_restart_sqlite_graceful_restart_during_quiescent_waiting_approval_resumes_and_continues_history()
 {
    let db = TempSqliteDb::new("graceful-restart-approval");
    let session_id = SessionId::new("sess-sqlite-restart-approval");
    let root = ThreadId::new("root");

    let mut runtime_config = RuntimeConfig::new(session_id);
    runtime_config.tools = vec![non_read_only_tool("deploy_release")];
    runtime_config.run_timeout_ms = Some(30_000);

    let clock = Arc::new(ManualClock::new(1_000));

    // --- Process Life 1: Reach quiescent WaitingApproval on SQLite, then gracefully restart ---
    let orig_approval_op: RequestApprovalOperation;
    let pre_restart_next_op_id: u64;
    let pre_restart_next_run_id: u64;
    {
        let store1 = Arc::new(SqliteStore::open(db.path()).expect("open sqlite 1"));
        let mut rt1 =
            Runtime::new(runtime_config.clone(), LogicalTime::from_millis(1_000)).expect("rt1");
        rt1.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach root");

        let provider1 = Arc::new(ScriptedModelProvider::new(vec![assistant_tool_call(
            "call-deploy-1",
            "deploy_release",
            json!({"version": "2.0", "env": "prod"}),
        )]));
        let auth1 = Arc::new(ScriptedAuthorizer::require_approval(
            "deploy-pol-v1",
            60_000,
        ));
        let runner1 = Arc::new(RecordingToolRunner::new(json!({"unexpected": true})));
        let approval_handler1 = Arc::new(RecordingApprovalHandler::new());

        let mut host_cfg1 = HostConfig::new(OwnerEpoch(1));
        host_cfg1.clock = Some(Arc::clone(&clock) as Arc<dyn Clock>);
        host_cfg1.tool_authorizer = Some(auth1);
        host_cfg1.tool_runner = Some(Arc::clone(&runner1) as Arc<dyn ToolRunner>);
        host_cfg1.approval_handler =
            Some(Arc::clone(&approval_handler1) as Arc<dyn ApprovalHandler>);

        let host1 = Host::spawn(
            rt1,
            Arc::clone(&store1) as Arc<dyn Store>,
            provider1,
            host_cfg1,
        );

        host1
            .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("cmd-deploy-1"),
                root.clone(),
                "deploy release 2.0",
            )))
            .await
            .expect("submit deploy prompt");

        let reqs =
            tokio::time::timeout(Duration::from_secs(5), approval_handler1.wait_for_count(1))
                .await
                .expect("approval requested in Process Life 1");
        orig_approval_op = reqs[0].clone();
        assert_eq!(orig_approval_op.runtime_incarnation, RuntimeIncarnation(1));
        assert_eq!(runner1.calls(), 0);

        let snap1 = host1.snapshot().await.expect("snap1");
        pre_restart_next_op_id = snap1.counters.next_operation_id;
        pre_restart_next_run_id = snap1.counters.next_run_id;

        // Graceful shutdown while quiescently paused in WaitingApproval.
        let report1 = host1.shutdown().await.expect("graceful shutdown host1");
        assert_eq!(report1.outcome, ShutdownOutcome::Clean);
        assert!(report1.all_durable_committed);
        assert_eq!(report1.pending_approvals.len(), 1);
        assert_eq!(report1.pending_approvals[0].thread_id, root);
        drop(host1);
        drop(store1);
    }

    // --- Process Life 2: Reopen SAME SQLite file at t = 15_000ms (< deadline 61_000ms) ---
    clock.set(15_000);
    let store2 = Arc::new(SqliteStore::open(db.path()).expect("reopen sqlite 2"));
    let provider2 = Arc::new(ScriptedModelProvider::new(vec![
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "Release 2.0 deployed successfully.",
        )),
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "Smoke tests passed on release 2.0.",
        )),
    ]));
    let auth2 = Arc::new(ScriptedAuthorizer::allow_all());
    let runner2 = Arc::new(RecordingToolRunner::new(json!({"deployed_version": "2.0"})));
    let approval_handler2 = Arc::new(RecordingApprovalHandler::new());
    let listener2 = Arc::new(RecordingEventListener::new());

    let mut host_cfg2 = HostConfig::new(OwnerEpoch(2));
    host_cfg2.clock = Some(Arc::clone(&clock) as Arc<dyn Clock>);
    host_cfg2.tool_authorizer = Some(Arc::clone(&auth2) as Arc<dyn ToolAuthorizer>);
    host_cfg2.tool_runner = Some(Arc::clone(&runner2) as Arc<dyn ToolRunner>);
    host_cfg2.approval_handler = Some(Arc::clone(&approval_handler2) as Arc<dyn ApprovalHandler>);
    host_cfg2
        .event_listeners
        .push(Arc::clone(&listener2) as Arc<dyn EventListener>);

    let (host2, restore_out) = Host::restore(
        runtime_config,
        Arc::clone(&store2) as Arc<dyn Store>,
        Arc::clone(&provider2) as Arc<dyn ModelProvider>,
        host_cfg2,
        RestorePolicy::PreserveValidApprovals,
    )
    .await
    .expect("Host::restore quiescent WaitingApproval");

    // 1. Approval card is seamlessly preserved and re-presented in RuntimeIncarnation(2)!
    assert_eq!(
        host2.inspect_graph().await.unwrap().runtime_incarnation,
        RuntimeIncarnation(2)
    );
    assert_eq!(
        host2
            .inspect_thread(root.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(provider2.calls(), 0);
    assert_eq!(auth2.calls(), 0);
    assert_eq!(runner2.calls(), 0);
    assert_eq!(
        restore_out.next_wakeup,
        Some(orig_approval_op.approval_deadline)
    );
    assert!(
        listener2
            .events()
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::ApprovalRequested { .. })),
        "EventListener must receive re-emitted ApprovalRequested during Host::restore"
    );

    let re_presented = approval_handler2.requests();
    assert_eq!(re_presented.len(), 1);
    let new_appr = &re_presented[0];
    assert_eq!(new_appr.runtime_incarnation, RuntimeIncarnation(2));
    assert!(new_appr.operation_id.0 >= pre_restart_next_op_id);
    assert_eq!(new_appr.call_id, orig_approval_op.call_id);
    assert_eq!(new_appr.args_hash, orig_approval_op.args_hash);
    assert_eq!(new_appr.policy_version, orig_approval_op.policy_version);
    assert_eq!(
        new_appr.canonical_arguments,
        orig_approval_op.canonical_arguments
    );
    assert_eq!(
        new_appr.approval_deadline,
        orig_approval_op.approval_deadline
    );

    // 2. Old ResolveApproval carrying RuntimeIncarnation(1) is rejected cleanly!
    let stale_err = host2
        .submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cmd-stale-resolve"),
            thread_id: root.clone(),
            runtime_incarnation: RuntimeIncarnation(1),
            operation_id: orig_approval_op.operation_id,
            call_id: orig_approval_op.call_id.clone(),
            args_hash: orig_approval_op.args_hash.clone(),
            policy_version: orig_approval_op.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .await
        .expect_err("stale incarnation resolve must fail");
    assert!(matches!(
        stale_err,
        HostError::Core(agentkit_runtime_core::CoreError::StaleRuntimeIncarnation { .. })
    ));

    // 3. Resolve with fresh incarnation-2 ResolveApproval(Approve) -> runs frozen tool to Settled!
    clock.set(16_000);
    host2
        .submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cmd-approve-after-restart"),
            thread_id: root.clone(),
            runtime_incarnation: new_appr.runtime_incarnation,
            operation_id: new_appr.operation_id,
            call_id: new_appr.call_id.clone(),
            args_hash: new_appr.args_hash.clone(),
            policy_version: new_appr.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: Some("approved in web UI after restart".to_string()),
        }))
        .await
        .expect("submit approve");

    tokio::time::timeout(
        Duration::from_secs(5),
        listener2.wait_until(|evs| {
            evs.iter().any(|e| {
                matches!(
                    e.payload,
                    RuntimeEventPayload::RunSettled {
                        outcome: RunOutcome::Settled { .. }
                    }
                )
            })
        }),
    )
    .await
    .expect("approved run settled");

    // Zero re-authorization occurred; tool ran with exact frozen canonical arguments!
    assert_eq!(auth2.calls(), 0);
    assert_eq!(runner2.calls(), 1);
    assert_eq!(
        runner2.seen_ops()[0].canonical_arguments,
        json!({"env": "prod", "version": "2.0"})
    );
    assert_eq!(
        host2
            .inspect_thread(root.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Idle
    );

    // 4. Submit follow-up Prompt on Host 2 -> verify completely continuous history & monotonic IDs!
    clock.set(17_000);
    host2
        .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-smoke-tests"),
            root.clone(),
            "run smoke tests",
        )))
        .await
        .expect("submit follow-up prompt");

    tokio::time::timeout(
        Duration::from_secs(5),
        listener2.wait_until(|evs| {
            evs.iter().any(|e| {
                e.command_id.as_ref().map(CommandId::as_str) == Some("cmd-smoke-tests")
                    && matches!(
                        e.payload,
                        RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Settled { .. }
                        }
                    )
            })
        }),
    )
    .await
    .expect("follow-up prompt settled");

    let seen_models = provider2.seen_ops();
    assert_eq!(seen_models.len(), 2);
    // Second model call (new Run) must have strictly higher RunId and full continuous history!
    assert!(seen_models[1].run_id.0 >= pre_restart_next_run_id);
    let roles_turn2: Vec<MessageRole> = seen_models[1].messages.iter().map(|m| m.role).collect();
    assert_eq!(
        roles_turn2,
        vec![
            MessageRole::User,      // deploy release 2.0 (Life 1)
            MessageRole::Assistant, // ToolUse(deploy_release) (Life 1)
            MessageRole::Tool,      // ToolResult(deployed_version: 2.0) (Life 2)
            MessageRole::Assistant, // Release 2.0 deployed successfully (Life 2)
            MessageRole::User,      // run smoke tests (Life 2)
        ]
    );

    let report2 = host2.shutdown().await.expect("shutdown host2");
    assert_eq!(report2.outcome, ShutdownOutcome::Clean);
    assert!(report2.all_durable_committed);
    drop(host2);
    drop(store2);

    // Reopen SQLite a 3rd time to verify full durable continuity on disk!
    let store3 = SqliteStore::open(db.path()).expect("reopen sqlite 3");
    let stored_root = store3
        .load_thread(&root)
        .expect("load root")
        .expect("root persisted");
    assert_eq!(stored_root.leaf_id, stored_root.persisted_watermark);
    assert!(stored_root.entries.len() >= 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_restart_sqlite_disk_orphan_scrub_expire_policy_and_empty_store_error() {
    // 1. Empty SQLite store returns HostError::NoCheckpoint cleanly.
    {
        let empty_db = TempSqliteDb::new("empty-restore");
        let empty_store = Arc::new(SqliteStore::open(empty_db.path()).expect("open empty"));
        let err = match Host::restore(
            RuntimeConfig::new(SessionId::new("empty-sess")),
            empty_store,
            Arc::new(ScriptedModelProvider::new(vec![])),
            HostConfig::new(OwnerEpoch(1)),
            RestorePolicy::PreserveValidApprovals,
        )
        .await
        {
            Ok(_) => panic!("empty store must fail restore with NoCheckpoint"),
            Err(e) => e,
        };
        assert!(matches!(err, HostError::NoCheckpoint));
    }

    // 2. Disk orphan from Crash Point 5 + RestorePolicy::ExpireApprovals on real SQLite!
    let db = TempSqliteDb::new("orphan-and-expire");
    let session_id = SessionId::new("sess-orphan-expire");
    let root = ThreadId::new("root");
    let orphan_tid = ThreadId::new("root/orphan-child-1");

    let mut runtime_config = RuntimeConfig::new(session_id);
    runtime_config.tools = vec![non_read_only_tool("deploy_release")];

    {
        let store1 = Arc::new(SqliteStore::open(db.path()).expect("open sqlite 1"));
        let mut rt1 =
            Runtime::new(runtime_config.clone(), LogicalTime::from_millis(100)).expect("rt1");
        rt1.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach");

        let provider1 = Arc::new(ScriptedModelProvider::new(vec![assistant_tool_call(
            "call-exp-1",
            "deploy_release",
            json!({"env": "staging"}),
        )]));
        let auth1 = Arc::new(ScriptedAuthorizer::require_approval("pol-exp", 60_000));
        let appr1 = Arc::new(RecordingApprovalHandler::new());

        let mut cfg1 = HostConfig::new(OwnerEpoch(1));
        cfg1.clock = Some(Arc::new(ManualClock::new(100)));
        cfg1.tool_authorizer = Some(auth1);
        cfg1.approval_handler = Some(Arc::clone(&appr1) as Arc<dyn ApprovalHandler>);

        let host1 = Host::spawn(rt1, Arc::clone(&store1) as Arc<dyn Store>, provider1, cfg1);
        host1
            .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("cmd-exp"),
                root.clone(),
                "deploy staging",
            )))
            .await
            .expect("prompt");
        tokio::time::timeout(Duration::from_secs(5), appr1.wait_for_count(1))
            .await
            .expect("approval requested");
        host1.shutdown().await.expect("shutdown 1");
        drop(host1);

        // Simulate Crash Point 5: an orphaned durable child thread row exists in SQLite
        // WITHOUT being present in the latest committed checkpoint snapshot!
        store1
            .create_thread(
                OwnerEpoch(1),
                &StoredThread {
                    thread_id: orphan_tid.clone(),
                    parent_thread_id: Some(root.clone()),
                    leaf_id: Some(EntryId(1)),
                    persisted_watermark: Some(EntryId(1)),
                    entries: vec![TranscriptEntry {
                        entry_id: EntryId(1),
                        parent_entry_id: None,
                        logical_time: LogicalTime::from_millis(120),
                        run_id: None,
                        step_id: None,
                        kind: TranscriptEntryKind::Message {
                            message: CanonicalMessage::text(MessageRole::User, "orphan seed"),
                        },
                    }],
                },
            )
            .expect("seed disk orphan");
        assert_eq!(
            store1.scan_orphan_threads().unwrap(),
            vec![orphan_tid.clone()]
        );
        drop(store1);
    }

    // Reopen SQLite and restore with RestorePolicy::ExpireApprovals!
    let store2 = Arc::new(SqliteStore::open(db.path()).expect("reopen sqlite 2"));
    let runner2 = Arc::new(RecordingToolRunner::new(json!({})));
    let listener2 = Arc::new(RecordingEventListener::new());

    let mut cfg2 = HostConfig::new(OwnerEpoch(2));
    cfg2.clock = Some(Arc::new(ManualClock::new(200)));
    cfg2.tool_runner = Some(Arc::clone(&runner2) as Arc<dyn ToolRunner>);
    cfg2.event_listeners
        .push(Arc::clone(&listener2) as Arc<dyn EventListener>);

    let (host2, restore_out) = Host::restore(
        runtime_config,
        Arc::clone(&store2) as Arc<dyn Store>,
        Arc::new(ScriptedModelProvider::new(vec![])),
        cfg2,
        RestorePolicy::ExpireApprovals,
    )
    .await
    .expect("restore with ExpireApprovals + disk orphan");

    // Verify DeleteThread emitted for disk orphan and zero tool execution!
    assert!(restore_out.operations.iter().any(|op| matches!(
        op,
        Operation::DeleteThread(d) if d.thread_id == orphan_tid
    )));
    assert_eq!(runner2.calls(), 0);

    // Wait for both recovery CommitPersisted and orphan deletion on SQLite.
    tokio::time::timeout(
        Duration::from_secs(5),
        listener2.wait_until(|evs| {
            evs.iter()
                .any(|e| matches!(e.payload, RuntimeEventPayload::CommitPersisted { .. }))
        }),
    )
    .await
    .expect("recovery commit persisted");

    // Wait briefly for DeleteThread storage worker to finish deleting orphan row from SQLite.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if store2.scan_orphan_threads().unwrap().is_empty() {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "disk orphan must be deleted by Host::restore DeleteThread worker"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(store2.load_thread(&orphan_tid).unwrap(), None);

    let root_view = host2
        .inspect_thread(root)
        .await
        .unwrap()
        .expect("root exists");
    assert_eq!(root_view.status, ThreadStatus::Errored);
    assert!(root_view.pending_approvals.is_empty());

    let report2 = host2.shutdown().await.expect("shutdown 2");
    assert_eq!(report2.outcome, ShutdownOutcome::Clean);
    assert!(report2.all_durable_committed);
}

struct BlockingOrErrorModelProvider {
    mode: Arc<Mutex<BTreeMap<ThreadId, &'static str>>>,
    abort_started: Arc<Notify>,
    abort_release: Arc<Notify>,
}

impl ModelProvider for BlockingOrErrorModelProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let mode = self
            .mode
            .lock()
            .expect("lock")
            .get(&op.thread_id)
            .copied()
            .unwrap_or("ok");
        let abort_started = Arc::clone(&self.abort_started);
        let abort_release = Arc::clone(&self.abort_release);
        Box::pin(async move {
            match mode {
                "block" => {
                    abort_started.notify_one();
                    abort_release.notified().await;
                    ModelExecutionOutput {
                        emitted_partial_output: false,
                        outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                            MessageRole::Assistant,
                            "late after abort",
                        ))),
                    }
                }
                "fatal_err" => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Err(OperationError::model(
                        agentkit_runtime_core::ModelFailureKind::Authentication,
                        "invalid api key",
                    )),
                },
                _ => ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "done",
                    ))),
                },
            }
        })
    }
}

#[tokio::test]
async fn host_sqlite_persists_clean_close_abort_fatal_model_err_and_double_crash_after_restore() {
    // Part A: Clean CloseThread, Abort in AwaitModel, and fatal ModelErr in AwaitModel
    //         all persist terminal snapshots to SQLite so reopen does NOT resurrect Idle/Interrupted!
    {
        let db = TempSqliteDb::new("transcript-clean-transitions");
        let mut rt_cfg = RuntimeConfig::new(SessionId::new("sess-clean-transitions"));
        rt_cfg.model_retry_policy.max_retries = 0;

        let t_close = ThreadId::new("t-close");
        let t_abort = ThreadId::new("t-abort");
        let t_err = ThreadId::new("t-err");
        let unattached_root = ThreadId::new("unattached-root");

        let abort_started = Arc::new(Notify::new());
        let abort_release = Arc::new(Notify::new());
        let modes = Arc::new(Mutex::new(BTreeMap::from([
            (t_close.clone(), "ok"),
            (t_abort.clone(), "block"),
            (t_err.clone(), "fatal_err"),
        ])));

        {
            let store1 = Arc::new(SqliteStore::open(db.path()).expect("open sqlite 1"));
            let runtime1 =
                Runtime::new(rt_cfg.clone(), LogicalTime::from_millis(0)).expect("runtime 1");
            let provider1 = Arc::new(BlockingOrErrorModelProvider {
                mode: Arc::clone(&modes),
                abort_started: Arc::clone(&abort_started),
                abort_release: Arc::clone(&abort_release),
            });
            let listener1 = Arc::new(RecordingEventListener::new());
            let mut host_cfg1 = HostConfig::new(OwnerEpoch(1));
            host_cfg1.clock = Some(Arc::new(ManualClock::new(10)));
            host_cfg1
                .event_listeners
                .push(Arc::clone(&listener1) as Arc<dyn EventListener>);

            let host1 = Host::spawn(
                runtime1,
                Arc::clone(&store1) as Arc<dyn Store>,
                provider1,
                host_cfg1,
            );
            for tid in [&t_close, &t_abort, &t_err] {
                host1
                    .attach_thread(AttachThreadSpec::new(tid.clone(), PersistenceMode::Durable))
                    .await
                    .expect("attach");
            }

            // 1) Run t_close to Idle cleanly and persist, then issue clean CloseThread!
            host1
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p-close"),
                    t_close.clone(),
                    "hello",
                )))
                .await
                .expect("prompt close");
            tokio::time::timeout(
                Duration::from_secs(5),
                listener1.wait_until(|evs| {
                    evs.iter().any(|e| {
                        e.thread_id == t_close
                            && matches!(
                                e.payload,
                                RuntimeEventPayload::CommitPersisted {
                                    persisted_watermark: Some(EntryId(2)),
                                    ..
                                }
                            )
                    })
                }),
            )
            .await
            .expect("t_close settled & committed");

            let cp_before_close = store1
                .load_checkpoint()
                .unwrap()
                .unwrap()
                .counters
                .next_checkpoint_id;
            host1
                .submit_command(RuntimeCommand::CloseThread(
                    agentkit_runtime_core::CloseThreadCommand {
                        command_id: CommandId::new("cl-clean"),
                        thread_id: t_close.clone(),
                    },
                ))
                .await
                .expect("clean close");
            tokio::time::timeout(
                Duration::from_secs(5),
                listener1.wait_until(|evs| {
                    evs.iter().any(|e| {
                        matches!(
                            e.payload,
                            RuntimeEventPayload::CommitPersisted { checkpoint_id, .. }
                                if checkpoint_id.0 >= cp_before_close
                        )
                    })
                }),
            )
            .await
            .expect("clean CloseThread snapshot-only checkpoint must commit");

            // 2) Start t_abort (blocks in AwaitModel) -> wait for user prompt commit -> Abort!
            host1
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p-abort"),
                    t_abort.clone(),
                    "abort in await_model",
                )))
                .await
                .expect("prompt abort");
            abort_started.notified().await;
            tokio::time::timeout(
                Duration::from_secs(5),
                listener1.wait_until(|evs| {
                    evs.iter().any(|e| {
                        e.thread_id == t_abort
                            && matches!(e.payload, RuntimeEventPayload::CommitPersisted { .. })
                    })
                }),
            )
            .await
            .expect("t_abort prompt persisted");

            let cp_before_abort = store1
                .load_checkpoint()
                .unwrap()
                .unwrap()
                .counters
                .next_checkpoint_id;
            host1
                .submit_command(RuntimeCommand::Abort(agentkit_runtime_core::AbortCommand {
                    command_id: CommandId::new("ab-1"),
                    thread_id: t_abort.clone(),
                    reason: Some("cancelled by user".to_string()),
                }))
                .await
                .expect("abort");
            tokio::time::timeout(
                Duration::from_secs(5),
                listener1.wait_until(|evs| {
                    evs.iter().any(|e| {
                        matches!(
                            e.payload,
                            RuntimeEventPayload::CommitPersisted { checkpoint_id, .. }
                                if checkpoint_id.0 >= cp_before_abort
                        )
                    })
                }),
            )
            .await
            .expect("Abort snapshot-only checkpoint must commit");

            // 3) Start t_err (fatal auth error in AwaitModel) -> must persist Errored/Failed!
            host1
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p-err"),
                    t_err.clone(),
                    "trigger fatal auth error",
                )))
                .await
                .expect("prompt err");
            tokio::time::timeout(
                Duration::from_secs(5),
                listener1.wait_until(|evs| {
                    evs.iter().any(|e| {
                        e.thread_id == t_err
                            && matches!(
                                e.payload,
                                RuntimeEventPayload::RunSettled {
                                    outcome: RunOutcome::Failed { .. }
                                }
                            )
                    })
                }),
            )
            .await
            .expect("t_err settled Failed");

            // Wait until the SQLite checkpoint reflects t_err == Errored & active_run == None.
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(cp) = store1.load_checkpoint().unwrap()
                    && cp
                        .threads
                        .iter()
                        .find(|t| t.thread_id == t_err)
                        .is_some_and(|t| {
                            t.status == ThreadStatus::Errored && t.active_run.is_none()
                        })
                {
                    break;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "fatal ModelErr snapshot-only checkpoint must commit"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            // Also seed an unattached root thread (parent_thread_id == None) in SQLite to prove
            // Host::restore NEVER deletes unattached root threads via scan_orphan_threads!
            store1
                .create_thread(
                    OwnerEpoch(1),
                    &StoredThread {
                        thread_id: unattached_root.clone(),
                        parent_thread_id: None,
                        leaf_id: None,
                        persisted_watermark: None,
                        entries: Vec::new(),
                    },
                )
                .expect("seed unattached root");

            abort_release.notify_one();
            // Simulate hard crash (drop host1 without graceful shutdown).
            drop(host1);
            drop(store1);
        }

        // Reopen SQLite and restore -> verify ALL 3 terminal states persisted accurately!
        let store2 = Arc::new(SqliteStore::open(db.path()).expect("reopen sqlite 2"));
        let mut cfg2 = HostConfig::new(OwnerEpoch(2));
        cfg2.clock = Some(Arc::new(ManualClock::new(100)));
        let (host2, restore_out) = Host::restore(
            rt_cfg,
            Arc::clone(&store2) as Arc<dyn Store>,
            Arc::new(ScriptedModelProvider::new(vec![])),
            cfg2,
            RestorePolicy::PreserveValidApprovals,
        )
        .await
        .expect("restore 2");

        // Unattached root thread MUST NOT have been targeted by DeleteThread!
        assert!(
            !restore_out.operations.iter().any(
                |op| matches!(op, Operation::DeleteThread(d) if d.thread_id == unattached_root)
            )
        );
        assert!(store2.load_thread(&unattached_root).unwrap().is_some());

        let v_close = host2.inspect_thread(t_close).await.unwrap().unwrap();
        assert_eq!(
            v_close.status,
            ThreadStatus::Closed,
            "clean CloseThread MUST NOT resurrect as Idle after reopen"
        );

        let v_abort = host2.inspect_thread(t_abort).await.unwrap().unwrap();
        assert_eq!(v_abort.status, ThreadStatus::Idle);
        assert!(
            matches!(v_abort.last_run_outcome, Some(RunOutcome::Aborted { .. })),
            "Abort in AwaitModel MUST NOT resurrect as Interrupted, got {:?}",
            v_abort.last_run_outcome
        );

        let v_err = host2.inspect_thread(t_err).await.unwrap().unwrap();
        assert_eq!(v_err.status, ThreadStatus::Errored);
        assert!(
            matches!(v_err.last_run_outcome, Some(RunOutcome::Failed { .. })),
            "Fatal ModelErr in AwaitModel MUST NOT resurrect as Interrupted, got {:?}",
            v_err.last_run_outcome
        );

        host2.shutdown().await.expect("shutdown 2");
    }

    // Part B: Double crash right after Host::restore on quiescent WaitingApproval ->
    //         second restore MUST advance to RuntimeIncarnation(3) with strictly newer OperationId!
    {
        let db = TempSqliteDb::new("double-crash-after-restore");
        let mut rt_cfg = RuntimeConfig::new(SessionId::new("sess-double-crash"));
        rt_cfg.tools = vec![non_read_only_tool("deploy")];
        rt_cfg.default_approval_timeout_ms = Some(60_000);
        let root = ThreadId::new("root");

        let op_id_life1;
        // Process life 1: enter quiescent WaitingApproval and crash.
        {
            let store1 = Arc::new(SqliteStore::open(db.path()).expect("open 1"));
            let rt1 = Runtime::new(rt_cfg.clone(), LogicalTime::from_millis(0)).expect("rt1");
            let appr1 = Arc::new(RecordingApprovalHandler::new());
            let mut cfg1 = HostConfig::new(OwnerEpoch(1));
            cfg1.clock = Some(Arc::new(ManualClock::new(10)));
            cfg1.tool_authorizer = Some(Arc::new(ScriptedAuthorizer::require_approval(
                "pol-v1", 60_000,
            )));
            cfg1.tool_runner = Some(Arc::new(RecordingToolRunner::new(json!({}))));
            cfg1.approval_handler = Some(Arc::clone(&appr1) as Arc<dyn ApprovalHandler>);

            let host1 = Host::spawn(
                rt1,
                Arc::clone(&store1) as Arc<dyn Store>,
                Arc::new(ScriptedModelProvider::new(vec![assistant_tool_call(
                    "c-deploy",
                    "deploy",
                    json!({"env": "prod"}),
                )])),
                cfg1,
            );
            host1
                .attach_thread(AttachThreadSpec::new(
                    root.clone(),
                    PersistenceMode::Durable,
                ))
                .await
                .expect("attach");
            host1
                .submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "deploy",
                )))
                .await
                .expect("prompt");
            tokio::time::timeout(Duration::from_secs(5), appr1.wait_for_count(1))
                .await
                .expect("life 1 approval requested");
            op_id_life1 = appr1.requests()[0].operation_id;
            drop(host1);
            drop(store1);
        }

        // Process life 2: Host::restore -> RuntimeIncarnation(2) & new RequestApproval op_id_life2,
        // wait for restore's snapshot-only checkpoint commit, then crash AGAIN with zero user actions!
        let op_id_life2;
        {
            let store2 = Arc::new(SqliteStore::open(db.path()).expect("open 2"));
            let appr2 = Arc::new(RecordingApprovalHandler::new());
            let listener2 = Arc::new(RecordingEventListener::new());
            let mut cfg2 = HostConfig::new(OwnerEpoch(2));
            cfg2.clock = Some(Arc::new(ManualClock::new(100)));
            cfg2.tool_runner = Some(Arc::new(RecordingToolRunner::new(json!({}))));
            cfg2.approval_handler = Some(Arc::clone(&appr2) as Arc<dyn ApprovalHandler>);
            cfg2.event_listeners
                .push(Arc::clone(&listener2) as Arc<dyn EventListener>);

            let (host2, _out2) = Host::restore(
                rt_cfg.clone(),
                Arc::clone(&store2) as Arc<dyn Store>,
                Arc::new(ScriptedModelProvider::new(vec![])),
                cfg2,
                RestorePolicy::PreserveValidApprovals,
            )
            .await
            .expect("restore life 2");

            assert_eq!(
                host2.inspect_graph().await.unwrap().runtime_incarnation,
                RuntimeIncarnation(2)
            );
            tokio::time::timeout(Duration::from_secs(5), appr2.wait_for_count(1))
                .await
                .expect("life 2 approval re-emitted");
            op_id_life2 = appr2.requests()[0].operation_id;
            assert!(op_id_life2 > op_id_life1);

            // Wait for life 2's snapshot-only restore checkpoint to commit to SQLite!
            tokio::time::timeout(
                Duration::from_secs(5),
                listener2.wait_until(|evs| {
                    evs.iter()
                        .any(|e| matches!(e.payload, RuntimeEventPayload::CommitPersisted { .. }))
                }),
            )
            .await
            .expect("restore life 2 MUST immediately commit checkpoint to SQLite");

            // Crash 2 (drop without shutdown or user interaction)!
            drop(host2);
            drop(store2);
        }

        // Process life 3: Host::restore MUST advance to RuntimeIncarnation(3) and strictly newer op_id_life3!
        let store3 = Arc::new(SqliteStore::open(db.path()).expect("open 3"));
        let appr3 = Arc::new(RecordingApprovalHandler::new());
        let mut cfg3 = HostConfig::new(OwnerEpoch(3));
        cfg3.clock = Some(Arc::new(ManualClock::new(200)));
        cfg3.tool_runner = Some(Arc::new(RecordingToolRunner::new(json!({}))));
        cfg3.approval_handler = Some(Arc::clone(&appr3) as Arc<dyn ApprovalHandler>);

        let (host3, _out3) = Host::restore(
            rt_cfg,
            Arc::clone(&store3) as Arc<dyn Store>,
            Arc::new(ScriptedModelProvider::new(vec![])),
            cfg3,
            RestorePolicy::PreserveValidApprovals,
        )
        .await
        .expect("restore life 3");

        assert_eq!(
            host3.inspect_graph().await.unwrap().runtime_incarnation,
            RuntimeIncarnation(3),
            "second crash after restore MUST advance to RuntimeIncarnation(3), never re-issue 2"
        );
        tokio::time::timeout(Duration::from_secs(5), appr3.wait_for_count(1))
            .await
            .expect("life 3 approval re-emitted");
        let op_id_life3 = appr3.requests()[0].operation_id;
        assert!(
            op_id_life3 > op_id_life2,
            "life 3 approval OperationId ({op_id_life3}) must be strictly greater than life 2 ({op_id_life2})"
        );

        host3.shutdown().await.expect("shutdown 3");
    }
}
