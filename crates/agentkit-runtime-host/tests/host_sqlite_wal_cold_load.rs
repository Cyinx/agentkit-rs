use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, ApprovalResolutionOutcome, AttachThreadSpec, CanonicalMessage,
    CheckpointId, CloseThreadCommand, ColdThreadSpec, CommandId, ContentBlock, CoreError, EntryId,
    LogicalTime, MessageRole, ModelResponse, OperationError, OperationErrorKind, PersistenceMode,
    PromptCommand, RequestApprovalOperation, ResolveApprovalCommand, RunModelOperation, RunOutcome,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload,
    SessionId, SetSystemPromptCommand, StorageFailureKind, SystemPrompt, ThreadId, ThreadStatus,
    ToolAuthorizationDecision, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind,
};
use agentkit_runtime_host::{
    ApprovalHandler, BoxFuture, Host, HostConfig, HostError, ModelExecutionContext,
    ModelExecutionOutput, ModelProvider, ShutdownMode, ShutdownOutcome, ToolAuthorizationContext,
    ToolAuthorizer, ToolExecutionContext, ToolRunner,
};
use agentkit_runtime_store::{
    CommitExtension, CommitReceipt, OwnerEpoch, SqliteStore, Store, StoreError, StoredThread,
};
use serde_json::{Value, json};
use tokio::sync::{broadcast, mpsc};

struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("agentkit-host-wal-{pid}-{seq}-{label}"));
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

/// Thin external Store edge wrapper delegating 100% of calls to a real `SqliteStore` while
/// recording call counts, observed `OwnerEpoch`s, and optionally injecting `Transient` failures.
struct ObservingSqliteStore {
    inner: SqliteStore,
    commit_calls: AtomicUsize,
    load_thread_calls: AtomicUsize,
    observed_epochs: Mutex<Vec<OwnerEpoch>>,
    fail_commits_remaining: Mutex<usize>,
}

impl ObservingSqliteStore {
    fn open(path: &Path) -> Arc<Self> {
        Arc::new(Self {
            inner: SqliteStore::open(path).expect("open sqlite store"),
            commit_calls: AtomicUsize::new(0),
            load_thread_calls: AtomicUsize::new(0),
            observed_epochs: Mutex::new(Vec::new()),
            fail_commits_remaining: Mutex::new(0),
        })
    }

    fn inject_transient_commit_failures(&self, count: usize) {
        *self.fail_commits_remaining.lock().expect("lock") = count;
    }

    fn commit_calls(&self) -> usize {
        self.commit_calls.load(Ordering::SeqCst)
    }

    fn load_thread_calls(&self) -> usize {
        self.load_thread_calls.load(Ordering::SeqCst)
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
        let should_fail = {
            let mut rem = self.fail_commits_remaining.lock().expect("lock");
            if *rem > 0 {
                *rem -= 1;
                true
            } else {
                false
            }
        };
        if should_fail {
            return Err(StoreError::Transient {
                message: "injected sqlite transient busy".to_string(),
            });
        }
        self.inner.commit_batch(owner_epoch, batch, extension)
    }

    fn load_checkpoint(
        &self,
    ) -> Result<Option<agentkit_runtime_core::RuntimeSnapshot>, StoreError> {
        self.inner.load_checkpoint()
    }

    fn load_thread(&self, thread_id: &ThreadId) -> Result<Option<StoredThread>, StoreError> {
        self.load_thread_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.load_thread(thread_id)
    }

    fn create_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread: &StoredThread,
    ) -> Result<(), StoreError> {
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
// Test 1: Full E2E Host + Real Temp-File SqliteStore WAL + Approval + OwnerEpoch
// ---------------------------------------------------------------------------

struct ShellModelProvider {
    calls: AtomicUsize,
}

impl ModelProvider for ShellModelProvider {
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
                        call_id: ToolCallId::new("call_sqlite_shell"),
                        name: "shell".to_string(),
                        arguments: json!({"cmd": "cargo check"}),
                        extra: BTreeMap::new(),
                    }])),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "sqlite wal flow settled",
                    ))),
                }
            }
        })
    }
}

struct RequireApprovalAuthorizer;

impl ToolAuthorizer for RequireApprovalAuthorizer {
    fn authorize_tool(
        &self,
        op: agentkit_runtime_core::AuthorizeToolOperation,
        _ctx: ToolAuthorizationContext,
    ) -> BoxFuture<'_, Result<ToolAuthorizationDecision, OperationError>> {
        Box::pin(async move {
            let canonical = json!({
                "cmd": op.raw_arguments["cmd"],
                "cwd": "/workspace/repo",
            });
            Ok(
                ToolAuthorizationDecision::require_approval(canonical, "pol-sqlite-v1")
                    .expect("require_approval")
                    .with_target_scope("shell:/workspace/repo")
                    .with_approval_timeout_ms(60_000),
            )
        })
    }
}

struct WalVerifyingApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
    db_path: PathBuf,
    verified_on_disk: Arc<AtomicBool>,
}

impl ApprovalHandler for WalVerifyingApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        // Prove Crash Point 6/7 WAL barrier on REAL SQLite disk BEFORE presenting approval!
        let reader = SqliteStore::open(&self.db_path).expect("reopen sqlite reader");
        let stored = reader
            .load_thread(&op.thread_id)
            .expect("load_thread")
            .expect("thread MUST already exist on disk before RequestApproval fires");
        let has_approval_requested = stored.entries.iter().any(|e| {
            matches!(
                &e.kind,
                TranscriptEntryKind::ApprovalRequested {
                    operation_id,
                    call_id,
                    policy_version,
                    ..
                } if *operation_id == op.operation_id
                    && call_id == &op.call_id
                    && policy_version == "pol-sqlite-v1"
            )
        });
        assert!(
            has_approval_requested,
            "WAL barrier violated: ApprovalRequested MUST be committed to SQLite before RequestApproval!"
        );
        self.verified_on_disk.store(true, Ordering::SeqCst);
        let _ = self.tx.send(op);
    }
}

struct WalVerifyingToolRunner {
    db_path: PathBuf,
    verified_on_disk: Arc<AtomicBool>,
    exec_count: Arc<AtomicUsize>,
}

impl ToolRunner for WalVerifyingToolRunner {
    fn run_tool(
        &self,
        op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let db_path = self.db_path.clone();
        let verified = Arc::clone(&self.verified_on_disk);
        let exec_count = Arc::clone(&self.exec_count);
        Box::pin(async move {
            exec_count.fetch_add(1, Ordering::SeqCst);
            // Prove Crash Point 1 & 7 WAL barrier on REAL SQLite disk BEFORE tool executes!
            let reader = SqliteStore::open(&db_path).expect("reopen sqlite reader");
            let stored = reader
                .load_thread(&op.thread_id)
                .expect("load_thread")
                .expect("thread MUST already exist on disk before RunTool fires");
            let has_approval_resolved = stored.entries.iter().any(|e| {
                matches!(
                    &e.kind,
                    TranscriptEntryKind::ApprovalResolved {
                        call_id,
                        outcome: ApprovalResolutionOutcome::Approved,
                        ..
                    } if call_id == &op.call_id
                )
            });
            let has_tool_started = stored.entries.iter().any(|e| {
                matches!(
                    &e.kind,
                    TranscriptEntryKind::ToolStarted {
                        call_id,
                        read_only: false,
                        ..
                    } if call_id == &op.call_id
                )
            });
            assert!(
                has_approval_resolved && has_tool_started,
                "WAL barrier violated: approval_resolved + tool_started MUST be committed to SQLite before non-read_only RunTool! entries={:?}",
                stored.entries
            );
            verified.store(true, Ordering::SeqCst);
            Ok(json!({"exit_code": 0}))
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_e2e_prompt_authorize_wal_approval_resolve_wal_run_tool_graceful_shutdown_and_epoch()
 {
    let tmp = TempSqliteDb::new("full-e2e");
    let store = ObservingSqliteStore::open(tmp.path());

    let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-e2e-wal"));
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).expect("runtime");

    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();
    let approval_wal_verified = Arc::new(AtomicBool::new(false));
    let tool_wal_verified = Arc::new(AtomicBool::new(false));
    let tool_exec_count = Arc::new(AtomicUsize::new(0));

    let mut host_config = HostConfig::new(OwnerEpoch(7));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer));
    host_config.approval_handler = Some(Arc::new(WalVerifyingApprovalHandler {
        tx: appr_tx,
        db_path: tmp.path().to_path_buf(),
        verified_on_disk: Arc::clone(&approval_wal_verified),
    }));
    host_config.tool_runner = Some(Arc::new(WalVerifyingToolRunner {
        db_path: tmp.path().to_path_buf(),
        verified_on_disk: Arc::clone(&tool_wal_verified),
        exec_count: Arc::clone(&tool_exec_count),
    }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(ShellModelProvider {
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

    let cmd = CommandId::new("cmd-sqlite-e2e");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "run cargo check",
    )))
    .await
    .expect("prompt");

    // 1. ApprovalHandler receives RequestApproval ONLY AFTER ApprovalRequested hit SQLite disk!
    let req = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("timeout waiting for approval")
        .expect("channel open");
    assert!(approval_wal_verified.load(Ordering::SeqCst));
    assert_eq!(tool_exec_count.load(Ordering::SeqCst), 0);

    // 2. Approve via ResolveApproval -> ToolRunner runs ONLY AFTER ApprovalResolved + ToolStarted hit SQLite!
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("cmd-approve"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id,
        args_hash: req.args_hash,
        policy_version: req.policy_version,
        decision: ApprovalDecision::Approve,
        reason: Some("approved in e2e".to_string()),
    }))
    .await
    .expect("approve");

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert!(tool_wal_verified.load(Ordering::SeqCst));
    assert_eq!(tool_exec_count.load(Ordering::SeqCst), 1);

    // 3. Graceful shutdown commits final batch cleanly.
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert!(!report.owner_fenced);
    assert!(report.uncommitted_dirty_cuts.is_empty());
    assert!(report.last_committed_checkpoint_id.is_some());

    // 4. Verify OwnerEpoch(7) was threaded to EVERY SQLite commit_batch call.
    let epochs = store.observed_epochs();
    assert!(!epochs.is_empty());
    assert!(epochs.iter().all(|&e| e == OwnerEpoch(7)));

    // 5. Reopen SQLite from disk and verify durable entries, checkpoint, and OwnerEpoch fencing!
    drop(store);
    let reopened = SqliteStore::open(tmp.path()).expect("reopen sqlite");
    assert_eq!(reopened.journal_mode().unwrap().to_lowercase(), "wal");
    let stored = reopened
        .load_thread(&root)
        .expect("load_thread")
        .expect("thread persisted");
    assert_eq!(stored.entries.len(), 7);
    assert_eq!(stored.leaf_id, stored.persisted_watermark);
    assert_eq!(stored.leaf_id, Some(EntryId(7)));

    let checkpoint = reopened
        .load_checkpoint()
        .expect("load_checkpoint")
        .expect("checkpoint persisted");
    assert_eq!(checkpoint.session_id, SessionId::new("sqlite-e2e-wal"));
    assert!(!checkpoint.owner_fenced);

    // Proving SQLite persisted OwnerEpoch(7) floor: writing with OwnerEpoch(6) MUST fail with StaleOwnerEpoch!
    let stale_err = reopened
        .delete_thread(OwnerEpoch(6), &ThreadId::new("nonexistent"))
        .expect_err("epoch 6 must be fenced by epoch 7 in SQLite");
    assert!(matches!(
        stale_err,
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(7),
            provided: OwnerEpoch(6),
        }
    ));
}

// ---------------------------------------------------------------------------
// Test 2: Real SqliteStore StaleOwnerEpoch -> OwnerFenced (Graceful & Forced)
// ---------------------------------------------------------------------------

struct SimpleModelProvider;

impl ModelProvider for SimpleModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "ok",
                ))),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_stale_owner_epoch_never_retries_fences_runtime_and_reports_owner_fenced_on_graceful_and_forced_shutdown()
 {
    for mode in [ShutdownMode::Graceful, ShutdownMode::Forced] {
        let tmp = TempSqliteDb::new(if mode == ShutdownMode::Graceful {
            "fenced-graceful"
        } else {
            "fenced-forced"
        });
        // Another daemon writes to the same SQLite DB with OwnerEpoch(5).
        {
            let other_store = SqliteStore::open(tmp.path()).expect("open other");
            let other_rt = Runtime::new(
                RuntimeConfig::new(SessionId::new("sqlite-fenced")),
                LogicalTime::from_millis(0),
            )
            .unwrap();
            other_store
                .commit_batch(
                    OwnerEpoch(5),
                    &agentkit_runtime_core::CommitBatch {
                        checkpoint_id: CheckpointId(1),
                        dirty_cuts: Vec::new(),
                        snapshot: other_rt.snapshot(),
                    },
                    None,
                )
                .expect("epoch 5 commit");
        }

        let store = ObservingSqliteStore::open(tmp.path());
        let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-fenced"));
        rt_config.max_persist_retries = 4; // MUST NOT retry on StaleOwnerEpoch!
        let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();

        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::new(SimpleModelProvider),
            HostConfig::new(OwnerEpoch(1)),
        );
        let mut events = host.subscribe_events();

        let root = ThreadId::new("root");
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .expect("attach");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-stale"),
            root.clone(),
            "hit stale epoch on sqlite",
        )))
        .await
        .expect("submit");

        // Wait for OwnerFenced event.
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let ev = events.recv().await.expect("event stream");
                if matches!(ev.payload, RuntimeEventPayload::OwnerFenced { .. }) {
                    break;
                }
            }
        })
        .await
        .expect("expected OwnerFenced event");

        // Exactly ONE commit attempt hit SQLite (ZERO retries!).
        assert_eq!(store.commit_calls(), 1);
        assert!(host.inspect_graph().await.unwrap().owner_fenced);

        // New mutating commands / attaches MUST be rejected immediately with CoreError::OwnerFenced!
        assert!(matches!(
            host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-after-fence"),
                root.clone(),
                "rejected",
            )))
            .await,
            Err(HostError::Core(CoreError::OwnerFenced))
        ));
        assert!(matches!(
            host.attach_thread(AttachThreadSpec::new(
                ThreadId::new("extra"),
                PersistenceMode::Ephemeral,
            ))
            .await,
            Err(HostError::Core(CoreError::OwnerFenced))
        ));
        assert!(matches!(
            host.register_cold_thread(ColdThreadSpec {
                thread_id: ThreadId::new("extra-cold"),
                parent_thread_id: None,
                persisted_watermark: None,
                leaf_id: None,
            })
            .await,
            Err(HostError::Core(CoreError::OwnerFenced))
        ));

        let report = match mode {
            ShutdownMode::Graceful => host
                .shutdown_graceful(Duration::from_secs(2))
                .await
                .expect("graceful report"),
            ShutdownMode::Forced => host.shutdown_forced().await.expect("forced report"),
            _ => unreachable!(),
        };
        assert_eq!(report.mode, mode);
        assert!(report.owner_fenced);
        assert!(!report.all_durable_committed);
        assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
        assert_eq!(report.uncommitted_dirty_cuts[0].thread_id, root);
        if mode == ShutdownMode::Graceful {
            assert_eq!(report.outcome, ShutdownOutcome::OwnerFenced);
        } else {
            assert_eq!(report.outcome, ShutdownOutcome::Forced);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3: Real SqliteStore Transient Persist Retries (Recovery & Exhaustion)
// ---------------------------------------------------------------------------

struct SingleWriteToolProvider {
    calls: AtomicUsize,
}

impl ModelProvider for SingleWriteToolProvider {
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
                        call_id: ToolCallId::new("c_write_retry"),
                        name: "write_file".to_string(),
                        arguments: json!({"path": "out.txt"}),
                        extra: BTreeMap::new(),
                    }])),
                }
            } else {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "write complete",
                    ))),
                }
            }
        })
    }
}

struct CountingWriteToolRunner {
    runs: Arc<AtomicUsize>,
}

impl ToolRunner for CountingWriteToolRunner {
    fn run_tool(
        &self,
        _op: RunToolOperation,
        _ctx: ToolExecutionContext,
    ) -> BoxFuture<'_, Result<Value, OperationError>> {
        let runs = Arc::clone(&self.runs);
        Box::pin(async move {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(json!({"ok": true}))
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_transient_persist_retries_recover_within_cap_and_fail_honestly_when_exhausted()
{
    // Part A: 2 transient errors with max_persist_retries = 2 -> retries via next_wakeup and succeeds!
    {
        let tmp = TempSqliteDb::new("transient-recover");
        let store = ObservingSqliteStore::open(tmp.path());
        store.inject_transient_commit_failures(2);

        let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-transient-ok"));
        rt_config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
        rt_config.max_persist_retries = 2;
        rt_config.persist_retry_initial_backoff_ms = Some(10);
        rt_config.persist_retry_max_backoff_ms = Some(50);
        rt_config.tools = vec![ToolSpec {
            name: "write_file".to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        }];
        let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();

        let tool_runs = Arc::new(AtomicUsize::new(0));
        let mut host_config = HostConfig::new(OwnerEpoch(1));
        host_config.tool_runner = Some(Arc::new(CountingWriteToolRunner {
            runs: Arc::clone(&tool_runs),
        }));

        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::new(SingleWriteToolProvider {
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
        .unwrap();

        let cmd = CommandId::new("p-recover");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd.clone(),
            root.clone(),
            "write with retries",
        )))
        .await
        .unwrap();

        let (outcome, observed) = wait_for_run_settled(&mut events, &root, &cmd).await;
        assert!(matches!(outcome, RunOutcome::Settled { .. }));
        assert_eq!(tool_runs.load(Ordering::SeqCst), 1);
        assert!(observed.iter().any(|ev| matches!(
            ev.payload,
            RuntimeEventPayload::PersistRetryScheduled { .. }
        )));

        let report = host.shutdown().await.unwrap();
        assert_eq!(report.outcome, ShutdownOutcome::Clean);
        assert!(report.all_durable_committed);
        assert!(store.commit_calls() >= 3);
    }

    // Part B: Persistent transient errors exceeding max_persist_retries = 2 ->
    // settles Run as Failed(PersistenceFailed) + ThreadStatus::Errored, tool NEVER executes,
    // and ShutdownReport exposes IncompletePersist + preserved DirtyCut!
    {
        let tmp = TempSqliteDb::new("transient-exhaust");
        let store = ObservingSqliteStore::open(tmp.path());
        store.inject_transient_commit_failures(100);

        let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-transient-exhaust"));
        rt_config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
        rt_config.max_persist_retries = 2;
        rt_config.persist_retry_initial_backoff_ms = Some(10);
        rt_config.persist_retry_max_backoff_ms = Some(50);
        rt_config.tools = vec![ToolSpec {
            name: "write_file".to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        }];
        let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();

        let tool_runs = Arc::new(AtomicUsize::new(0));
        let mut host_config = HostConfig::new(OwnerEpoch(1));
        host_config.tool_runner = Some(Arc::new(CountingWriteToolRunner {
            runs: Arc::clone(&tool_runs),
        }));

        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::new(SingleWriteToolProvider {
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
        .unwrap();

        let cmd = CommandId::new("p-exhaust");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd.clone(),
            root.clone(),
            "will exhaust persist retries",
        )))
        .await
        .unwrap();

        let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
        match outcome {
            RunOutcome::Failed { error } => {
                assert_eq!(error.code, "persistence_failed");
                assert_eq!(
                    error.kind,
                    OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::PersistenceFailed
                    }
                );
            }
            other => panic!("expected RunOutcome::Failed(PersistenceFailed), got {other:?}"),
        }
        // WAL barrier prevented non-read_only tool from EVER running!
        assert_eq!(tool_runs.load(Ordering::SeqCst), 0);
        assert_eq!(store.commit_calls(), 3); // 1 initial attempt + 2 retries.

        let view = host.inspect_thread(root.clone()).await.unwrap().unwrap();
        assert_eq!(view.status, ThreadStatus::Errored);

        let report = host.shutdown().await.unwrap();
        assert_eq!(report.outcome, ShutdownOutcome::IncompletePersist);
        assert!(!report.all_durable_committed);
        assert!(!report.owner_fenced);
        assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
        assert_eq!(report.uncommitted_dirty_cuts[0].thread_id, root);
    }
}

// ---------------------------------------------------------------------------
// Test 4: Real SqliteStore Cold Load via HostHandle::register_cold_thread
// ---------------------------------------------------------------------------

struct HistoryCapturingProvider {
    seen_messages: Arc<Mutex<Vec<CanonicalMessage>>>,
    seen_system_prompt: Arc<Mutex<Option<SystemPrompt>>>,
}

impl ModelProvider for HistoryCapturingProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        *self.seen_messages.lock().expect("lock") = op.messages;
        *self.seen_system_prompt.lock().expect("lock") = op.system_prompt;
        Box::pin(async {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "continued seamlessly after cold load",
                ))),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_cold_load_hydrates_prior_history_and_commits_new_turn_contiguously() {
    let tmp = TempSqliteDb::new("cold-load");
    let root = ThreadId::new("cold-thread-1");
    let prior_sp = SystemPrompt::with_version("hydrated sqlite prompt", 2);

    // Seed real SQLite file with an existing persisted thread (entries 1..=3).
    {
        let seed_store = SqliteStore::open(tmp.path()).expect("open seed sqlite");
        let stored = StoredThread {
            thread_id: root.clone(),
            parent_thread_id: None,
            leaf_id: Some(EntryId(3)),
            persisted_watermark: Some(EntryId(3)),
            entries: vec![
                TranscriptEntry {
                    entry_id: EntryId(1),
                    parent_entry_id: None,
                    logical_time: LogicalTime::from_millis(10),
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::SystemPrompt {
                        system_prompt: prior_sp.clone(),
                    },
                },
                TranscriptEntry {
                    entry_id: EntryId(2),
                    parent_entry_id: Some(EntryId(1)),
                    logical_time: LogicalTime::from_millis(20),
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::Message {
                        message: CanonicalMessage::text(MessageRole::User, "hello sqlite"),
                    },
                },
                TranscriptEntry {
                    entry_id: EntryId(3),
                    parent_entry_id: Some(EntryId(2)),
                    logical_time: LogicalTime::from_millis(30),
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::Message {
                        message: CanonicalMessage::text(MessageRole::Assistant, "hi from disk"),
                    },
                },
            ],
        };
        seed_store
            .create_thread(OwnerEpoch(1), &stored)
            .expect("seed create_thread");
    }

    // Reopen SQLite in a fresh Host with OwnerEpoch(2) and register thread cold!
    let store = ObservingSqliteStore::open(tmp.path());
    let runtime = Runtime::new(
        RuntimeConfig::new(SessionId::new("sqlite-cold-load")),
        LogicalTime::from_millis(100),
    )
    .unwrap();
    let seen_messages = Arc::new(Mutex::new(Vec::new()));
    let seen_system_prompt = Arc::new(Mutex::new(None));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(HistoryCapturingProvider {
            seen_messages: Arc::clone(&seen_messages),
            seen_system_prompt: Arc::clone(&seen_system_prompt),
        }),
        HostConfig::new(OwnerEpoch(2)),
    );
    let mut events = host.subscribe_events();

    let cold_view = host
        .register_cold_thread(ColdThreadSpec {
            thread_id: root.clone(),
            parent_thread_id: None,
            persisted_watermark: Some(EntryId(3)),
            leaf_id: Some(EntryId(3)),
        })
        .await
        .expect("register cold thread");
    assert!(!cold_view.loaded);
    assert_eq!(cold_view.status, ThreadStatus::Idle);
    assert_eq!(store.load_thread_calls(), 0);

    // Submit Prompt -> triggers Loading + Operation::LoadThread -> hydrates from SQLite -> runs model!
    let cmd = CommandId::new("p-cold-e2e");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "what did we discuss earlier?",
    )))
    .await
    .expect("submit prompt");

    let (outcome, observed) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert_eq!(store.load_thread_calls(), 1);
    assert!(observed.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::ThreadLoaded {
            entry_count: 3,
            leaf_id: Some(EntryId(3)),
            persisted_watermark: Some(EntryId(3)),
        }
    )));

    // Model received full hydrated SystemPrompt + prior history + new prompt!
    assert_eq!(*seen_system_prompt.lock().expect("lock"), Some(prior_sp));
    let msgs = seen_messages.lock().expect("lock").clone();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, MessageRole::System);
    assert_eq!(msgs[1].content, vec![ContentBlock::text("hello sqlite")]);
    assert_eq!(msgs[2].content, vec![ContentBlock::text("hi from disk")]);
    assert_eq!(
        msgs[3].content,
        vec![ContentBlock::text("what did we discuss earlier?")]
    );

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);

    // Verify SQLite now holds all 5 contiguous entries (1..=5) with unbroken parent links!
    drop(store);
    let reopened = SqliteStore::open(tmp.path()).expect("reopen sqlite");
    let persisted = reopened
        .load_thread(&root)
        .expect("load_thread")
        .expect("persisted thread");
    assert_eq!(persisted.entries.len(), 5);
    assert_eq!(persisted.leaf_id, Some(EntryId(5)));
    assert_eq!(persisted.persisted_watermark, Some(EntryId(5)));
    for (idx, entry) in persisted.entries.iter().enumerate() {
        let expected_id = EntryId((idx + 1) as u64);
        let expected_parent = if idx == 0 {
            None
        } else {
            Some(EntryId(idx as u64))
        };
        assert_eq!(entry.entry_id, expected_id);
        assert_eq!(entry.parent_entry_id, expected_parent);
    }
}

// ---------------------------------------------------------------------------
// Test 5: Ephemeral Thread on Host + Real SqliteStore -> ZERO Store Writes/Loads
// ---------------------------------------------------------------------------

struct ChannelApprovalHandler {
    tx: mpsc::UnboundedSender<RequestApprovalOperation>,
}

impl ApprovalHandler for ChannelApprovalHandler {
    fn on_approval_requested(&self, op: RequestApprovalOperation) {
        let _ = self.tx.send(op);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_ephemeral_thread_performs_zero_store_commits_and_zero_loads() {
    let tmp = TempSqliteDb::new("ephemeral-zero");
    let store = ObservingSqliteStore::open(tmp.path());

    let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-ephemeral-zero"));
    rt_config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();

    let (appr_tx, mut appr_rx) = mpsc::unbounded_channel();
    let tool_runs = Arc::new(AtomicUsize::new(0));
    let mut host_config = HostConfig::new(OwnerEpoch(1));
    host_config.tool_authorizer = Some(Arc::new(RequireApprovalAuthorizer));
    host_config.approval_handler = Some(Arc::new(ChannelApprovalHandler { tx: appr_tx }));
    host_config.tool_runner = Some(Arc::new(CountingWriteToolRunner {
        runs: Arc::clone(&tool_runs),
    }));

    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(ShellModelProvider {
            calls: AtomicUsize::new(0),
        }),
        host_config,
    );
    let mut events = host.subscribe_events();

    let root = ThreadId::new("ephemeral-root");
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .unwrap();
    host.submit_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp"), root.clone(), "ephemeral prompt"),
    ))
    .await
    .unwrap();

    let cmd = CommandId::new("p-eph");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd.clone(),
        root.clone(),
        "run shell ephemerally",
    )))
    .await
    .unwrap();

    let req = tokio::time::timeout(Duration::from_secs(5), appr_rx.recv())
        .await
        .expect("timeout")
        .expect("approval req");
    host.submit_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app-eph"),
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
    .unwrap();

    let (outcome, _) = wait_for_run_settled(&mut events, &root, &cmd).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));
    assert_eq!(tool_runs.load(Ordering::SeqCst), 1);

    let report = host.shutdown().await.unwrap();
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert_eq!(report.last_committed_checkpoint_id, None);
    assert_eq!(
        store.commit_calls(),
        0,
        "Ephemeral thread MUST emit ZERO PersistCommitBatch / Store::commit_batch calls"
    );
    assert_eq!(
        store.load_thread_calls(),
        0,
        "Ephemeral thread MUST emit ZERO LoadThread / Store::load_thread calls"
    );
}

// ---------------------------------------------------------------------------
// Test 6: Host + Real SqliteStore Abort & CloseThread penetration during persist retry backoff
// ---------------------------------------------------------------------------

struct SlowModelProvider {
    started: Arc<tokio::sync::Notify>,
}

impl ModelProvider for SlowModelProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        let started = Arc::clone(&self.started);
        Box::pin(async move {
            started.notify_one();
            ctx.cancel.cancelled().await;
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Err(OperationError::cancelled(
                    "cancelled during persist backoff",
                    agentkit_runtime_core::SideEffectStatus::None,
                )),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_abort_and_close_thread_penetrate_during_persist_retry_backoff() {
    let tmp = TempSqliteDb::new("host-backoff-penetration");
    let store = ObservingSqliteStore::open(tmp.path());
    // Fail the initial persist once, then succeed on the retry after 80ms backoff!
    store.inject_transient_commit_failures(1);

    let mut rt_config = RuntimeConfig::new(SessionId::new("sqlite-backoff-penetration"));
    rt_config.max_persist_retries = 2;
    rt_config.persist_retry_initial_backoff_ms = Some(80);
    let runtime = Runtime::new(rt_config, LogicalTime::from_millis(0)).unwrap();

    let started = Arc::new(tokio::sync::Notify::new());
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(SlowModelProvider {
            started: Arc::clone(&started),
        }),
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();

    let t_abort = ThreadId::new("t-abort");
    let t_close = ThreadId::new("t-close");
    host.attach_thread(AttachThreadSpec::new(
        t_abort.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .unwrap();
    host.attach_thread(AttachThreadSpec::new(
        t_close.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .unwrap();

    let cmd_abort = CommandId::new("p-ab");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_abort.clone(),
        t_abort.clone(),
        "abort me in backoff",
    )))
    .await
    .unwrap();
    let cmd_close = CommandId::new("p-cl");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_close.clone(),
        t_close.clone(),
        "close me in backoff",
    )))
    .await
    .unwrap();

    // Wait until PersistRetryScheduled fires (so both threads are in 80ms retry backoff).
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events.recv().await.expect("event stream");
            if matches!(
                ev.payload,
                RuntimeEventPayload::PersistRetryScheduled { .. }
            ) {
                break;
            }
        }
    })
    .await
    .expect("expected PersistRetryScheduled");

    // Submit Abort and CloseThread DURING backoff — both must penetrate immediately!
    host.submit_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("cmd-abort-now"),
        thread_id: t_abort.clone(),
        reason: Some("aborted during backoff".to_string()),
    }))
    .await
    .expect("Abort must penetrate during backoff");
    host.submit_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cmd-close-now"),
        thread_id: t_close.clone(),
    }))
    .await
    .expect("CloseThread must penetrate during backoff");

    // Wait for retry to succeed and t_close to converge Closing -> Closed!
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let ev = events.recv().await.expect("event stream");
            if ev.thread_id == t_close && matches!(ev.payload, RuntimeEventPayload::ThreadClosed) {
                break;
            }
        }
    })
    .await
    .expect("t_close must converge to Closed once persist retry succeeds");

    assert_eq!(
        host.inspect_thread(t_abort.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Idle
    );
    assert_eq!(
        host.inspect_thread(t_close.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Closed
    );

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
}
