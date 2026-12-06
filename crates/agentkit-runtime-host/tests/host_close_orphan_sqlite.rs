use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CheckpointId, CloseThreadCommand, CommandId, ContentBlock,
    EntryId, LogicalTime, MessageRole, ModelResponse, OperationKind, PersistenceMode,
    PromptCommand, RunModelOperation, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEvent, RuntimeEventPayload, SessionId, TOOL_CLOSE_AGENT, TOOL_SPAWN_AGENT, ThreadId,
    ThreadStatus, ToolAuthorizationMode, ToolCall, ToolCallId,
};
use agentkit_runtime_host::{
    BoxFuture, Host, HostConfig, ModelExecutionContext, ModelExecutionOutput, ModelProvider,
    ShutdownMode, ShutdownOutcome,
};
use agentkit_runtime_store::{
    CommitExtension, CommitReceipt, OwnerEpoch, SqliteStore, Store, StoreError, StoredThread,
};
use serde_json::json;
use tokio::sync::{Notify, broadcast};

struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir =
            std::env::temp_dir().join(format!("agentkit-host-close-orphan-{pid}-{seq}-{label}"));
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

async fn wait_for_thread_closed(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    target: &ThreadId,
) -> RuntimeEvent {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = rx.recv().await.expect("event stream open");
            if &ev.thread_id == target && matches!(ev.payload, RuntimeEventPayload::ThreadClosed) {
                return ev;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for ThreadClosed on {target}"))
}

async fn wait_for_run_settled(
    rx: &mut broadcast::Receiver<RuntimeEvent>,
    thread_id: &ThreadId,
    command_id: &CommandId,
) -> RunOutcome {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let ev = rx.recv().await.expect("event stream open");
            if &ev.thread_id == thread_id
                && ev.command_id.as_ref() == Some(command_id)
                && let RuntimeEventPayload::RunSettled { outcome } = ev.payload
            {
                return outcome;
            }
        }
    })
    .await
    .expect("timed out waiting for RunSettled")
}

// ---------------------------------------------------------------------------
// Test 1: Slow-disk CreateThread completing AFTER parent CloseThread + hung worker saturation
// ---------------------------------------------------------------------------

struct SlowCreateSqliteStore {
    inner: SqliteStore,
    create_started_tx: Mutex<Option<std::sync::mpsc::Sender<ThreadId>>>,
    allow_create_finish_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    delete_calls: AtomicUsize,
    deleted_threads: Mutex<Vec<ThreadId>>,
}

impl SlowCreateSqliteStore {
    fn open(
        path: &Path,
    ) -> (
        Arc<Self>,
        std::sync::mpsc::Receiver<ThreadId>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (allow_tx, allow_rx) = std::sync::mpsc::channel();
        let store = Arc::new(Self {
            inner: SqliteStore::open(path).expect("open sqlite"),
            create_started_tx: Mutex::new(Some(started_tx)),
            allow_create_finish_rx: Mutex::new(Some(allow_rx)),
            delete_calls: AtomicUsize::new(0),
            deleted_threads: Mutex::new(Vec::new()),
        });
        (store, started_rx, allow_tx)
    }

    fn delete_calls(&self) -> usize {
        self.delete_calls.load(Ordering::SeqCst)
    }

    fn deleted_threads(&self) -> Vec<ThreadId> {
        self.deleted_threads.lock().expect("lock").clone()
    }
}

impl Store for SlowCreateSqliteStore {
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
        if let Some(tx) = self.create_started_tx.lock().expect("lock").take() {
            let _ = tx.send(thread.thread_id.clone());
        }
        if let Some(rx) = self.allow_create_finish_rx.lock().expect("lock").take() {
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
        self.delete_calls.fetch_add(1, Ordering::SeqCst);
        self.deleted_threads
            .lock()
            .expect("lock")
            .push(thread_id.clone());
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

struct SpawnAndSaturateProvider {
    hung_thread: ThreadId,
    hung_started: Arc<Notify>,
    release_hung: Arc<Notify>,
}

impl ModelProvider for SpawnAndSaturateProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        if op.thread_id == self.hung_thread {
            let started = Arc::clone(&self.hung_started);
            let release = Arc::clone(&self.release_hung);
            return Box::pin(async move {
                started.notify_one();
                release.notified().await;
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "hung worker released",
                    ))),
                }
            });
        }
        Box::pin(async move {
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(assistant_tool_calls(vec![ToolCall {
                    call_id: ToolCallId::new("c_spawn_slow"),
                    name: TOOL_SPAWN_AGENT.to_string(),
                    arguments: json!({
                        "mode": "fresh",
                        "persistence_mode": "durable",
                        "task": "must never run after parent closes"
                    }),
                    extra: BTreeMap::new(),
                }])),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_slow_create_thread_completing_after_parent_close_triggers_automatic_delete_thread_with_zero_disk_orphans_and_preserves_parent_history()
 {
    let db = TempSqliteDb::new("slow-create-orphan");
    let (store, create_started_rx, allow_create_finish_tx) = SlowCreateSqliteStore::open(db.path());

    let mut rt_cfg = RuntimeConfig::new(SessionId::new("host-slow-create-orphan"));
    rt_cfg.enable_collab_tools = true;
    rt_cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    rt_cfg.max_active_main_runs = 2;
    let runtime = Runtime::new(rt_cfg, LogicalTime::from_millis(0)).expect("runtime");

    let root = ThreadId::new("root");
    let saturator = ThreadId::new("saturator");
    let hung_started = Arc::new(Notify::new());
    let release_hung = Arc::new(Notify::new());
    let provider = Arc::new(SpawnAndSaturateProvider {
        hung_thread: saturator.clone(),
        hung_started: Arc::clone(&hung_started),
        release_hung: Arc::clone(&release_hung),
    });

    // Set max_concurrent_workers = 1 to ALSO prove DeleteThread runs on the non-starvable
    // storage lane even while a hung model worker completely saturates the worker pool!
    let mut host_cfg = HostConfig::new(OwnerEpoch(1));
    host_cfg.max_concurrent_workers = 1;
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        host_cfg,
    );
    let mut events = host.subscribe_events();

    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach root");
    host.attach_thread(AttachThreadSpec::new(
        saturator.clone(),
        PersistenceMode::Ephemeral,
    ))
    .await
    .expect("attach saturator");

    // 1. Prompt root -> model calls spawn_agent(durable) -> CreateThread blocks inside SlowCreateSqliteStore!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn durable child on slow disk",
    )))
    .await
    .expect("prompt root");

    let child_id = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || create_started_rx.recv()),
    )
    .await
    .expect("timed out waiting for create_thread start")
    .expect("join")
    .expect("create_started channel");

    assert_eq!(
        host.inspect_thread(child_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::PendingCreate
    );

    // Saturate the single worker permit with a hung model worker on `saturator`!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-sat"),
        saturator.clone(),
        "saturate worker pool",
    )))
    .await
    .expect("prompt saturator");
    hung_started.notified().await;

    // 2. Close parent `root` while `child_id`'s CreateThread is STILL blocked on slow disk!
    host.submit_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-root"),
        thread_id: root.clone(),
    }))
    .await
    .expect("close root");

    // Parent commits its final PersistCommitBatch on the non-starvable lane and reaches Closed!
    wait_for_thread_closed(&mut events, &root).await;
    assert_eq!(
        host.inspect_thread(root.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Closed
    );
    assert_eq!(
        host.inspect_thread(child_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        store.delete_calls(),
        0,
        "CloseThread must NEVER call delete_thread on parent"
    );
    let stored_root_before = store
        .load_thread(&root)
        .expect("load root")
        .expect("parent Durable history MUST remain intact in SqliteStore after CloseThread");
    assert!(
        !stored_root_before.entries.is_empty(),
        "parent committed entries must be preserved in SQLite"
    );

    // 3. Release slow disk CreateThread -> child row is written to SQLite AFTER parent is already Closed!
    // Host MUST automatically execute Operation::DeleteThread (even with worker pool saturated!),
    // deleting the orphan from SQLite and converging child to Closed!
    let _ = allow_create_finish_tx.send(());
    wait_for_thread_closed(&mut events, &child_id).await;

    assert_eq!(
        host.inspect_thread(child_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Closed
    );
    assert_eq!(store.delete_calls(), 1);
    assert_eq!(store.deleted_threads(), vec![child_id.clone()]);
    assert!(
        store.load_thread(&child_id).expect("load child").is_none(),
        "orphan child thread MUST be completely deleted from SqliteStore"
    );
    assert!(
        store
            .scan_orphan_threads()
            .expect("scan orphans")
            .is_empty(),
        "zero disk orphans may remain in SqliteStore"
    );
    assert!(
        store.load_thread(&root).expect("load root").is_some(),
        "parent Durable history MUST still be preserved in SqliteStore"
    );

    // Release saturator worker and cleanly shut down.
    release_hung.notify_one();
    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_graceful_shutdown_quiescence_executes_delete_thread_when_slow_create_finishes_mid_shutdown()
 {
    let db = TempSqliteDb::new("shutdown-quiescence-orphan-delete");
    let (store, create_started_rx, allow_create_finish_tx) = SlowCreateSqliteStore::open(db.path());

    let mut rt_cfg = RuntimeConfig::new(SessionId::new("host-shutdown-orphan-delete"));
    rt_cfg.enable_collab_tools = true;
    rt_cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let runtime = Runtime::new(rt_cfg, LogicalTime::from_millis(0)).expect("runtime");

    let root = ThreadId::new("root");
    let provider = Arc::new(SpawnAndSaturateProvider {
        hung_thread: ThreadId::new("unused-hung"),
        hung_started: Arc::new(Notify::new()),
        release_hung: Arc::new(Notify::new()),
    });
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();
    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach root");

    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root-sd"),
        root.clone(),
        "spawn durable child",
    )))
    .await
    .expect("prompt");

    let child_id = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || create_started_rx.recv()),
    )
    .await
    .expect("create start")
    .expect("join")
    .expect("rx");

    // Close parent -> child enters OrphanCleanupPending, parent closes cleanly.
    host.submit_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-root-sd"),
        thread_id: root.clone(),
    }))
    .await
    .expect("close");
    wait_for_thread_closed(&mut events, &root).await;

    // Begin graceful shutdown while slow CreateThread is STILL blocked on disk!
    let host_sd = host.clone();
    let sd_task =
        tokio::spawn(async move { host_sd.shutdown_graceful(Duration::from_secs(3)).await });
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Release slow CreateThread mid-shutdown -> Host MUST still dispatch DeleteThread during
    // graceful quiescence, clean up SQLite orphan, and return ShutdownOutcome::Clean!
    let _ = allow_create_finish_tx.send(());
    let report = tokio::time::timeout(Duration::from_secs(5), sd_task)
        .await
        .expect("shutdown timeout")
        .expect("join")
        .expect("shutdown report");

    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
    assert!(report.in_doubt_workers.is_empty());
    assert_eq!(store.delete_calls(), 1);
    assert_eq!(store.deleted_threads(), vec![child_id.clone()]);
    assert!(store.load_thread(&child_id).expect("load child").is_none());
    assert!(store.scan_orphan_threads().expect("scan").is_empty());
    assert!(store.load_thread(&root).expect("load root").is_some());
}

// ---------------------------------------------------------------------------
// Test 2: Built-in close_agent with slow ForkThread on real SqliteStore
// ---------------------------------------------------------------------------

struct SlowForkSqliteStore {
    inner: SqliteStore,
    fork_started_tx: Mutex<Option<std::sync::mpsc::Sender<ThreadId>>>,
    allow_fork_finish_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    deleted_threads: Mutex<Vec<ThreadId>>,
}

impl SlowForkSqliteStore {
    fn open(
        path: &Path,
    ) -> (
        Arc<Self>,
        std::sync::mpsc::Receiver<ThreadId>,
        std::sync::mpsc::Sender<()>,
    ) {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (allow_tx, allow_rx) = std::sync::mpsc::channel();
        let store = Arc::new(Self {
            inner: SqliteStore::open(path).expect("open sqlite"),
            fork_started_tx: Mutex::new(Some(started_tx)),
            allow_fork_finish_rx: Mutex::new(Some(allow_rx)),
            deleted_threads: Mutex::new(Vec::new()),
        });
        (store, started_rx, allow_tx)
    }

    fn deleted_threads(&self) -> Vec<ThreadId> {
        self.deleted_threads.lock().expect("lock").clone()
    }
}

impl Store for SlowForkSqliteStore {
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
        self.inner.create_thread(owner_epoch, thread)
    }

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError> {
        if let Some(tx) = self.fork_started_tx.lock().expect("lock").take() {
            let _ = tx.send(target.thread_id.clone());
        }
        if let Some(rx) = self.allow_fork_finish_rx.lock().expect("lock").take() {
            let _ = rx.recv();
        }
        self.inner
            .fork_thread(owner_epoch, source_thread_id, target)
    }

    fn delete_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread_id: &ThreadId,
    ) -> Result<(), StoreError> {
        self.deleted_threads
            .lock()
            .expect("lock")
            .push(thread_id.clone());
        self.inner.delete_thread(owner_epoch, thread_id)
    }

    fn scan_orphan_threads(&self) -> Result<Vec<ThreadId>, StoreError> {
        self.inner.scan_orphan_threads()
    }
}

struct CloseAgentSlowForkProvider {
    root_step: AtomicUsize,
    child_id: ThreadId,
}

impl ModelProvider for CloseAgentSlowForkProvider {
    fn run_model(
        &self,
        op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        if op.thread_id == self.child_id {
            return Box::pin(async move {
                ModelExecutionOutput {
                    emitted_partial_output: false,
                    outcome: Ok(assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c_fork_gc"),
                        name: TOOL_SPAWN_AGENT.to_string(),
                        arguments: json!({
                            "mode": "fork",
                            "persistence_mode": "durable"
                        }),
                        extra: BTreeMap::new(),
                    }])),
                }
            });
        }
        let step = self.root_step.fetch_add(1, Ordering::SeqCst) + 1;
        let child_id = self.child_id.clone();
        Box::pin(async move {
            let resp = if step == 1 {
                assistant_tool_calls(vec![ToolCall {
                    call_id: ToolCallId::new("c_close_child"),
                    name: TOOL_CLOSE_AGENT.to_string(),
                    arguments: json!({
                        "thread_id": child_id.as_str(),
                        "reason": "close child subtree while grandchild fork in flight"
                    }),
                    extra: BTreeMap::new(),
                }])
            } else {
                ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "closed child cleanly",
                ))
            };
            ModelExecutionOutput {
                emitted_partial_output: false,
                outcome: Ok(resp),
            }
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_sqlite_close_agent_builtin_with_slow_fork_thread_cleans_orphan_and_preserves_closed_child_durable_history()
 {
    let db = TempSqliteDb::new("close-agent-slow-fork");
    let (store, fork_started_rx, allow_fork_finish_tx) = SlowForkSqliteStore::open(db.path());

    let mut rt_cfg = RuntimeConfig::new(SessionId::new("host-close-agent-slow-fork"));
    rt_cfg.enable_collab_tools = true;
    rt_cfg.max_depth = 3;
    rt_cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let runtime = Runtime::new(rt_cfg, LogicalTime::from_millis(0)).expect("runtime");

    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    let provider = Arc::new(CloseAgentSlowForkProvider {
        root_step: AtomicUsize::new(0),
        child_id: child.clone(),
    });
    let host = Host::spawn(
        runtime,
        Arc::clone(&store) as Arc<dyn Store>,
        provider,
        HostConfig::new(OwnerEpoch(1)),
    );
    let mut events = host.subscribe_events();

    host.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .await
    .expect("attach root");
    let mut child_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Durable);
    child_spec.parent_thread_id = Some(root.clone());
    host.attach_thread(child_spec).await.expect("attach child");

    // 1. Start child -> child calls spawn_agent(mode: fork, durable) -> ForkThread blocks on slow disk!
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child-fork"),
        child.clone(),
        "fork durable grandchild",
    )))
    .await
    .expect("prompt child");

    let grandchild_id = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(move || fork_started_rx.recv()),
    )
    .await
    .expect("timed out waiting for fork_thread start")
    .expect("join")
    .expect("fork_started channel");

    // 2. Prompt root -> model calls built-in `close_agent(child)`!
    let p_root = CommandId::new("p-root-close-agent");
    host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
        p_root.clone(),
        root.clone(),
        "close child via close_agent",
    )))
    .await
    .expect("prompt root");

    let outcome = wait_for_run_settled(&mut events, &root, &p_root).await;
    assert!(matches!(outcome, RunOutcome::Settled { .. }));

    // Wait for child to finish its final CommitBatch and reach Closed (if not already).
    if host
        .inspect_thread(child.clone())
        .await
        .unwrap()
        .unwrap()
        .status
        != ThreadStatus::Closed
    {
        wait_for_thread_closed(&mut events, &child).await;
    }

    assert_eq!(
        host.inspect_thread(child.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Closed
    );
    assert_eq!(
        host.inspect_thread(grandchild_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::OrphanCleanupPending
    );

    // 3. Release slow ForkThread -> grandchild hits SQLite -> Host automatically deletes orphan!
    let _ = allow_fork_finish_tx.send(());
    wait_for_thread_closed(&mut events, &grandchild_id).await;

    assert_eq!(
        host.inspect_thread(grandchild_id.clone())
            .await
            .unwrap()
            .unwrap()
            .status,
        ThreadStatus::Closed
    );
    assert_eq!(store.deleted_threads(), vec![grandchild_id.clone()]);
    assert!(
        store
            .load_thread(&grandchild_id)
            .expect("load gc")
            .is_none(),
        "forked orphan grandchild MUST be deleted from SqliteStore"
    );
    assert!(
        store.scan_orphan_threads().expect("scan").is_empty(),
        "zero disk orphans may remain"
    );
    assert!(
        store.load_thread(&child).expect("load child").is_some(),
        "closed child's Durable history MUST remain preserved in SqliteStore"
    );

    let report = host.shutdown().await.expect("shutdown");
    assert_eq!(report.outcome, ShutdownOutcome::Clean);
    assert!(report.all_durable_committed);
}

// ---------------------------------------------------------------------------
// Test 3: Bounded Closing fallback on retry cap, graceful shutdown deadline, and forced shutdown
// ---------------------------------------------------------------------------

enum CommitFaultMode {
    PassThrough,
    AlwaysTransient,
    BlockOnce {
        blocked_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    },
}

struct FaultyCommitSqliteStore {
    inner: SqliteStore,
    mode: Mutex<CommitFaultMode>,
    fail_enabled: AtomicBool,
}

impl FaultyCommitSqliteStore {
    fn open(path: &Path) -> Arc<Self> {
        Arc::new(Self {
            inner: SqliteStore::open(path).expect("open sqlite"),
            mode: Mutex::new(CommitFaultMode::PassThrough),
            fail_enabled: AtomicBool::new(false),
        })
    }

    fn set_always_transient(&self) {
        *self.mode.lock().expect("lock") = CommitFaultMode::AlwaysTransient;
        self.fail_enabled.store(true, Ordering::SeqCst);
    }

    fn set_block_next(&self) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
        let (btx, brx) = std::sync::mpsc::channel();
        let (rtx, rrx) = std::sync::mpsc::channel();
        *self.mode.lock().expect("lock") = CommitFaultMode::BlockOnce {
            blocked_tx: Mutex::new(Some(btx)),
            release_rx: Mutex::new(Some(rrx)),
        };
        self.fail_enabled.store(true, Ordering::SeqCst);
        (brx, rtx)
    }
}

impl Store for FaultyCommitSqliteStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &agentkit_runtime_core::CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        if self.fail_enabled.load(Ordering::SeqCst) {
            let (should_transient, block_pair) = {
                let guard = self.mode.lock().expect("lock");
                match &*guard {
                    CommitFaultMode::PassThrough => (false, None),
                    CommitFaultMode::AlwaysTransient => (true, None),
                    CommitFaultMode::BlockOnce {
                        blocked_tx,
                        release_rx,
                    } => (
                        false,
                        Some((
                            blocked_tx.lock().expect("lock").take(),
                            release_rx.lock().expect("lock").take(),
                        )),
                    ),
                }
            };
            if should_transient {
                return Err(StoreError::Transient {
                    message: "simulated sqlite transient busy during Closing".to_string(),
                });
            }
            if let Some((btx, rrx)) = block_pair {
                if let Some(tx) = btx {
                    let _ = tx.send(());
                }
                if let Some(rx) = rrx {
                    let _ = rx.recv();
                }
            }
        }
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
}

struct SimpleReplyProvider;

impl ModelProvider for SimpleReplyProvider {
    fn run_model(
        &self,
        _op: RunModelOperation,
        _ctx: ModelExecutionContext,
    ) -> BoxFuture<'_, ModelExecutionOutput> {
        Box::pin(async move {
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
async fn host_sqlite_closing_persist_retry_cap_and_forced_or_deadline_shutdown_converge_to_closed_with_honest_uncommitted_watermarks()
 {
    // Part A: Closing hits shutdown persist retry cap (Host cap < Runtime cap) on transient SQLite errors ->
    // thread MUST converge to Closed (never stuck in Closing) and ShutdownReport exposes uncommitted watermark!
    {
        let db = TempSqliteDb::new("closing-retry-cap");
        let store = FaultyCommitSqliteStore::open(db.path());

        let mut rt_cfg = RuntimeConfig::new(SessionId::new("closing-retry-cap-host"));
        rt_cfg.max_persist_retries = 8; // Higher than Host shutdown retry cap!
        rt_cfg.persist_retry_initial_backoff_ms = Some(10);
        rt_cfg.persist_retry_max_backoff_ms = Some(20);
        let runtime = Runtime::new(rt_cfg, LogicalTime::from_millis(0)).expect("runtime");

        let mut host_cfg = HostConfig::new(OwnerEpoch(1));
        host_cfg.max_shutdown_persist_retries = 1;
        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::new(SimpleReplyProvider),
            host_cfg,
        );
        let mut events = host.subscribe_events();
        let root = ThreadId::new("root");
        host.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .await
        .expect("attach");

        // Turn 1 commits EntryId(1) & EntryId(2) to SQLite cleanly.
        let p1 = CommandId::new("p1");
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            p1.clone(),
            root.clone(),
            "committed turn 1",
        )))
        .await
        .expect("p1");
        assert!(matches!(
            wait_for_run_settled(&mut events, &root, &p1).await,
            RunOutcome::Settled { .. }
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let ev = events.recv().await.expect("ev");
                if matches!(
                    ev.payload,
                    RuntimeEventPayload::CommitPersisted {
                        persisted_watermark: Some(EntryId(2)),
                        ..
                    }
                ) {
                    break;
                }
            }
        })
        .await
        .expect("turn 1 persisted");

        // Enable transient failure, submit Turn 2 (dirty!), then CloseThread(root) -> enters Closing!
        store.set_always_transient();
        host.submit_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p2"),
            root.clone(),
            "uncommitted turn 2",
        )))
        .await
        .expect("p2");
        host.submit_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("cl-retry-cap"),
            thread_id: root.clone(),
        }))
        .await
        .expect("close");
        assert_eq!(
            host.inspect_thread(root.clone())
                .await
                .unwrap()
                .unwrap()
                .status,
            ThreadStatus::Closing
        );

        let report = host
            .shutdown_graceful(Duration::from_secs(2))
            .await
            .expect("shutdown");
        assert_eq!(report.outcome, ShutdownOutcome::IncompletePersist);
        assert!(!report.all_durable_committed);
        assert_eq!(report.thread_watermarks.len(), 1);
        assert_eq!(
            report.thread_watermarks[0].status,
            ThreadStatus::Closed,
            "Closing thread MUST converge to Closed when shutdown persist retry cap hits"
        );
        assert_eq!(
            report.thread_watermarks[0].persisted_watermark,
            Some(EntryId(2))
        );
        assert!(
            report.thread_watermarks[0].leaf_id > Some(EntryId(2)),
            "leaf_id must honestly exceed persisted_watermark"
        );
        assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
        assert_eq!(
            report.uncommitted_dirty_cuts[0].previous_watermark,
            Some(EntryId(2))
        );

        // Turn 1 history MUST still exist in SQLite!
        let persisted = store
            .load_thread(&root)
            .expect("load root")
            .expect("committed turn 1 still on disk");
        assert_eq!(persisted.persisted_watermark, Some(EntryId(2)));
    }

    // Part B & Part C: Blocked PersistCommitBatch during Closing hitting (B) graceful deadline
    // and (C) forced shutdown -> MUST converge to Closed, emit ThreadClosed, and expose uncommitted watermark!
    for mode in [ShutdownMode::Graceful, ShutdownMode::Forced] {
        let db = TempSqliteDb::new(&format!("closing-blocked-{mode:?}"));
        let store = FaultyCommitSqliteStore::open(db.path());
        let (blocked_rx, release_tx) = store.set_block_next();

        let runtime = Runtime::new(
            RuntimeConfig::new(SessionId::new("closing-blocked-host")),
            LogicalTime::from_millis(0),
        )
        .expect("runtime");
        let host = Host::spawn(
            runtime,
            Arc::clone(&store) as Arc<dyn Store>,
            Arc::new(SimpleReplyProvider),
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
            CommandId::new("p-blocked"),
            root.clone(),
            "dirty entry blocked on disk",
        )))
        .await
        .expect("prompt");

        tokio::time::timeout(
            Duration::from_secs(2),
            tokio::task::spawn_blocking(move || blocked_rx.recv()),
        )
        .await
        .expect("wait blocked commit")
        .expect("join")
        .expect("blocked_rx");

        host.submit_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("cl-blocked"),
            thread_id: root.clone(),
        }))
        .await
        .expect("close");
        assert_eq!(
            host.inspect_thread(root.clone())
                .await
                .unwrap()
                .unwrap()
                .status,
            ThreadStatus::Closing
        );

        let report = match mode {
            ShutdownMode::Graceful => host
                .shutdown_graceful(Duration::from_millis(50))
                .await
                .expect("graceful timeout"),
            ShutdownMode::Forced => host.shutdown_forced().await.expect("forced"),
            _ => unreachable!(),
        };

        let expected_outcome = match mode {
            ShutdownMode::Graceful => ShutdownOutcome::TimedOut,
            ShutdownMode::Forced => ShutdownOutcome::Forced,
            _ => unreachable!(),
        };
        assert_eq!(report.outcome, expected_outcome);
        assert!(!report.all_durable_committed);
        assert_eq!(report.thread_watermarks.len(), 1);
        assert_eq!(
            report.thread_watermarks[0].status,
            ThreadStatus::Closed,
            "Closing thread MUST converge to Closed on {mode:?} shutdown fallback"
        );
        assert_eq!(report.thread_watermarks[0].persisted_watermark, None);
        assert!(report.thread_watermarks[0].leaf_id.is_some());
        assert_eq!(report.uncommitted_dirty_cuts.len(), 1);
        assert!(
            report
                .in_doubt_workers
                .iter()
                .any(|w| w.operation_kind == OperationKind::PersistCommitBatch),
            "blocked PersistCommitBatch must remain reported in in_doubt_workers"
        );

        // Verify ThreadClosed event was emitted before event channel closed!
        let mut saw_closed_event = false;
        while let Ok(ev) = events.try_recv() {
            if ev.thread_id == root && matches!(ev.payload, RuntimeEventPayload::ThreadClosed) {
                saw_closed_event = true;
            }
        }
        assert!(
            saw_closed_event,
            "Host must emit ThreadClosed when converging Closing threads during {mode:?} shutdown"
        );

        let _ = release_tx.send(());
    }
}
