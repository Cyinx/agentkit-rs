use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "sqlite")]
use std::fs;
#[cfg(feature = "sqlite")]
use std::path::{Path, PathBuf};
#[cfg(feature = "sqlite")]
use std::sync::atomic::{AtomicU64, Ordering};

use agentkit_runtime_core::{
    BlobRef, CanonicalMessage, CheckpointId, CommitBatch, ContentBlock, DirtyCut, EntryId,
    IdCounters, LogicalTime, MessageRole, PersistenceMode, RunId, RuntimeIncarnation,
    RuntimeSnapshot, SCHEMA_VERSION, SessionId, StepId, SystemPrompt, ThreadId, ThreadSnapshot,
    ThreadStatus, ToolCallId, TranscriptEntry, TranscriptEntryKind,
};
use agentkit_runtime_store::{
    CommitExtension, MemoryStore, OwnerEpoch, Store, StoreError, StoredThread,
};
#[cfg(feature = "sqlite")]
use agentkit_runtime_store::{SQLITE_SCHEMA_VERSION, SqliteStore};
use serde_json::json;

#[cfg(feature = "sqlite")]
struct TempSqliteDb {
    dir: PathBuf,
    db_path: PathBuf,
}

#[cfg(feature = "sqlite")]
impl TempSqliteDb {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let seq = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("agentkit-store-test-{pid}-{seq}-{label}"));
        fs::create_dir_all(&dir).expect("create temp test dir");
        let db_path = dir.join("session.sqlite");
        Self { dir, db_path }
    }

    fn path(&self) -> &Path {
        &self.db_path
    }
}

#[cfg(feature = "sqlite")]
impl Drop for TempSqliteDb {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn assert_empty_store_contract(store: &dyn Store) {
    assert_eq!(
        store.load_checkpoint().expect("load empty checkpoint"),
        None
    );
    assert_eq!(
        store
            .load_thread(&ThreadId::new("missing-thread"))
            .expect("load missing thread"),
        None
    );
    assert_eq!(
        store.scan_orphan_threads().expect("scan empty orphans"),
        Vec::<ThreadId>::new()
    );
    assert_eq!(
        store
            .load_commit_extension(CheckpointId(1))
            .expect("load missing extension"),
        None
    );
}

#[test]
fn memory_store_empty_contract() {
    let store = MemoryStore::new();
    assert_empty_store_contract(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_empty_contract() {
    let tmp = TempSqliteDb::new("empty-contract");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_empty_store_contract(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_opens_wal_applies_versioned_migration_and_rejects_future_schema() {
    let tmp = TempSqliteDb::new("wal-migration");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite store");

    assert_eq!(store.path(), tmp.path());
    assert_eq!(
        store.journal_mode().expect("journal mode").to_lowercase(),
        "wal"
    );
    assert_eq!(
        store.schema_version().expect("schema version"),
        SQLITE_SCHEMA_VERSION
    );
    assert_empty_store_contract(&store);

    // Re-opening an already-migrated DB is idempotent and retains WAL mode & schema version.
    drop(store);
    let reopened = SqliteStore::open(tmp.path()).expect("reopen sqlite store");
    assert_eq!(
        reopened
            .journal_mode()
            .expect("reopened journal mode")
            .to_lowercase(),
        "wal"
    );
    assert_eq!(
        reopened.schema_version().expect("reopened schema version"),
        SQLITE_SCHEMA_VERSION
    );
    assert_empty_store_contract(&reopened);
    drop(reopened);

    // Simulate a future unsupported SQLite schema migration version -> must fail cleanly as Corrupted.
    let raw = rusqlite::Connection::open(tmp.path()).expect("open raw sqlite");
    raw.execute(
        "INSERT INTO schema_migrations (version, name, applied_at_order) VALUES (999, 'future_v999', 999)",
        [],
    )
    .expect("insert future migration version");
    raw.pragma_update(None, "user_version", 999u32)
        .expect("bump user_version");
    drop(raw);

    let err = SqliteStore::open(tmp.path()).expect_err("future schema version must be rejected");
    assert!(
        matches!(err, StoreError::Corrupted { .. }),
        "expected StoreError::Corrupted for unsupported future schema version, got {err:?}"
    );
}

fn msg_entry(entry_id: u64, parent: Option<u64>, role: MessageRole, text: &str) -> TranscriptEntry {
    TranscriptEntry {
        entry_id: EntryId(entry_id),
        parent_entry_id: parent.map(EntryId),
        logical_time: LogicalTime::from_millis(entry_id * 10),
        run_id: Some(RunId(1)),
        step_id: Some(StepId(1)),
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage::text(role, text),
        },
    }
}

type ThreadSnapSpec = (ThreadId, Option<ThreadId>, Option<EntryId>, Option<EntryId>);

fn build_snapshot(
    threads: Vec<ThreadSnapSpec>,
    incarnation: u64,
    time_ms: u64,
    next_checkpoint_id: u64,
) -> RuntimeSnapshot {
    let max_entry = threads
        .iter()
        .filter_map(|(_, _, leaf, _)| leaf.map(|id| id.0))
        .max()
        .unwrap_or(0);
    let known_thread_ids: BTreeSet<ThreadId> =
        threads.iter().map(|(tid, _, _, _)| tid.clone()).collect();
    let thread_snaps = threads
        .into_iter()
        .map(
            |(thread_id, parent_thread_id, leaf_id, persisted_watermark)| ThreadSnapshot {
                parent_thread_id,
                leaf_id,
                persisted_watermark,
                ..ThreadSnapshot::new(thread_id, PersistenceMode::Durable, ThreadStatus::Idle)
            },
        )
        .collect();

    RuntimeSnapshot {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new("session-contract"),
        runtime_incarnation: RuntimeIncarnation(incarnation),
        last_logical_time: LogicalTime::from_millis(time_ms),
        counters: IdCounters {
            next_operation_id: 10 + next_checkpoint_id,
            next_run_id: 3,
            next_step_id: 5,
            next_entry_id: max_entry + 1,
            next_thread_seq: 4,
            next_checkpoint_id,
        },
        known_thread_ids,
        threads: thread_snaps,
        owner_fenced: false,
        pending_orphan_deletions: Vec::new(),
    }
}

fn assert_commit_batch_atomic_rich_payload_and_idempotency(store: &dyn Store) {
    let epoch1 = OwnerEpoch(1);
    let t_root = ThreadId::new("root");
    let t_child = ThreadId::new("root/child-1");

    // Rich entries covering SystemPrompt, ToolUse, ToolResult, BlobRef, Unknown, extra, provider_metadata.
    let e1_sys = TranscriptEntry {
        entry_id: EntryId(1),
        parent_entry_id: None,
        logical_time: LogicalTime::from_millis(10),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::SystemPrompt {
            system_prompt: SystemPrompt::with_version("Be deterministic.", 1),
        },
    };
    let mut provider_meta = BTreeMap::new();
    provider_meta.insert("provider_trace_id".to_string(), json!("trace-42"));
    let mut extra = BTreeMap::new();
    extra.insert("custom_float".to_string(), json!(0.125));
    let e2_rich = TranscriptEntry {
        entry_id: EntryId(2),
        parent_entry_id: Some(EntryId(1)),
        logical_time: LogicalTime::from_millis(20),
        run_id: Some(RunId(1)),
        step_id: Some(StepId(1)),
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage {
                role: MessageRole::Assistant,
                content: vec![
                    ContentBlock::text("inspecting file"),
                    ContentBlock::ToolUse {
                        call_id: ToolCallId::new("call-1"),
                        name: "read_file".to_string(),
                        arguments: json!({"path": "README.md", "limit": 20}),
                        extra: BTreeMap::new(),
                    },
                    ContentBlock::BlobRef {
                        blob: BlobRef {
                            id: "blob-1".to_string(),
                            media_type: "image/png".to_string(),
                            byte_size: 4096,
                            sha256: "a".repeat(64),
                        },
                        extra: BTreeMap::new(),
                    },
                    ContentBlock::Unknown {
                        raw: json!({"type": "vendor_thinking", "opaque": {"k": 1}}),
                    },
                ],
                provider_metadata: provider_meta,
                extra,
            },
        },
    };
    let e3_child = msg_entry(3, None, MessageRole::User, "child hello");

    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_root.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(2)),
                leaf_id: Some(EntryId(2)),
                entries: vec![e1_sys.clone(), e2_rich.clone()],
            },
            DirtyCut {
                thread_id: t_child.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(3)),
                leaf_id: Some(EntryId(3)),
                entries: vec![e3_child.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_root.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
                (
                    t_child.clone(),
                    Some(t_root.clone()),
                    Some(EntryId(3)),
                    Some(EntryId(3)),
                ),
            ],
            1,
            30,
            2,
        ),
    };
    let ext1 = CommitExtension::new()
        .with_idempotency_key("cmd-idem-1")
        .with_outbox_payload(json!({"events": [{"seq": 1, "kind": "run_started"}]}));

    let r1 = store
        .commit_batch(epoch1, &batch1, Some(&ext1))
        .expect("commit multi-thread batch1");
    assert_eq!(r1.checkpoint_id, CheckpointId(1));
    assert_eq!(r1.owner_epoch, epoch1);

    assert_eq!(
        store.load_checkpoint().expect("load cp1"),
        Some(batch1.snapshot.clone())
    );
    assert_eq!(
        store
            .load_commit_extension(CheckpointId(1))
            .expect("load ext1"),
        Some(ext1.clone())
    );

    let loaded_root = store
        .load_thread(&t_root)
        .expect("load root")
        .expect("root exists");
    assert_eq!(loaded_root.parent_thread_id, None);
    assert_eq!(loaded_root.leaf_id, Some(EntryId(2)));
    assert_eq!(loaded_root.persisted_watermark, Some(EntryId(2)));
    assert_eq!(loaded_root.entries, vec![e1_sys.clone(), e2_rich.clone()]);

    let loaded_child = store
        .load_thread(&t_child)
        .expect("load child")
        .expect("child exists");
    assert_eq!(loaded_child.parent_thread_id, Some(t_root.clone()));
    assert_eq!(loaded_child.leaf_id, Some(EntryId(3)));
    assert_eq!(loaded_child.persisted_watermark, Some(EntryId(3)));
    assert_eq!(loaded_child.entries, vec![e3_child.clone()]);

    // Identical duplicate submission of CheckpointId(1) + identical extension is idempotent.
    let r1_dup = store
        .commit_batch(epoch1, &batch1, Some(&ext1))
        .expect("idempotent replay batch1");
    assert_eq!(r1_dup.checkpoint_id, CheckpointId(1));
    assert_eq!(
        store.load_thread(&t_root).unwrap().unwrap().entries.len(),
        2
    );

    // Same checkpoint_id with conflicting extension is rejected cleanly.
    let bad_ext = CommitExtension::new().with_idempotency_key("different-key");
    let ext_err = store
        .commit_batch(epoch1, &batch1, Some(&bad_ext))
        .expect_err("conflicting extension on committed checkpoint must fail");
    assert!(matches!(ext_err, StoreError::Corrupted { .. }));
    assert_eq!(
        store.load_commit_extension(CheckpointId(1)).unwrap(),
        Some(ext1.clone())
    );

    // Commit CheckpointId(2) advancing root and incarnation, with None extension.
    let e4_root = msg_entry(4, Some(2), MessageRole::Tool, "tool output");
    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_root.clone(),
            previous_watermark: Some(EntryId(2)),
            new_watermark: Some(EntryId(4)),
            leaf_id: Some(EntryId(4)),
            entries: vec![e4_root.clone()],
        }],
        snapshot: build_snapshot(
            vec![
                (t_root.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (
                    t_child.clone(),
                    Some(t_root.clone()),
                    Some(EntryId(3)),
                    Some(EntryId(3)),
                ),
            ],
            2,
            40,
            3,
        ),
    };
    store
        .commit_batch(epoch1, &batch2, None)
        .expect("commit batch2");
    assert_eq!(store.load_commit_extension(CheckpointId(2)).unwrap(), None);

    // Late idempotent replay of CheckpointId(1) AFTER CheckpointId(2) succeeds WITHOUT regressing state!
    let r1_late = store
        .commit_batch(epoch1, &batch1, Some(&ext1))
        .expect("late idempotent replay of batch1 must succeed without regression");
    assert_eq!(r1_late.checkpoint_id, CheckpointId(1));
    assert_eq!(
        store.load_checkpoint().unwrap(),
        Some(batch2.snapshot.clone())
    );
    assert_eq!(
        store.load_thread(&t_root).unwrap().unwrap().entries,
        vec![e1_sys, e2_rich, e4_root]
    );

    // Conflicting payload on CheckpointId(1) is rejected without regressing CheckpointId(2).
    let mut conflicting_batch1 = batch1.clone();
    conflicting_batch1.snapshot.last_logical_time = LogicalTime::from_millis(999);
    let conflict_err = store
        .commit_batch(epoch1, &conflicting_batch1, Some(&ext1))
        .expect_err("conflicting batch payload on committed checkpoint must fail");
    assert!(matches!(conflict_err, StoreError::Corrupted { .. }));
    assert_eq!(
        store.load_checkpoint().unwrap(),
        Some(batch2.snapshot.clone())
    );

    // CheckpointId(0) is rejected.
    let mut zero_cp = batch2.clone();
    zero_cp.checkpoint_id = CheckpointId(0);
    zero_cp.dirty_cuts.clear();
    assert!(matches!(
        store.commit_batch(epoch1, &zero_cp, None),
        Err(StoreError::Corrupted { .. })
    ));

    // Skip to CheckpointId(4), then reject uncommitted lower CheckpointId(3).
    let batch4 = CommitBatch {
        checkpoint_id: CheckpointId(4),
        dirty_cuts: Vec::new(),
        snapshot: build_snapshot(
            vec![
                (t_root.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (
                    t_child.clone(),
                    Some(t_root.clone()),
                    Some(EntryId(3)),
                    Some(EntryId(3)),
                ),
            ],
            2,
            50,
            5,
        ),
    };
    store
        .commit_batch(epoch1, &batch4, None)
        .expect("commit checkpoint-only batch4");

    let mut skipped_lower = batch4.clone();
    skipped_lower.checkpoint_id = CheckpointId(3);
    assert!(matches!(
        store.commit_batch(epoch1, &skipped_lower, None),
        Err(StoreError::Corrupted { .. })
    ));
    assert_eq!(store.load_checkpoint().unwrap(), Some(batch4.snapshot));
}

#[test]
fn memory_store_commit_batch_atomic_and_idempotent() {
    let store = MemoryStore::new();
    assert_commit_batch_atomic_rich_payload_and_idempotency(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_commit_batch_atomic_and_idempotent() {
    let tmp = TempSqliteDb::new("commit-batch-idempotent");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_commit_batch_atomic_rich_payload_and_idempotency(&store);
}

fn assert_commit_batch_fencing_and_atomic_rejection_invariants(store: &dyn Store) {
    let t_a = ThreadId::new("thread-a");
    let t_b = ThreadId::new("thread-b");
    let t_c = ThreadId::new("thread-c");

    let e1 = msg_entry(1, None, MessageRole::User, "a1");
    let e2 = msg_entry(2, None, MessageRole::User, "b1");
    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(1)),
                leaf_id: Some(EntryId(1)),
                entries: vec![e1.clone()],
            },
            DirtyCut {
                thread_id: t_b.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(2)),
                leaf_id: Some(EntryId(2)),
                entries: vec![e2.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(1)), Some(EntryId(1))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            10,
            2,
        ),
    };

    // 1. OwnerEpoch(0) is rejected with StaleOwnerEpoch { expected_min: 1, provided: 0 }.
    let err0 = store
        .commit_batch(OwnerEpoch(0), &batch1, None)
        .expect_err("epoch 0 must fail");
    assert_eq!(
        err0,
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(1),
            provided: OwnerEpoch(0),
        }
    );
    assert_eq!(store.load_checkpoint().unwrap(), None);

    // Commit batch 1 at epoch 1.
    store
        .commit_batch(OwnerEpoch(1), &batch1, None)
        .expect("commit batch1 at epoch 1");

    // Advance epoch to 3 on batch 2.
    let e3 = msg_entry(3, Some(1), MessageRole::Assistant, "a2");
    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_a.clone(),
            previous_watermark: Some(EntryId(1)),
            new_watermark: Some(EntryId(3)),
            leaf_id: Some(EntryId(3)),
            entries: vec![e3.clone()],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(3)), Some(EntryId(3))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            20,
            3,
        ),
    };
    store
        .commit_batch(OwnerEpoch(3), &batch2, None)
        .expect("commit batch2 at epoch 3");

    // 2. Stale OwnerEpoch rejected on BOTH new commits AND duplicate replays of earlier checkpoints.
    for stale_epoch in [OwnerEpoch(1), OwnerEpoch(2)] {
        let err_replay1 = store
            .commit_batch(stale_epoch, &batch1, None)
            .expect_err("stale epoch replay batch1 must fail");
        assert_eq!(
            err_replay1,
            StoreError::StaleOwnerEpoch {
                expected_min: OwnerEpoch(3),
                provided: stale_epoch,
            }
        );

        let err_replay2 = store
            .commit_batch(stale_epoch, &batch2, None)
            .expect_err("stale epoch replay batch2 must fail");
        assert_eq!(
            err_replay2,
            StoreError::StaleOwnerEpoch {
                expected_min: OwnerEpoch(3),
                provided: stale_epoch,
            }
        );
    }

    // 3. Multi-thread batch with valid Cut A + STALE WATERMARK on Cut B + higher epoch 5 + extension:
    //    must reject atomically without mutating Cut A, checkpoint, extension, OR advancing epoch to 5!
    let e4_valid_a = msg_entry(4, Some(3), MessageRole::User, "a3");
    let e5_stale_b = msg_entry(5, Some(1), MessageRole::User, "b-stale");
    let bad_wm_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4_valid_a.clone()],
            },
            DirtyCut {
                thread_id: t_b.clone(),
                previous_watermark: Some(EntryId(1)), // persisted is EntryId(2)!
                new_watermark: Some(EntryId(5)),
                leaf_id: Some(EntryId(5)),
                entries: vec![e5_stale_b],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (t_b.clone(), None, Some(EntryId(5)), Some(EntryId(5))),
            ],
            1,
            30,
            4,
        ),
    };
    let rejected_ext = CommitExtension::new()
        .with_idempotency_key("must-not-persist")
        .with_outbox_payload(json!({"rolled_back": true}));
    let wm_err = store
        .commit_batch(OwnerEpoch(5), &bad_wm_batch, Some(&rejected_ext))
        .expect_err("stale watermark on second cut must fail entire batch");
    assert_eq!(
        wm_err,
        StoreError::StaleWatermark {
            thread_id: t_b.clone(),
            persisted: Some(EntryId(2)),
            provided: Some(EntryId(1)),
        }
    );
    // Zero side effects on thread A, checkpoint, or extension.
    assert_eq!(
        store.load_thread(&t_a).unwrap().unwrap().entries,
        vec![e1.clone(), e3.clone()]
    );
    assert_eq!(
        store
            .load_thread(&t_a)
            .unwrap()
            .unwrap()
            .persisted_watermark,
        Some(EntryId(3))
    );
    assert_eq!(
        store.load_checkpoint().unwrap(),
        Some(batch2.snapshot.clone())
    );
    assert_eq!(store.load_commit_extension(CheckpointId(3)).unwrap(), None);

    // Mismatched new_watermark is also rejected as StaleWatermark.
    let bad_new_wm = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_a.clone(),
            previous_watermark: Some(EntryId(3)),
            new_watermark: Some(EntryId(99)), // actual last entry is EntryId(4)
            leaf_id: Some(EntryId(99)),
            entries: vec![e4_valid_a.clone()],
        }],
        snapshot: batch2.snapshot.clone(),
    };
    assert!(matches!(
        store.commit_batch(OwnerEpoch(5), &bad_new_wm, None),
        Err(StoreError::StaleWatermark { .. })
    ));

    // 4. EntryGap variants (all rejected atomically without mutating valid Thread A or bumping epoch).
    // 4a. Parent gap against persisted watermark.
    let gap_parent_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4_valid_a.clone()],
            },
            DirtyCut {
                thread_id: t_b.clone(),
                previous_watermark: Some(EntryId(2)),
                new_watermark: Some(EntryId(6)),
                leaf_id: Some(EntryId(6)),
                entries: vec![msg_entry(6, Some(5), MessageRole::User, "missing parent 5")],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (t_b.clone(), None, Some(EntryId(6)), Some(EntryId(6))),
            ],
            1,
            30,
            4,
        ),
    };
    assert_eq!(
        store
            .commit_batch(OwnerEpoch(5), &gap_parent_batch, Some(&rejected_ext))
            .expect_err("entry parent gap must fail"),
        StoreError::EntryGap {
            thread_id: t_b.clone(),
            expected_parent: Some(EntryId(2)),
            actual: EntryId(6),
        }
    );
    assert_eq!(store.load_thread(&t_a).unwrap().unwrap().entries.len(), 2);

    // 4b. Gap inside a multi-entry cut.
    let gap_internal_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_b.clone(),
            previous_watermark: Some(EntryId(2)),
            new_watermark: Some(EntryId(7)),
            leaf_id: Some(EntryId(7)),
            entries: vec![
                msg_entry(5, Some(2), MessageRole::User, "ok first"),
                msg_entry(7, Some(6), MessageRole::Assistant, "missing entry 6"),
            ],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(3)), Some(EntryId(3))),
                (t_b.clone(), None, Some(EntryId(7)), Some(EntryId(7))),
            ],
            1,
            30,
            4,
        ),
    };
    assert_eq!(
        store
            .commit_batch(OwnerEpoch(5), &gap_internal_batch, None)
            .expect_err("internal entry gap must fail"),
        StoreError::EntryGap {
            thread_id: t_b.clone(),
            expected_parent: Some(EntryId(5)),
            actual: EntryId(7),
        }
    );

    // 4c. Non-monotonic entry id inside a cut.
    let non_monotonic_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_b.clone(),
            previous_watermark: Some(EntryId(2)),
            new_watermark: Some(EntryId(4)),
            leaf_id: Some(EntryId(4)),
            entries: vec![
                msg_entry(5, Some(2), MessageRole::User, "first"),
                msg_entry(4, Some(5), MessageRole::Assistant, "regressed id"),
            ],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(3)), Some(EntryId(3))),
                (t_b.clone(), None, Some(EntryId(5)), Some(EntryId(5))),
            ],
            1,
            30,
            4,
        ),
    };
    assert_eq!(
        store
            .commit_batch(OwnerEpoch(5), &non_monotonic_batch, None)
            .expect_err("non-monotonic entry id must fail"),
        StoreError::EntryGap {
            thread_id: t_b.clone(),
            expected_parent: Some(EntryId(5)),
            actual: EntryId(4),
        }
    );

    // 4d. First entry on brand-new thread with non-None parent_entry_id.
    let bad_first_parent = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_c.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(6)),
            leaf_id: Some(EntryId(6)),
            entries: vec![msg_entry(6, Some(1), MessageRole::User, "orphan parent")],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(3)), Some(EntryId(3))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
                (t_c.clone(), None, Some(EntryId(6)), Some(EntryId(6))),
            ],
            1,
            30,
            4,
        ),
    };
    assert_eq!(
        store
            .commit_batch(OwnerEpoch(5), &bad_first_parent, None)
            .expect_err("new thread entry with non-None parent must fail"),
        StoreError::EntryGap {
            thread_id: t_c.clone(),
            expected_parent: None,
            actual: EntryId(6),
        }
    );
    assert_eq!(store.load_thread(&t_c).unwrap(), None);

    // 5. Duplicate DirtyCut for the same thread within one batch is rejected.
    let dup_cut_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4_valid_a.clone()],
            },
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4_valid_a.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            30,
            4,
        ),
    };
    assert!(matches!(
        store.commit_batch(OwnerEpoch(5), &dup_cut_batch, None),
        Err(StoreError::Corrupted { .. })
    ));

    // 6. Corrupted RuntimeSnapshot (unsupported schema_version) is rejected atomically.
    let mut bad_snap_batch = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_a.clone(),
            previous_watermark: Some(EntryId(3)),
            new_watermark: Some(EntryId(4)),
            leaf_id: Some(EntryId(4)),
            entries: vec![e4_valid_a.clone()],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            30,
            4,
        ),
    };
    bad_snap_batch.snapshot.schema_version = 99;
    assert!(matches!(
        store.commit_batch(OwnerEpoch(5), &bad_snap_batch, None),
        Err(StoreError::Corrupted { .. })
    ));

    // Prove none of the rejected OwnerEpoch(5) batches bumped min_owner_epoch:
    // a valid commit at OwnerEpoch(3) MUST still succeed!
    let valid_batch3 = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: t_a.clone(),
            previous_watermark: Some(EntryId(3)),
            new_watermark: Some(EntryId(4)),
            leaf_id: Some(EntryId(4)),
            entries: vec![e4_valid_a.clone()],
        }],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            35,
            4,
        ),
    };
    store
        .commit_batch(OwnerEpoch(3), &valid_batch3, None)
        .expect("rejected batches must not have advanced min_owner_epoch");
    assert_eq!(
        store.load_thread(&t_a).unwrap().unwrap().entries,
        vec![e1, e3, e4_valid_a]
    );
    assert_eq!(
        store.load_checkpoint().unwrap(),
        Some(valid_batch3.snapshot)
    );
}

#[test]
fn memory_store_fencing_and_atomic_rejection_invariants() {
    let store = MemoryStore::new();
    assert_commit_batch_fencing_and_atomic_rejection_invariants(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_fencing_and_atomic_rejection_invariants() {
    let tmp = TempSqliteDb::new("fencing-rejection");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_commit_batch_fencing_and_atomic_rejection_invariants(&store);
}

fn assert_thread_lifecycle_fork_cold_load_orphan_scan_and_delete(store: &dyn Store) {
    let root = ThreadId::new("root");
    let child_fresh = ThreadId::new("root/child-fresh");
    let child_forked = ThreadId::new("root/child-forked");
    let missing_source = ThreadId::new("root/missing");

    // Seed root with a complete atomic prompt -> assistant(ToolUse) -> tool(ToolResult) group.
    let e1_prompt = msg_entry(1, None, MessageRole::User, "check build");
    let e2_tool_use = TranscriptEntry {
        entry_id: EntryId(2),
        parent_entry_id: Some(EntryId(1)),
        logical_time: LogicalTime::from_millis(20),
        run_id: Some(RunId(1)),
        step_id: Some(StepId(1)),
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage {
                role: MessageRole::Assistant,
                content: vec![ContentBlock::ToolUse {
                    call_id: ToolCallId::new("call-build"),
                    name: "run_check".to_string(),
                    arguments: json!({"target": "all"}),
                    extra: BTreeMap::new(),
                }],
                provider_metadata: BTreeMap::new(),
                extra: BTreeMap::new(),
            },
        },
    };
    let e3_tool_res = TranscriptEntry {
        entry_id: EntryId(3),
        parent_entry_id: Some(EntryId(2)),
        logical_time: LogicalTime::from_millis(30),
        run_id: Some(RunId(1)),
        step_id: Some(StepId(1)),
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage {
                role: MessageRole::Tool,
                content: vec![ContentBlock::ToolResult {
                    call_id: ToolCallId::new("call-build"),
                    content: json!({"status": "ok"}),
                    is_error: false,
                    extra: BTreeMap::new(),
                }],
                provider_metadata: BTreeMap::new(),
                extra: BTreeMap::new(),
            },
        },
    };

    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![DirtyCut {
            thread_id: root.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(3)),
            leaf_id: Some(EntryId(3)),
            entries: vec![e1_prompt.clone(), e2_tool_use.clone(), e3_tool_res.clone()],
        }],
        snapshot: build_snapshot(
            vec![(root.clone(), None, Some(EntryId(3)), Some(EntryId(3)))],
            1,
            30,
            2,
        ),
    };
    store
        .commit_batch(OwnerEpoch(2), &batch1, None)
        .expect("commit root at epoch 2");
    assert_eq!(store.scan_orphan_threads().unwrap(), Vec::<ThreadId>::new());

    // 1. create_thread fencing & validation invariants.
    let fresh_thread = StoredThread {
        thread_id: child_fresh.clone(),
        parent_thread_id: Some(root.clone()),
        leaf_id: None,
        persisted_watermark: None,
        entries: Vec::new(),
    };
    assert_eq!(
        store
            .create_thread(OwnerEpoch(1), &fresh_thread)
            .expect_err("stale epoch create_thread must fail"),
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(2),
            provided: OwnerEpoch(1),
        }
    );

    // Duplicate create_thread with higher epoch MUST fail WITHOUT advancing min_owner_epoch.
    let dup_root = StoredThread {
        thread_id: root.clone(),
        parent_thread_id: None,
        leaf_id: None,
        persisted_watermark: None,
        entries: Vec::new(),
    };
    assert_eq!(
        store
            .create_thread(OwnerEpoch(9), &dup_root)
            .expect_err("duplicate thread must fail"),
        StoreError::ThreadAlreadyExists {
            thread_id: root.clone(),
        }
    );

    // Gapped initial entries in create_thread MUST fail WITHOUT advancing epoch.
    let gapped_create = StoredThread {
        thread_id: ThreadId::new("root/bad-seed"),
        parent_thread_id: Some(root.clone()),
        leaf_id: Some(EntryId(3)),
        persisted_watermark: Some(EntryId(3)),
        entries: vec![e1_prompt.clone(), e3_tool_res.clone()],
    };
    assert!(matches!(
        store.create_thread(OwnerEpoch(9), &gapped_create),
        Err(StoreError::EntryGap { .. })
    ));
    assert_eq!(
        store.load_thread(&ThreadId::new("root/bad-seed")).unwrap(),
        None
    );

    // Valid create_thread at epoch 2 still succeeds (epoch was NOT bumped to 9).
    store
        .create_thread(OwnerEpoch(2), &fresh_thread)
        .expect("create fresh durable child at epoch 2");
    assert_eq!(
        store.load_thread(&child_fresh).unwrap(),
        Some(fresh_thread.clone())
    );
    assert_eq!(
        store.scan_orphan_threads().unwrap(),
        vec![child_fresh.clone()]
    );

    // 2. Atomic fork_thread carrying complete atomic assistant+tool group seed & leaf_id.
    let forked_seed = StoredThread {
        thread_id: child_forked.clone(),
        parent_thread_id: Some(root.clone()),
        leaf_id: Some(EntryId(3)),
        persisted_watermark: Some(EntryId(3)),
        entries: vec![e1_prompt.clone(), e2_tool_use.clone(), e3_tool_res.clone()],
    };

    // Stale epoch rejected.
    assert_eq!(
        store
            .fork_thread(OwnerEpoch(1), &root, &forked_seed)
            .expect_err("stale epoch fork_thread must fail"),
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(2),
            provided: OwnerEpoch(1),
        }
    );

    // Missing source rejected WITHOUT bumping epoch.
    assert_eq!(
        store
            .fork_thread(OwnerEpoch(9), &missing_source, &forked_seed)
            .expect_err("missing source must fail"),
        StoreError::ThreadNotFound {
            thread_id: missing_source,
        }
    );

    // Already existing target rejected WITHOUT bumping epoch.
    assert_eq!(
        store
            .fork_thread(OwnerEpoch(9), &root, &fresh_thread)
            .expect_err("existing target must fail"),
        StoreError::ThreadAlreadyExists {
            thread_id: child_fresh.clone(),
        }
    );

    // Gapped seed rejected WITHOUT creating partial fork or bumping epoch.
    let gapped_fork = StoredThread {
        thread_id: child_forked.clone(),
        parent_thread_id: Some(root.clone()),
        leaf_id: Some(EntryId(3)),
        persisted_watermark: Some(EntryId(3)),
        entries: vec![e1_prompt.clone(), e3_tool_res.clone()],
    };
    assert!(matches!(
        store.fork_thread(OwnerEpoch(9), &root, &gapped_fork),
        Err(StoreError::EntryGap { .. })
    ));
    assert_eq!(store.load_thread(&child_forked).unwrap(), None);

    // Valid atomic fork_thread at epoch 2 succeeds.
    store
        .fork_thread(OwnerEpoch(2), &root, &forked_seed)
        .expect("atomic fork_thread with full atomic tool group seed");

    // Cold LoadThread retrieves exact forked seed, leaf_id, watermark, parent_thread_id.
    let loaded_fork = store
        .load_thread(&child_forked)
        .expect("load forked")
        .expect("forked exists");
    assert_eq!(loaded_fork, forked_seed);

    // Both persisted-but-unattached Durable children appear in deterministic sorted orphan scan.
    assert_eq!(
        store.scan_orphan_threads().unwrap(),
        vec![child_forked.clone(), child_fresh.clone()]
    );

    // 3. Attach forked child in Checkpoint 2 & independently append to both root and fork.
    let e4_fork_next = msg_entry(4, Some(3), MessageRole::User, "fork follow-up");
    let e5_root_next = msg_entry(5, Some(3), MessageRole::User, "root follow-up");
    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: child_forked.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4_fork_next.clone()],
            },
            DirtyCut {
                thread_id: root.clone(),
                previous_watermark: Some(EntryId(3)),
                new_watermark: Some(EntryId(5)),
                leaf_id: Some(EntryId(5)),
                entries: vec![e5_root_next.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (root.clone(), None, Some(EntryId(5)), Some(EntryId(5))),
                (
                    child_forked.clone(),
                    Some(root.clone()),
                    Some(EntryId(4)),
                    Some(EntryId(4)),
                ),
            ],
            1,
            50,
            3,
        ),
    };
    store
        .commit_batch(OwnerEpoch(2), &batch2, None)
        .expect("attach and append forked child");

    // Once attached in latest checkpoint, child_forked is NO LONGER an orphan; child_fresh still is.
    assert_eq!(
        store.scan_orphan_threads().unwrap(),
        vec![child_fresh.clone()]
    );
    assert_eq!(
        store.load_thread(&child_forked).unwrap().unwrap().entries,
        vec![
            e1_prompt.clone(),
            e2_tool_use.clone(),
            e3_tool_res.clone(),
            e4_fork_next,
        ]
    );
    assert_eq!(
        store.load_thread(&root).unwrap().unwrap().entries,
        vec![
            e1_prompt.clone(),
            e2_tool_use.clone(),
            e3_tool_res.clone(),
            e5_root_next.clone(),
        ]
    );

    // 4. Idempotent delete_thread + epoch fencing + entry cascade isolation.
    assert_eq!(
        store
            .delete_thread(OwnerEpoch(1), &child_fresh)
            .expect_err("stale epoch delete_thread must fail"),
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(2),
            provided: OwnerEpoch(1),
        }
    );
    assert!(store.load_thread(&child_fresh).unwrap().is_some());

    // Delete orphan child_fresh while advancing OwnerEpoch to 4.
    store
        .delete_thread(OwnerEpoch(4), &child_fresh)
        .expect("delete orphan thread");
    assert_eq!(store.load_thread(&child_fresh).unwrap(), None);
    assert_eq!(store.scan_orphan_threads().unwrap(), Vec::<ThreadId>::new());

    // Second delete on same thread & delete on never-existed thread are both idempotent Ok(()).
    store
        .delete_thread(OwnerEpoch(4), &child_fresh)
        .expect("idempotent second delete");
    store
        .delete_thread(OwnerEpoch(4), &ThreadId::new("root/never-existed"))
        .expect("idempotent delete of non-existent thread");

    // Epoch 4 established by delete_thread fences epoch 3 across all mutating methods.
    assert_eq!(
        store
            .create_thread(OwnerEpoch(3), &fresh_thread)
            .expect_err("epoch 3 must be fenced by epoch 4"),
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(4),
            provided: OwnerEpoch(3),
        }
    );

    // Deleting child_forked removes its rows & entries without affecting root's entries.
    store
        .delete_thread(OwnerEpoch(4), &child_forked)
        .expect("delete forked child");
    assert_eq!(store.load_thread(&child_forked).unwrap(), None);
    assert_eq!(
        store.load_thread(&root).unwrap().unwrap().entries,
        vec![e1_prompt, e2_tool_use, e3_tool_res, e5_root_next]
    );

    // 5. Empty create_thread followed by first CommitBatch preserves parent_thread_id and appends entries.
    let child_created_then_committed = ThreadId::new("root/child-created-then-committed");
    store
        .create_thread(
            OwnerEpoch(4),
            &StoredThread {
                thread_id: child_created_then_committed.clone(),
                parent_thread_id: Some(root.clone()),
                leaf_id: None,
                persisted_watermark: None,
                entries: Vec::new(),
            },
        )
        .expect("create empty child");
    let e6_child = msg_entry(
        6,
        None,
        MessageRole::User,
        "first entry on pre-created child",
    );
    let batch3 = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: vec![DirtyCut {
            thread_id: child_created_then_committed.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(6)),
            leaf_id: Some(EntryId(6)),
            entries: vec![e6_child.clone()],
        }],
        snapshot: build_snapshot(
            vec![
                (root.clone(), None, Some(EntryId(5)), Some(EntryId(5))),
                (
                    child_created_then_committed.clone(),
                    Some(root.clone()),
                    Some(EntryId(6)),
                    Some(EntryId(6)),
                ),
            ],
            1,
            60,
            4,
        ),
    };
    store
        .commit_batch(OwnerEpoch(4), &batch3, None)
        .expect("commit first entries on pre-created child");
    let loaded_created = store
        .load_thread(&child_created_then_committed)
        .unwrap()
        .expect("pre-created child exists");
    assert_eq!(loaded_created.parent_thread_id, Some(root));
    assert_eq!(loaded_created.leaf_id, Some(EntryId(6)));
    assert_eq!(loaded_created.persisted_watermark, Some(EntryId(6)));
    assert_eq!(loaded_created.entries, vec![e6_child]);
    assert_eq!(store.scan_orphan_threads().unwrap(), Vec::<ThreadId>::new());
}

#[test]
fn memory_store_thread_lifecycle_fork_cold_load_orphan_and_delete() {
    let store = MemoryStore::new();
    assert_thread_lifecycle_fork_cold_load_orphan_scan_and_delete(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_thread_lifecycle_fork_cold_load_orphan_and_delete() {
    let tmp = TempSqliteDb::new("thread-lifecycle");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_thread_lifecycle_fork_cold_load_orphan_scan_and_delete(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_mid_transaction_commit_batch_failure_rolls_back_to_previous_checkpoint() {
    let tmp = TempSqliteDb::new("mid-tx-rollback");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");

    let t_a = ThreadId::new("thread-a");
    let t_b = ThreadId::new("thread-b");
    let e1 = msg_entry(1, None, MessageRole::User, "a1");
    let e2 = msg_entry(2, None, MessageRole::User, "b1");
    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(1)),
                leaf_id: Some(EntryId(1)),
                entries: vec![e1.clone()],
            },
            DirtyCut {
                thread_id: t_b.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(2)),
                leaf_id: Some(EntryId(2)),
                entries: vec![e2.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(1)), Some(EntryId(1))),
                (t_b.clone(), None, Some(EntryId(2)), Some(EntryId(2))),
            ],
            1,
            20,
            2,
        ),
    };
    let ext1 = CommitExtension::new()
        .with_idempotency_key("idem-cp-1")
        .with_outbox_payload(json!({"checkpoint": 1}));
    store
        .commit_batch(OwnerEpoch(1), &batch1, Some(&ext1))
        .expect("commit confirmed checkpoint 1");

    // Prepare valid multi-thread Checkpoint 2 attempting to advance both threads, epoch 2, and extension 2.
    let e3 = msg_entry(3, Some(1), MessageRole::Assistant, "a2");
    let e4 = msg_entry(4, Some(2), MessageRole::Assistant, "b2");
    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: t_a.clone(),
                previous_watermark: Some(EntryId(1)),
                new_watermark: Some(EntryId(3)),
                leaf_id: Some(EntryId(3)),
                entries: vec![e3.clone()],
            },
            DirtyCut {
                thread_id: t_b.clone(),
                previous_watermark: Some(EntryId(2)),
                new_watermark: Some(EntryId(4)),
                leaf_id: Some(EntryId(4)),
                entries: vec![e4.clone()],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (t_a.clone(), None, Some(EntryId(3)), Some(EntryId(3))),
                (t_b.clone(), None, Some(EntryId(4)), Some(EntryId(4))),
            ],
            1,
            40,
            3,
        ),
    };
    let ext2 = CommitExtension::new()
        .with_idempotency_key("idem-cp-2")
        .with_outbox_payload(json!({"checkpoint": 2}));

    // Fault Case A: Fail mid-transaction AFTER thread-a's rows/entries were already written,
    // right when inserting thread-b's entry.
    let fault_conn = rusqlite::Connection::open(tmp.path()).expect("open fault conn");
    fault_conn
        .execute_batch(
            "CREATE TRIGGER fault_mid_tx_thread_b_entry
             BEFORE INSERT ON thread_entries
             WHEN NEW.thread_id = 'thread-b' AND NEW.entry_id = 4
             BEGIN
                 SELECT RAISE(ABORT, 'simulated mid-transaction fault during thread-b entry insert');
             END;",
        )
        .expect("install fault trigger A");

    let err_a = store
        .commit_batch(OwnerEpoch(2), &batch2, Some(&ext2))
        .expect_err("mid-tx fault A must fail CommitBatch");
    assert!(matches!(
        err_a,
        StoreError::Corrupted { .. } | StoreError::Transient { .. }
    ));

    fault_conn
        .execute_batch("DROP TRIGGER fault_mid_tx_thread_b_entry;")
        .expect("drop fault trigger A");

    // Verify complete rollback to Checkpoint 1 via BOTH live handle and fresh reopen from disk.
    for handle in [
        &store,
        &SqliteStore::open(tmp.path()).expect("reopen after fault A"),
    ] {
        assert_eq!(
            handle.load_checkpoint().unwrap(),
            Some(batch1.snapshot.clone())
        );
        let a = handle.load_thread(&t_a).unwrap().unwrap();
        assert_eq!(a.entries, vec![e1.clone()]);
        assert_eq!(a.leaf_id, Some(EntryId(1)));
        assert_eq!(a.persisted_watermark, Some(EntryId(1)));
        let b = handle.load_thread(&t_b).unwrap().unwrap();
        assert_eq!(b.entries, vec![e2.clone()]);
        assert_eq!(b.leaf_id, Some(EntryId(2)));
        assert_eq!(b.persisted_watermark, Some(EntryId(2)));
        assert_eq!(handle.load_commit_extension(CheckpointId(2)).unwrap(), None);
        assert_eq!(
            handle.load_commit_extension(CheckpointId(1)).unwrap(),
            Some(ext1.clone())
        );
    }

    // OwnerEpoch must NOT have been bumped to 2 by the rolled-back transaction.
    store
        .commit_batch(OwnerEpoch(1), &batch1, Some(&ext1))
        .expect("epoch 1 still valid after rolled-back epoch 2 tx");

    // Fault Case B: Fail mid-transaction AFTER ALL dirty cuts, entries, AND commit_batches were written,
    // right on the final store_meta checkpoint update.
    fault_conn
        .execute_batch(
            "CREATE TRIGGER fault_mid_tx_store_meta
             BEFORE UPDATE ON store_meta
             WHEN NEW.latest_checkpoint_id = 2
             BEGIN
                 SELECT RAISE(ABORT, 'simulated mid-transaction fault during store_meta checkpoint update');
             END;",
        )
        .expect("install fault trigger B");

    let err_b = store
        .commit_batch(OwnerEpoch(2), &batch2, Some(&ext2))
        .expect_err("mid-tx fault B must fail CommitBatch");
    assert!(matches!(
        err_b,
        StoreError::Corrupted { .. } | StoreError::Transient { .. }
    ));

    fault_conn
        .execute_batch("DROP TRIGGER fault_mid_tx_store_meta;")
        .expect("drop fault trigger B");
    drop(fault_conn);

    // Reopen fresh from disk and assert zero half-committed dirty prefix or extension residue.
    let reopened = SqliteStore::open(tmp.path()).expect("reopen after fault B");
    assert_eq!(
        reopened.load_checkpoint().unwrap(),
        Some(batch1.snapshot.clone())
    );
    let a = reopened.load_thread(&t_a).unwrap().unwrap();
    assert_eq!(a.entries, vec![e1.clone()]);
    assert_eq!(a.leaf_id, Some(EntryId(1)));
    assert_eq!(a.persisted_watermark, Some(EntryId(1)));
    let b = reopened.load_thread(&t_b).unwrap().unwrap();
    assert_eq!(b.entries, vec![e2.clone()]);
    assert_eq!(b.leaf_id, Some(EntryId(2)));
    assert_eq!(b.persisted_watermark, Some(EntryId(2)));
    assert_eq!(
        reopened.load_commit_extension(CheckpointId(2)).unwrap(),
        None
    );

    // Once fault clears, retrying the exact same CommitBatch succeeds cleanly.
    let receipt2 = reopened
        .commit_batch(OwnerEpoch(2), &batch2, Some(&ext2))
        .expect("retry batch2 after rollback succeeds");
    assert_eq!(receipt2.checkpoint_id, CheckpointId(2));
    assert_eq!(receipt2.owner_epoch, OwnerEpoch(2));
    assert_eq!(
        reopened.load_checkpoint().unwrap(),
        Some(batch2.snapshot.clone())
    );
    assert_eq!(
        reopened.load_thread(&t_a).unwrap().unwrap().entries,
        vec![e1, e3]
    );
    assert_eq!(
        reopened.load_thread(&t_b).unwrap().unwrap().entries,
        vec![e2, e4]
    );
    assert_eq!(
        reopened.load_commit_extension(CheckpointId(2)).unwrap(),
        Some(ext2)
    );
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_mid_transaction_fork_thread_failure_rolls_back_atomically() {
    let tmp = TempSqliteDb::new("mid-tx-fork-rollback");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");

    let root = ThreadId::new("root");
    let fork_tid = ThreadId::new("root/fork-atomic");
    let e1 = msg_entry(1, None, MessageRole::User, "p1");
    let e2 = msg_entry(2, Some(1), MessageRole::Assistant, "a1");
    let e3 = msg_entry(3, Some(2), MessageRole::Tool, "t1");

    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![DirtyCut {
            thread_id: root.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(3)),
            leaf_id: Some(EntryId(3)),
            entries: vec![e1.clone(), e2.clone(), e3.clone()],
        }],
        snapshot: build_snapshot(
            vec![(root.clone(), None, Some(EntryId(3)), Some(EntryId(3)))],
            1,
            30,
            2,
        ),
    };
    store
        .commit_batch(OwnerEpoch(1), &batch1, None)
        .expect("commit root");

    let fork_seed = StoredThread {
        thread_id: fork_tid.clone(),
        parent_thread_id: Some(root.clone()),
        leaf_id: Some(EntryId(3)),
        persisted_watermark: Some(EntryId(3)),
        entries: vec![e1, e2, e3],
    };

    // Fail on the 3rd seed entry AFTER threads row and entries 1 & 2 were inserted.
    let fault_conn = rusqlite::Connection::open(tmp.path()).expect("open fault conn");
    fault_conn
        .execute_batch(
            "CREATE TRIGGER fault_mid_tx_fork_entry
             BEFORE INSERT ON thread_entries
             WHEN NEW.thread_id = 'root/fork-atomic' AND NEW.entry_id = 3
             BEGIN
                 SELECT RAISE(ABORT, 'simulated mid-tx fork_thread fault');
             END;",
        )
        .expect("install fork fault trigger");

    store
        .fork_thread(OwnerEpoch(5), &root, &fork_seed)
        .expect_err("mid-tx fork_thread fault must fail");

    fault_conn
        .execute_batch("DROP TRIGGER fault_mid_tx_fork_entry;")
        .expect("drop fork fault trigger");
    drop(fault_conn);

    // Fresh handle from disk sees ZERO partial fork row or partial entries and unchanged OwnerEpoch(1).
    let reopened = SqliteStore::open(tmp.path()).expect("reopen after fork rollback");
    assert_eq!(reopened.load_thread(&fork_tid).unwrap(), None);
    assert_eq!(
        reopened.scan_orphan_threads().unwrap(),
        Vec::<ThreadId>::new()
    );

    // Retrying at OwnerEpoch(1) proves epoch was not bumped and fork succeeds atomically.
    reopened
        .fork_thread(OwnerEpoch(1), &root, &fork_seed)
        .expect("retry fork_thread at epoch 1 succeeds");
    assert_eq!(reopened.load_thread(&fork_tid).unwrap(), Some(fork_seed));
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_persists_full_state_epoch_idempotency_and_orphans_across_reopen() {
    let tmp = TempSqliteDb::new("cross-reopen");
    let root = ThreadId::new("root");
    let orphan = ThreadId::new("root/child-orphan");
    let e1 = msg_entry(1, None, MessageRole::User, "hello persistent wal");
    let e2 = msg_entry(2, Some(1), MessageRole::Assistant, "persisted answer");

    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![DirtyCut {
            thread_id: root.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(1)),
            leaf_id: Some(EntryId(1)),
            entries: vec![e1.clone()],
        }],
        snapshot: build_snapshot(
            vec![(root.clone(), None, Some(EntryId(1)), Some(EntryId(1)))],
            1,
            10,
            2,
        ),
    };
    let ext1 = CommitExtension::new()
        .with_idempotency_key("reopen-idem-1")
        .with_outbox_payload(json!({"durable_outbox": [1, 2, 3]}));

    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: vec![DirtyCut {
            thread_id: root.clone(),
            previous_watermark: Some(EntryId(1)),
            new_watermark: Some(EntryId(2)),
            leaf_id: Some(EntryId(2)),
            entries: vec![e2.clone()],
        }],
        snapshot: build_snapshot(
            vec![(root.clone(), None, Some(EntryId(2)), Some(EntryId(2)))],
            2,
            20,
            3,
        ),
    };

    // Process life 1: commit batches, advance OwnerEpoch to 5, create orphan child, then drop.
    {
        let store1 = SqliteStore::open(tmp.path()).expect("open life 1");
        store1
            .commit_batch(OwnerEpoch(1), &batch1, Some(&ext1))
            .expect("commit batch1");
        store1
            .commit_batch(OwnerEpoch(5), &batch2, None)
            .expect("commit batch2 at epoch 5");
        store1
            .create_thread(
                OwnerEpoch(5),
                &StoredThread {
                    thread_id: orphan.clone(),
                    parent_thread_id: Some(root.clone()),
                    leaf_id: None,
                    persisted_watermark: None,
                    entries: Vec::new(),
                },
            )
            .expect("create orphan child");
    }

    // Process life 2: reopen same SQLite WAL file and verify every invariant survived restart.
    {
        let store2 = SqliteStore::open(tmp.path()).expect("open life 2");
        assert_eq!(store2.journal_mode().unwrap().to_lowercase(), "wal");
        assert_eq!(store2.schema_version().unwrap(), SQLITE_SCHEMA_VERSION);
        assert_eq!(
            store2.load_checkpoint().unwrap(),
            Some(batch2.snapshot.clone())
        );
        assert_eq!(
            store2.load_commit_extension(CheckpointId(1)).unwrap(),
            Some(ext1.clone())
        );
        assert_eq!(store2.load_commit_extension(CheckpointId(2)).unwrap(), None);

        let loaded_root = store2.load_thread(&root).unwrap().expect("root persisted");
        assert_eq!(loaded_root.entries, vec![e1, e2]);
        assert_eq!(loaded_root.leaf_id, Some(EntryId(2)));
        assert_eq!(loaded_root.persisted_watermark, Some(EntryId(2)));
        assert_eq!(store2.scan_orphan_threads().unwrap(), vec![orphan.clone()]);

        // Persisted OwnerEpoch(5) STILL fences OwnerEpoch(4) across restarts!
        assert_eq!(
            store2
                .commit_batch(OwnerEpoch(4), &batch2, None)
                .expect_err("stale epoch 4 must be rejected after reopen"),
            StoreError::StaleOwnerEpoch {
                expected_min: OwnerEpoch(5),
                provided: OwnerEpoch(4),
            }
        );

        // Idempotent replay of CheckpointId(1) at epoch 5 still succeeds without regressing CheckpointId(2).
        store2
            .commit_batch(OwnerEpoch(5), &batch1, Some(&ext1))
            .expect("idempotent replay across reopen");
        assert_eq!(
            store2.load_checkpoint().unwrap(),
            Some(batch2.snapshot.clone())
        );

        // Delete orphan cleanly in life 2.
        store2
            .delete_thread(OwnerEpoch(5), &orphan)
            .expect("delete orphan in life 2");
    }

    // Process life 3: confirm orphan deletion persisted durably.
    let store3 = SqliteStore::open(tmp.path()).expect("open life 3");
    assert_eq!(store3.load_thread(&orphan).unwrap(), None);
    assert_eq!(
        store3.scan_orphan_threads().unwrap(),
        Vec::<ThreadId>::new()
    );
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_concurrent_wal_reader_never_observes_torn_state() {
    let tmp = TempSqliteDb::new("concurrent-wal");
    let writer = SqliteStore::open(tmp.path()).expect("open writer");
    let reader = SqliteStore::open(tmp.path()).expect("open reader");

    let t_a = ThreadId::new("thread-a");
    let t_b = ThreadId::new("thread-b");
    let total_batches = 20u64;

    let reader_handle = std::thread::spawn(move || {
        let mut last_seen_time = 0u64;
        loop {
            if let Some(snap) = reader.load_checkpoint().expect("reader load_checkpoint") {
                let ts = snap.last_logical_time.as_millis();
                assert!(
                    ts >= last_seen_time,
                    "checkpoint time regressed from {last_seen_time} to {ts}"
                );
                last_seen_time = ts;

                // Both thread_a and thread_b are always updated in lockstep in every batch;
                // verify reader never observes a torn half-batch checkpoint!
                let a = reader
                    .load_thread(&ThreadId::new("thread-a"))
                    .expect("read a")
                    .expect("a exists once checkpoint exists");
                let b = reader
                    .load_thread(&ThreadId::new("thread-b"))
                    .expect("read b")
                    .expect("b exists once checkpoint exists");
                assert!(a.entries.len() >= (ts / 100) as usize);
                assert!(b.entries.len() >= (ts / 100) as usize);

                if ts == total_batches * 100 {
                    break;
                }
            }
            std::thread::yield_now();
        }
    });

    let mut prev_a: Option<EntryId> = None;
    let mut prev_b: Option<EntryId> = None;
    let mut next_entry = 1u64;
    for cp in 1..=total_batches {
        let ea_id = next_entry;
        next_entry += 1;
        let eb_id = next_entry;
        next_entry += 1;

        let ea = msg_entry(ea_id, prev_a.map(|id| id.0), MessageRole::User, "a");
        let eb = msg_entry(eb_id, prev_b.map(|id| id.0), MessageRole::User, "b");
        let batch = CommitBatch {
            checkpoint_id: CheckpointId(cp),
            dirty_cuts: vec![
                DirtyCut {
                    thread_id: t_a.clone(),
                    previous_watermark: prev_a,
                    new_watermark: Some(EntryId(ea_id)),
                    leaf_id: Some(EntryId(ea_id)),
                    entries: vec![ea],
                },
                DirtyCut {
                    thread_id: t_b.clone(),
                    previous_watermark: prev_b,
                    new_watermark: Some(EntryId(eb_id)),
                    leaf_id: Some(EntryId(eb_id)),
                    entries: vec![eb],
                },
            ],
            snapshot: build_snapshot(
                vec![
                    (
                        t_a.clone(),
                        None,
                        Some(EntryId(ea_id)),
                        Some(EntryId(ea_id)),
                    ),
                    (
                        t_b.clone(),
                        None,
                        Some(EntryId(eb_id)),
                        Some(EntryId(eb_id)),
                    ),
                ],
                1,
                cp * 100,
                cp + 1,
            ),
        };
        writer
            .commit_batch(OwnerEpoch(1), &batch, None)
            .expect("commit batch");
        prev_a = Some(EntryId(ea_id));
        prev_b = Some(EntryId(eb_id));
    }

    reader_handle.join().expect("reader thread joined cleanly");
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_rejects_corrupted_file_and_corrupted_snapshot_json() {
    // 1. Non-SQLite garbage file fails cleanly with StoreError::Corrupted.
    let tmp_bad = TempSqliteDb::new("corrupt-file");
    fs::write(tmp_bad.path(), b"not a valid sqlite database file at all").expect("write garbage");
    let err = SqliteStore::open(tmp_bad.path()).expect_err("corrupted db file must fail");
    assert!(
        matches!(err, StoreError::Corrupted { .. }),
        "expected Corrupted for non-SQLite file, got {err:?}"
    );

    // 2. Corrupted/unsupported RuntimeSnapshot schema_version inside store_meta surfaces StoreError::Corrupted.
    let tmp_snap = TempSqliteDb::new("corrupt-snap");
    let store = SqliteStore::open(tmp_snap.path()).expect("open valid db");
    let raw = rusqlite::Connection::open(tmp_snap.path()).expect("open raw conn");
    raw.execute(
        "UPDATE store_meta SET latest_checkpoint_id = 1, latest_snapshot_json = ?1 WHERE id = 1",
        rusqlite::params![r#"{"schema_version": 999, "future_field": true}"#],
    )
    .expect("inject future snapshot json");
    drop(raw);

    let snap_err = store
        .load_checkpoint()
        .expect_err("unsupported snapshot schema_version must fail");
    assert!(
        matches!(snap_err, StoreError::Corrupted { .. }),
        "expected Corrupted for unsupported snapshot schema_version, got {snap_err:?}"
    );
}

#[test]
fn store_error_maps_deterministically_to_operation_error_codes() {
    use agentkit_runtime_core::{OperationErrorKind, StorageFailureKind};

    let cases = [
        (
            StoreError::StaleOwnerEpoch {
                expected_min: OwnerEpoch(3),
                provided: OwnerEpoch(1),
            },
            StorageFailureKind::StaleOwnerEpoch,
            "stale_owner_epoch",
        ),
        (
            StoreError::StaleWatermark {
                thread_id: ThreadId::new("t1"),
                persisted: Some(EntryId(2)),
                provided: Some(EntryId(1)),
            },
            StorageFailureKind::StaleWatermark,
            "stale_watermark",
        ),
        (
            StoreError::EntryGap {
                thread_id: ThreadId::new("t1"),
                expected_parent: Some(EntryId(2)),
                actual: EntryId(5),
            },
            StorageFailureKind::EntryGap,
            "entry_gap",
        ),
        (
            StoreError::ThreadNotFound {
                thread_id: ThreadId::new("t1"),
            },
            StorageFailureKind::NotFound,
            "storage_not_found",
        ),
        (
            StoreError::ThreadAlreadyExists {
                thread_id: ThreadId::new("t1"),
            },
            StorageFailureKind::Corrupted,
            "storage_corrupted",
        ),
        (
            StoreError::Transient {
                message: "disk busy".to_string(),
            },
            StorageFailureKind::Transient,
            "storage_transient",
        ),
        (
            StoreError::Corrupted {
                message: "bad checksum".to_string(),
            },
            StorageFailureKind::Corrupted,
            "storage_corrupted",
        ),
    ];

    for (store_err, expected_kind, expected_code) in cases {
        let op_err = store_err.to_operation_error();
        assert_eq!(op_err.code, expected_code);
        assert_eq!(
            op_err.kind,
            OperationErrorKind::Storage {
                failure_kind: expected_kind
            }
        );
    }
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_concurrent_wal_open_and_close_never_deadlocks() {
    let tmp = TempSqliteDb::new("wal-open-close-stress");
    let path = tmp.path().to_path_buf();

    // Seed initial WAL database with one committed checkpoint.
    let root = ThreadId::new("root");
    let e1 = msg_entry(1, None, MessageRole::User, "seed");
    let seed_batch = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![DirtyCut {
            thread_id: root.clone(),
            previous_watermark: None,
            new_watermark: Some(EntryId(1)),
            leaf_id: Some(EntryId(1)),
            entries: vec![e1],
        }],
        snapshot: build_snapshot(
            vec![(root.clone(), None, Some(EntryId(1)), Some(EntryId(1)))],
            1,
            10,
            2,
        ),
    };
    {
        let store = SqliteStore::open(&path).expect("open seed store");
        store
            .commit_batch(OwnerEpoch(1), &seed_batch, None)
            .expect("commit seed batch");
    }

    // Hammer concurrent open + read + drop on the SAME WAL file across 8 threads.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let p = path.clone();
        let tid = root.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..25 {
                let s = SqliteStore::open(&p).expect("concurrent reopen");
                let cp = s.load_checkpoint().expect("load checkpoint");
                assert!(cp.is_some());
                let th = s.load_thread(&tid).expect("load thread");
                assert_eq!(th.unwrap().leaf_id, Some(EntryId(1)));
                drop(s);
            }
        }));
    }
    for h in handles {
        h.join().expect("open/close stress thread must not panic");
    }
}

fn assert_scan_orphan_threads_excludes_unattached_root_threads(store: &dyn Store) {
    let attached_root = ThreadId::new("root-attached");
    let unattached_root = ThreadId::new("root-unattached");
    let orphan_child = ThreadId::new("root-attached/child-orphan");
    let attached_child = ThreadId::new("root-attached/child-attached");

    // 1. Before any checkpoint exists, create an unattached root thread (parent_thread_id == None)
    //    and an unattached Durable child thread (parent_thread_id == Some(...)).
    store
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
        .expect("create unattached root thread");
    store
        .create_thread(
            OwnerEpoch(1),
            &StoredThread {
                thread_id: orphan_child.clone(),
                parent_thread_id: Some(attached_root.clone()),
                leaf_id: None,
                persisted_watermark: None,
                entries: Vec::new(),
            },
        )
        .expect("create orphan child thread");

    // Only the unattached Durable child thread may be reported as an orphan; root is NEVER an orphan.
    assert_eq!(
        store.scan_orphan_threads().expect("scan before checkpoint"),
        vec![orphan_child.clone()]
    );

    // 2. Commit a checkpoint that contains `attached_root` and `attached_child`, leaving
    //    `unattached_root` AND `orphan_child` absent from the checkpoint.
    let e1 = msg_entry(1, None, MessageRole::User, "attached root prompt");
    let e2 = msg_entry(2, None, MessageRole::User, "attached child prompt");
    let batch = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: vec![
            DirtyCut {
                thread_id: attached_root.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(1)),
                leaf_id: Some(EntryId(1)),
                entries: vec![e1],
            },
            DirtyCut {
                thread_id: attached_child.clone(),
                previous_watermark: None,
                new_watermark: Some(EntryId(2)),
                leaf_id: Some(EntryId(2)),
                entries: vec![e2],
            },
        ],
        snapshot: build_snapshot(
            vec![
                (
                    attached_root.clone(),
                    None,
                    Some(EntryId(1)),
                    Some(EntryId(1)),
                ),
                (
                    attached_child.clone(),
                    Some(attached_root.clone()),
                    Some(EntryId(2)),
                    Some(EntryId(2)),
                ),
            ],
            1,
            20,
            2,
        ),
    };
    store
        .commit_batch(OwnerEpoch(1), &batch, None)
        .expect("commit checkpoint");

    assert_eq!(
        store.scan_orphan_threads().expect("scan after checkpoint"),
        vec![orphan_child.clone()],
        "unattached root thread (parent_thread_id == None) MUST NOT be reported by scan_orphan_threads"
    );
    // Unattached root remains intact on disk.
    assert!(
        store
            .load_thread(&unattached_root)
            .expect("load root")
            .is_some()
    );
}

#[test]
fn memory_store_scan_orphan_threads_excludes_unattached_root_threads() {
    let store = MemoryStore::new();
    assert_scan_orphan_threads_excludes_unattached_root_threads(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_scan_orphan_threads_excludes_unattached_root_threads() {
    let tmp = TempSqliteDb::new("orphan-excludes-roots");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_scan_orphan_threads_excludes_unattached_root_threads(&store);
}

fn assert_snapshot_only_commit_batch_contract(store: &dyn Store) {
    let root = ThreadId::new("root");

    // 1. First-ever checkpoint may be snapshot-only (empty dirty_cuts).
    let mut snap1 = build_snapshot(vec![(root.clone(), None, None, None)], 1, 10, 2);
    snap1.threads[0].status = ThreadStatus::Closed;
    let batch1 = CommitBatch {
        checkpoint_id: CheckpointId(1),
        dirty_cuts: Vec::new(),
        snapshot: snap1.clone(),
    };
    let ext1 = CommitExtension::new()
        .with_idempotency_key("snap-only-1")
        .with_outbox_payload(json!({"event": "thread_closed"}));
    let r1 = store
        .commit_batch(OwnerEpoch(2), &batch1, Some(&ext1))
        .expect("commit first snapshot-only batch");
    assert_eq!(r1.checkpoint_id, CheckpointId(1));
    assert_eq!(store.load_checkpoint().unwrap(), Some(snap1.clone()));
    assert_eq!(
        store.load_commit_extension(CheckpointId(1)).unwrap(),
        Some(ext1.clone())
    );

    // 2. Duplicate replay is idempotent; conflicting snapshot-only payload is rejected.
    store
        .commit_batch(OwnerEpoch(2), &batch1, Some(&ext1))
        .expect("idempotent snapshot-only replay");
    let mut bad_replay = batch1.clone();
    bad_replay.snapshot.runtime_incarnation = RuntimeIncarnation(9);
    assert!(matches!(
        store.commit_batch(OwnerEpoch(2), &bad_replay, Some(&ext1)),
        Err(StoreError::Corrupted { .. })
    ));
    assert_eq!(store.load_checkpoint().unwrap(), Some(snap1.clone()));

    // 3. Stale OwnerEpoch on snapshot-only CommitBatch is rejected atomically without mutation.
    let snap2 = build_snapshot(vec![(root.clone(), None, None, None)], 2, 20, 3);
    let batch2 = CommitBatch {
        checkpoint_id: CheckpointId(2),
        dirty_cuts: Vec::new(),
        snapshot: snap2.clone(),
    };
    assert_eq!(
        store
            .commit_batch(OwnerEpoch(1), &batch2, None)
            .expect_err("stale owner epoch must fail"),
        StoreError::StaleOwnerEpoch {
            expected_min: OwnerEpoch(2),
            provided: OwnerEpoch(1),
        }
    );
    assert_eq!(store.load_checkpoint().unwrap(), Some(snap1));

    // 4. Valid snapshot-only CheckpointId(2) updates RuntimeIncarnation & IdCounters atomically.
    store
        .commit_batch(OwnerEpoch(3), &batch2, None)
        .expect("commit snapshot-only batch2");
    assert_eq!(store.load_checkpoint().unwrap(), Some(snap2));
}

#[test]
fn memory_store_snapshot_only_commit_batch_fencing_and_idempotency() {
    let store = MemoryStore::new();
    assert_snapshot_only_commit_batch_contract(&store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_store_snapshot_only_commit_batch_fencing_idempotency_and_rollback() {
    let tmp = TempSqliteDb::new("snapshot-only-commit");
    let store = SqliteStore::open(tmp.path()).expect("open sqlite");
    assert_snapshot_only_commit_batch_contract(&store);

    // Inject mid-transaction fault on store_meta update during snapshot-only CheckpointId(3)
    // and prove atomic rollback preserves CheckpointId(2) and OwnerEpoch(3)!
    let prev_snap = store.load_checkpoint().unwrap().expect("cp2 snapshot");
    let fault_conn = rusqlite::Connection::open(tmp.path()).expect("open fault conn");
    fault_conn
        .execute_batch(
            "CREATE TRIGGER fault_snapshot_only_meta
             BEFORE UPDATE ON store_meta
             BEGIN
                 SELECT RAISE(ABORT, 'injected mid-tx snapshot-only fault');
             END;",
        )
        .expect("install fault trigger");

    let mut snap3 = prev_snap.clone();
    snap3.runtime_incarnation = RuntimeIncarnation(3);
    snap3.counters.next_checkpoint_id = 4;
    let batch3 = CommitBatch {
        checkpoint_id: CheckpointId(3),
        dirty_cuts: Vec::new(),
        snapshot: snap3,
    };
    store
        .commit_batch(OwnerEpoch(9), &batch3, None)
        .expect_err("mid-tx fault must fail snapshot-only batch3");

    fault_conn
        .execute_batch("DROP TRIGGER fault_snapshot_only_meta;")
        .expect("drop trigger");
    drop(fault_conn);
    drop(store);

    let reopened = SqliteStore::open(tmp.path()).expect("reopen sqlite");
    assert_eq!(reopened.load_checkpoint().unwrap(), Some(prev_snap));
    // Epoch was NOT bumped to 9 by rolled-back batch3, so OwnerEpoch(3) still commits batch3!
    reopened
        .commit_batch(OwnerEpoch(3), &batch3, None)
        .expect("retry snapshot-only batch3 at epoch 3 succeeds");
    assert_eq!(
        reopened
            .load_checkpoint()
            .unwrap()
            .unwrap()
            .runtime_incarnation,
        RuntimeIncarnation(3)
    );
}
