use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use agentkit_runtime_core::{
    CheckpointId, CommitBatch, EntryId, RuntimeSnapshot, ThreadId, TranscriptEntry,
};
use rusqlite::{
    Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior, params,
};

use crate::validation::{
    validate_checkpoint_id, validate_dirty_cut, validate_owner_epoch, validate_snapshot,
    validate_stored_thread,
};
use crate::{CommitExtension, CommitReceipt, OwnerEpoch, Store, StoreError, StoredThread};

/// Current explicit SQLite storage schema migration version for `SqliteStore`.
pub const SQLITE_SCHEMA_VERSION: u32 = 1;

struct Migration {
    version: u32,
    name: &'static str,
    sql: &'static str,
}

const MIGRATIONS: &[Migration] = &[Migration {
    version: 1,
    name: "initial_atomic_commit_batch_schema",
    sql: r#"
CREATE TABLE store_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    min_owner_epoch INTEGER CHECK (min_owner_epoch IS NULL OR min_owner_epoch >= 1),
    latest_checkpoint_id INTEGER CHECK (latest_checkpoint_id IS NULL OR latest_checkpoint_id >= 1),
    latest_snapshot_json TEXT
);

INSERT INTO store_meta (id, min_owner_epoch, latest_checkpoint_id, latest_snapshot_json)
VALUES (1, NULL, NULL, NULL);

CREATE TABLE commit_batches (
    checkpoint_id INTEGER PRIMARY KEY CHECK (checkpoint_id >= 1),
    owner_epoch INTEGER NOT NULL CHECK (owner_epoch >= 1),
    batch_json TEXT NOT NULL,
    has_extension INTEGER NOT NULL DEFAULT 0 CHECK (has_extension IN (0, 1)),
    idempotency_key TEXT,
    outbox_payload_json TEXT
);

CREATE INDEX idx_commit_batches_idempotency_key
    ON commit_batches (idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE threads (
    thread_id TEXT PRIMARY KEY CHECK (length(trim(thread_id)) > 0),
    parent_thread_id TEXT,
    leaf_id INTEGER CHECK (leaf_id IS NULL OR leaf_id >= 0),
    persisted_watermark INTEGER CHECK (persisted_watermark IS NULL OR persisted_watermark >= 0),
    CHECK (
        (persisted_watermark IS NULL AND leaf_id IS NULL)
        OR (persisted_watermark IS NOT NULL AND leaf_id IS NOT NULL AND persisted_watermark <= leaf_id)
    )
);

CREATE TABLE thread_entries (
    thread_id TEXT NOT NULL,
    entry_id INTEGER NOT NULL CHECK (entry_id >= 0),
    parent_entry_id INTEGER CHECK (parent_entry_id IS NULL OR parent_entry_id >= 0),
    logical_time_ms INTEGER NOT NULL CHECK (logical_time_ms >= 0),
    entry_json TEXT NOT NULL,
    PRIMARY KEY (thread_id, entry_id),
    FOREIGN KEY (thread_id) REFERENCES threads (thread_id) ON DELETE CASCADE
);
"#,
}];

/// Process-wide serialization lock around SQLite WAL connection open and close.
/// Works around an upstream SQLite 3.51.1 Unix VFS lock-order inversion between
/// `findReusableFd` (during open) and `sqlite3WalClose -> unixLock -> unixIsSharingShmNode`
/// (during close) when connections to WAL databases are opened and closed concurrently.
static SQLITE_OPEN_CLOSE_LOCK: Mutex<()> = Mutex::new(());

struct ConnGuard<'a> {
    guard: MutexGuard<'a, Option<Connection>>,
}

impl Deref for ConnGuard<'_> {
    type Target = Connection;

    fn deref(&self) -> &Self::Target {
        self.guard
            .as_ref()
            .expect("sqlite connection is present while SqliteStore is live")
    }
}

impl DerefMut for ConnGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard
            .as_mut()
            .expect("sqlite connection is present while SqliteStore is live")
    }
}

/// Durable SQLite (WAL mode) `Store` adapter backed by single-transaction atomic `CommitBatch`
/// persistence and explicit versioned schema migrations (ADR-0001).
#[derive(Debug)]
pub struct SqliteStore {
    path: PathBuf,
    conn: Mutex<Option<Connection>>,
}

impl Drop for SqliteStore {
    fn drop(&mut self) {
        let _lifecycle_guard = SQLITE_OPEN_CLOSE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let conn = self
            .conn
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        drop(conn);
    }
}

impl SqliteStore {
    /// Opens or creates a file-backed SQLite database at `path`, enables WAL mode and foreign-key
    /// enforcement, and atomically applies all pending versioned schema migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let path_buf = path.as_ref().to_path_buf();
        // Declaring `_lifecycle_guard` before `conn` ensures any early-error `drop(conn)`
        // also runs while `_lifecycle_guard` is held.
        let _lifecycle_guard = SQLITE_OPEN_CLOSE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut conn = Connection::open(&path_buf).map_err(map_sqlite_err)?;

        conn.busy_timeout(Duration::from_secs(5))
            .map_err(map_sqlite_err)?;

        // Pragmas that must be configured outside a transaction.
        let journal_mode: String = conn
            .pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get(0))
            .map_err(map_sqlite_err)?;
        if !journal_mode.eq_ignore_ascii_case("wal") {
            return Err(StoreError::Transient {
                message: format!(
                    "sqlite store requires WAL journal_mode, got `{journal_mode}` for {}",
                    path_buf.display()
                ),
            });
        }

        conn.pragma_update(None, "synchronous", "FULL")
            .map_err(map_sqlite_err)?;
        conn.pragma_update(None, "foreign_keys", "ON")
            .map_err(map_sqlite_err)?;

        apply_migrations(&mut conn)?;

        Ok(Self {
            path: path_buf,
            conn: Mutex::new(Some(conn)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn journal_mode(&self) -> Result<String, StoreError> {
        let conn = self.lock_conn()?;
        conn.pragma_query_value(None, "journal_mode", |row| row.get(0))
            .map_err(map_sqlite_err)
    }

    pub fn schema_version(&self) -> Result<u32, StoreError> {
        let conn = self.lock_conn()?;
        let applied: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )
            .map_err(map_sqlite_err)?;
        i64_to_u32(applied, "schema_migrations.version")
    }

    fn lock_conn(&self) -> Result<ConnGuard<'_>, StoreError> {
        let guard = self.conn.lock().map_err(|_| StoreError::Corrupted {
            message: "sqlite store connection lock poisoned".to_string(),
        })?;
        if guard.is_none() {
            return Err(StoreError::Corrupted {
                message: "sqlite store connection already closed".to_string(),
            });
        }
        Ok(ConnGuard { guard })
    }
}

fn apply_migrations(conn: &mut Connection) -> Result<(), StoreError> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(map_sqlite_err)?;

    tx.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY CHECK (version >= 1),
            name TEXT NOT NULL,
            applied_at_order INTEGER NOT NULL
        );
        "#,
    )
    .map_err(map_sqlite_err)?;

    let max_applied_i64: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )
        .map_err(map_sqlite_err)?;
    let max_applied = i64_to_u32(max_applied_i64, "schema_migrations.version")?;

    let user_version: u32 = tx
        .pragma_query_value(None, "user_version", |row| row.get(0))
        .map_err(map_sqlite_err)?;

    let detected_version = max_applied.max(user_version);
    if detected_version > SQLITE_SCHEMA_VERSION {
        return Err(StoreError::Corrupted {
            message: format!(
                "unsupported sqlite store schema version: expected <= {SQLITE_SCHEMA_VERSION}, found {detected_version}"
            ),
        });
    }
    if max_applied != user_version {
        return Err(StoreError::Corrupted {
            message: format!(
                "inconsistent sqlite store schema metadata: schema_migrations={max_applied}, user_version={user_version}"
            ),
        });
    }

    for migration in MIGRATIONS {
        if migration.version > max_applied {
            tx.execute_batch(migration.sql).map_err(map_sqlite_err)?;
            tx.execute(
                "INSERT INTO schema_migrations (version, name, applied_at_order) VALUES (?1, ?2, ?3)",
                params![
                    i64::from(migration.version),
                    migration.name,
                    i64::from(migration.version),
                ],
            )
            .map_err(map_sqlite_err)?;
            tx.pragma_update(None, "user_version", migration.version)
                .map_err(map_sqlite_err)?;
        }
    }

    tx.commit().map_err(map_sqlite_err)
}

fn load_checkpoint_in_tx(tx: &Transaction<'_>) -> Result<Option<RuntimeSnapshot>, StoreError> {
    let snapshot_json: Option<String> = tx
        .query_row(
            "SELECT latest_snapshot_json FROM store_meta WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(map_sqlite_err)?
        .flatten();

    match snapshot_json {
        None => Ok(None),
        Some(raw) => {
            let snapshot =
                RuntimeSnapshot::from_json_str(&raw).map_err(|err| StoreError::Corrupted {
                    message: format!("invalid persisted checkpoint snapshot: {err}"),
                })?;
            Ok(Some(snapshot))
        }
    }
}

fn load_thread_in_tx(
    tx: &Transaction<'_>,
    thread_id: &ThreadId,
) -> Result<Option<StoredThread>, StoreError> {
    let row: Option<(Option<String>, Option<i64>, Option<i64>)> = tx
        .query_row(
            "SELECT parent_thread_id, leaf_id, persisted_watermark FROM threads WHERE thread_id = ?1",
            params![thread_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(map_sqlite_err)?;

    let Some((parent_raw, leaf_raw, wm_raw)) = row else {
        return Ok(None);
    };

    let leaf_id = match leaf_raw {
        Some(v) => Some(EntryId(i64_to_u64(v, "threads.leaf_id")?)),
        None => None,
    };
    let persisted_watermark = match wm_raw {
        Some(v) => Some(EntryId(i64_to_u64(v, "threads.persisted_watermark")?)),
        None => None,
    };

    let mut stmt = tx
        .prepare("SELECT entry_json FROM thread_entries WHERE thread_id = ?1 ORDER BY entry_id ASC")
        .map_err(map_sqlite_err)?;
    let entry_rows = stmt
        .query_map(params![thread_id.as_str()], |row| row.get::<_, String>(0))
        .map_err(map_sqlite_err)?;

    let mut entries = Vec::new();
    for raw_res in entry_rows {
        let raw = raw_res.map_err(map_sqlite_err)?;
        let entry: TranscriptEntry =
            serde_json::from_str(&raw).map_err(|err| StoreError::Corrupted {
                message: format!("corrupted transcript entry JSON for thread {thread_id}: {err}"),
            })?;
        entries.push(entry);
    }

    Ok(Some(StoredThread {
        thread_id: thread_id.clone(),
        parent_thread_id: parent_raw.map(ThreadId),
        leaf_id,
        persisted_watermark,
        entries,
    }))
}

fn decode_extension_row(
    has_extension: i64,
    idempotency_key: Option<String>,
    outbox_payload_json: Option<String>,
) -> Result<Option<CommitExtension>, StoreError> {
    if has_extension == 0 {
        return Ok(None);
    }
    let outbox_payload = match outbox_payload_json {
        Some(raw) => {
            let value = serde_json::from_str(&raw).map_err(|err| StoreError::Corrupted {
                message: format!("corrupted commit extension outbox_payload JSON: {err}"),
            })?;
            Some(value)
        }
        None => None,
    };
    Ok(Some(CommitExtension {
        idempotency_key,
        outbox_payload,
    }))
}

fn load_meta_in_tx(
    tx: &Transaction<'_>,
) -> Result<(Option<OwnerEpoch>, Option<CheckpointId>), StoreError> {
    let (epoch_raw, cp_raw): (Option<i64>, Option<i64>) = tx
        .query_row(
            "SELECT min_owner_epoch, latest_checkpoint_id FROM store_meta WHERE id = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .map_err(map_sqlite_err)?;

    let min_epoch = match epoch_raw {
        Some(v) => Some(OwnerEpoch(i64_to_u64(v, "store_meta.min_owner_epoch")?)),
        None => None,
    };
    let latest_cp = match cp_raw {
        Some(v) => Some(CheckpointId(i64_to_u64(
            v,
            "store_meta.latest_checkpoint_id",
        )?)),
        None => None,
    };
    Ok((min_epoch, latest_cp))
}

struct ThreadWatermarks {
    persisted_watermark: Option<EntryId>,
    leaf_id: Option<EntryId>,
}

fn load_thread_watermarks_in_tx(
    tx: &Transaction<'_>,
    thread_id: &ThreadId,
) -> Result<Option<ThreadWatermarks>, StoreError> {
    let row: Option<(Option<i64>, Option<i64>)> = tx
        .query_row(
            "SELECT persisted_watermark, leaf_id FROM threads WHERE thread_id = ?1",
            params![thread_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(map_sqlite_err)?;

    let Some((wm_raw, leaf_raw)) = row else {
        return Ok(None);
    };
    let persisted_watermark = match wm_raw {
        Some(v) => Some(EntryId(i64_to_u64(v, "threads.persisted_watermark")?)),
        None => None,
    };
    let leaf_id = match leaf_raw {
        Some(v) => Some(EntryId(i64_to_u64(v, "threads.leaf_id")?)),
        None => None,
    };
    Ok(Some(ThreadWatermarks {
        persisted_watermark,
        leaf_id,
    }))
}

fn insert_entries_in_tx(
    tx: &Transaction<'_>,
    thread_id: &ThreadId,
    entries: &[TranscriptEntry],
) -> Result<(), StoreError> {
    if entries.is_empty() {
        return Ok(());
    }
    let mut stmt = tx
        .prepare_cached(
            "INSERT INTO thread_entries (thread_id, entry_id, parent_entry_id, logical_time_ms, entry_json)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .map_err(map_sqlite_err)?;

    for entry in entries {
        let entry_id = u64_to_i64(entry.entry_id.0, "entry.entry_id")?;
        let parent_entry_id = match entry.parent_entry_id {
            Some(pid) => Some(u64_to_i64(pid.0, "entry.parent_entry_id")?),
            None => None,
        };
        let logical_time_ms = u64_to_i64(entry.logical_time.as_millis(), "entry.logical_time")?;
        let entry_json = serde_json::to_string(entry).map_err(|err| StoreError::Corrupted {
            message: format!("failed to serialize transcript entry: {err}"),
        })?;
        stmt.execute(params![
            thread_id.as_str(),
            entry_id,
            parent_entry_id,
            logical_time_ms,
            entry_json,
        ])
        .map_err(map_sqlite_err)?;
    }

    Ok(())
}

fn thread_exists_in_tx(tx: &Transaction<'_>, thread_id: &ThreadId) -> Result<bool, StoreError> {
    let exists: Option<i64> = tx
        .query_row(
            "SELECT 1 FROM threads WHERE thread_id = ?1",
            params![thread_id.as_str()],
            |row| row.get(0),
        )
        .optional()
        .map_err(map_sqlite_err)?;
    Ok(exists.is_some())
}

fn insert_stored_thread_in_tx(
    tx: &Transaction<'_>,
    thread: &StoredThread,
) -> Result<(), StoreError> {
    let leaf_i64 = match thread.leaf_id {
        Some(id) => Some(u64_to_i64(id.0, "thread.leaf_id")?),
        None => None,
    };
    let wm_i64 = match thread.persisted_watermark {
        Some(id) => Some(u64_to_i64(id.0, "thread.persisted_watermark")?),
        None => None,
    };
    tx.execute(
        "INSERT INTO threads (thread_id, parent_thread_id, leaf_id, persisted_watermark)
         VALUES (?1, ?2, ?3, ?4)",
        params![
            thread.thread_id.as_str(),
            thread.parent_thread_id.as_ref().map(ThreadId::as_str),
            leaf_i64,
            wm_i64,
        ],
    )
    .map_err(map_sqlite_err)?;
    insert_entries_in_tx(tx, &thread.thread_id, &thread.entries)
}

impl Store for SqliteStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(map_sqlite_err)?;

        let (min_epoch, latest_cp) = load_meta_in_tx(&tx)?;
        let next_epoch = validate_owner_epoch(min_epoch, owner_epoch)?;
        validate_checkpoint_id(batch.checkpoint_id)?;

        let cp_i64 = u64_to_i64(batch.checkpoint_id.0, "checkpoint_id")?;
        let next_epoch_i64 = u64_to_i64(next_epoch.0, "owner_epoch")?;

        // Idempotency check on already-committed checkpoint_id.
        let existing_batch: Option<(String, i64, Option<String>, Option<String>)> = tx
            .query_row(
                "SELECT batch_json, has_extension, idempotency_key, outbox_payload_json
                 FROM commit_batches WHERE checkpoint_id = ?1",
                params![cp_i64],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()
            .map_err(map_sqlite_err)?;

        if let Some((batch_json, has_ext, idem_key, outbox_json)) = existing_batch {
            let stored_batch: CommitBatch =
                serde_json::from_str(&batch_json).map_err(|err| StoreError::Corrupted {
                    message: format!(
                        "corrupted stored commit_batch JSON for checkpoint {}: {err}",
                        batch.checkpoint_id
                    ),
                })?;
            let stored_ext = decode_extension_row(has_ext, idem_key, outbox_json)?;

            if &stored_batch == batch && stored_ext.as_ref() == extension {
                tx.execute(
                    "UPDATE store_meta SET min_owner_epoch = ?1 WHERE id = 1",
                    params![next_epoch_i64],
                )
                .map_err(map_sqlite_err)?;
                tx.commit().map_err(map_sqlite_err)?;
                return Ok(CommitReceipt {
                    checkpoint_id: batch.checkpoint_id,
                    owner_epoch,
                });
            }

            return Err(StoreError::Corrupted {
                message: format!(
                    "conflicting payload or extension for already committed checkpoint {}",
                    batch.checkpoint_id
                ),
            });
        }

        if let Some(latest) = latest_cp
            && batch.checkpoint_id <= latest
        {
            return Err(StoreError::Corrupted {
                message: format!(
                    "non-monotonic checkpoint id: latest {latest}, provided {}",
                    batch.checkpoint_id
                ),
            });
        }

        validate_snapshot(&batch.snapshot)?;

        // Phase 1: Validate every DirtyCut atomically before issuing any SQL writes.
        let mut seen_threads = BTreeSet::new();
        let mut existed_threads = BTreeSet::new();
        for cut in &batch.dirty_cuts {
            if !seen_threads.insert(&cut.thread_id) {
                return Err(StoreError::Corrupted {
                    message: format!("duplicate dirty cut for thread {}", cut.thread_id),
                });
            }
            let existing = load_thread_watermarks_in_tx(&tx, &cut.thread_id)?;
            let (existing_wm, existing_leaf) = match existing {
                Some(wm) => {
                    existed_threads.insert(&cut.thread_id);
                    (wm.persisted_watermark, wm.leaf_id)
                }
                None => (None, None),
            };
            validate_dirty_cut(cut, existing_wm, existing_leaf)?;
        }

        // Phase 2: Serialize payloads before writing.
        let batch_json = serde_json::to_string(batch).map_err(|err| StoreError::Corrupted {
            message: format!("failed to serialize CommitBatch: {err}"),
        })?;
        let snapshot_json =
            serde_json::to_string(&batch.snapshot).map_err(|err| StoreError::Corrupted {
                message: format!("failed to serialize RuntimeSnapshot: {err}"),
            })?;
        let (has_ext, idem_key, outbox_json) = match extension {
            None => (0i64, None, None),
            Some(ext) => {
                let outbox = match &ext.outbox_payload {
                    Some(v) => {
                        Some(
                            serde_json::to_string(v).map_err(|err| StoreError::Corrupted {
                                message: format!(
                                    "failed to serialize CommitExtension outbox: {err}"
                                ),
                            })?,
                        )
                    }
                    None => None,
                };
                (1i64, ext.idempotency_key.as_deref(), outbox)
            }
        };

        // Phase 3: Write threads, thread_entries, commit_batches, and store_meta in ONE transaction.
        let parent_lookup: BTreeMap<&ThreadId, Option<&str>> = batch
            .snapshot
            .threads
            .iter()
            .map(|t| {
                (
                    &t.thread_id,
                    t.parent_thread_id.as_ref().map(ThreadId::as_str),
                )
            })
            .collect();

        for cut in &batch.dirty_cuts {
            let leaf_i64 = match cut.leaf_id {
                Some(id) => Some(u64_to_i64(id.0, "cut.leaf_id")?),
                None => None,
            };
            let wm_i64 = match cut.new_watermark {
                Some(id) => Some(u64_to_i64(id.0, "cut.new_watermark")?),
                None => None,
            };
            let snap_parent = parent_lookup.get(&cut.thread_id).copied().flatten();

            if existed_threads.contains(&cut.thread_id) {
                tx.execute(
                    "UPDATE threads
                     SET parent_thread_id = COALESCE(parent_thread_id, ?2),
                         leaf_id = ?3,
                         persisted_watermark = ?4
                     WHERE thread_id = ?1",
                    params![cut.thread_id.as_str(), snap_parent, leaf_i64, wm_i64],
                )
                .map_err(map_sqlite_err)?;
            } else {
                tx.execute(
                    "INSERT INTO threads (thread_id, parent_thread_id, leaf_id, persisted_watermark)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![cut.thread_id.as_str(), snap_parent, leaf_i64, wm_i64],
                )
                .map_err(map_sqlite_err)?;
            }

            insert_entries_in_tx(&tx, &cut.thread_id, &cut.entries)?;
        }

        tx.execute(
            "INSERT INTO commit_batches
             (checkpoint_id, owner_epoch, batch_json, has_extension, idempotency_key, outbox_payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                cp_i64,
                u64_to_i64(owner_epoch.0, "owner_epoch")?,
                batch_json,
                has_ext,
                idem_key,
                outbox_json,
            ],
        )
        .map_err(map_sqlite_err)?;

        tx.execute(
            "UPDATE store_meta
             SET min_owner_epoch = ?1,
                 latest_checkpoint_id = ?2,
                 latest_snapshot_json = ?3
             WHERE id = 1",
            params![next_epoch_i64, cp_i64, snapshot_json],
        )
        .map_err(map_sqlite_err)?;

        tx.commit().map_err(map_sqlite_err)?;

        Ok(CommitReceipt {
            checkpoint_id: batch.checkpoint_id,
            owner_epoch,
        })
    }

    fn load_checkpoint(&self) -> Result<Option<RuntimeSnapshot>, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(map_sqlite_err)?;
        load_checkpoint_in_tx(&tx)
    }

    fn load_thread(&self, thread_id: &ThreadId) -> Result<Option<StoredThread>, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(map_sqlite_err)?;
        load_thread_in_tx(&tx, thread_id)
    }

    fn create_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread: &StoredThread,
    ) -> Result<(), StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(map_sqlite_err)?;

        let (min_epoch, _) = load_meta_in_tx(&tx)?;
        let next_epoch = validate_owner_epoch(min_epoch, owner_epoch)?;
        validate_stored_thread(thread)?;

        if thread_exists_in_tx(&tx, &thread.thread_id)? {
            return Err(StoreError::ThreadAlreadyExists {
                thread_id: thread.thread_id.clone(),
            });
        }

        insert_stored_thread_in_tx(&tx, thread)?;
        tx.execute(
            "UPDATE store_meta SET min_owner_epoch = ?1 WHERE id = 1",
            params![u64_to_i64(next_epoch.0, "owner_epoch")?],
        )
        .map_err(map_sqlite_err)?;

        tx.commit().map_err(map_sqlite_err)
    }

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(map_sqlite_err)?;

        let (min_epoch, _) = load_meta_in_tx(&tx)?;
        let next_epoch = validate_owner_epoch(min_epoch, owner_epoch)?;
        validate_stored_thread(target)?;

        if !thread_exists_in_tx(&tx, source_thread_id)? {
            return Err(StoreError::ThreadNotFound {
                thread_id: source_thread_id.clone(),
            });
        }
        if thread_exists_in_tx(&tx, &target.thread_id)? {
            return Err(StoreError::ThreadAlreadyExists {
                thread_id: target.thread_id.clone(),
            });
        }

        insert_stored_thread_in_tx(&tx, target)?;
        tx.execute(
            "UPDATE store_meta SET min_owner_epoch = ?1 WHERE id = 1",
            params![u64_to_i64(next_epoch.0, "owner_epoch")?],
        )
        .map_err(map_sqlite_err)?;

        tx.commit().map_err(map_sqlite_err)
    }

    fn delete_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread_id: &ThreadId,
    ) -> Result<(), StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(map_sqlite_err)?;

        let (min_epoch, _) = load_meta_in_tx(&tx)?;
        let next_epoch = validate_owner_epoch(min_epoch, owner_epoch)?;

        tx.execute(
            "DELETE FROM thread_entries WHERE thread_id = ?1",
            params![thread_id.as_str()],
        )
        .map_err(map_sqlite_err)?;
        tx.execute(
            "DELETE FROM threads WHERE thread_id = ?1",
            params![thread_id.as_str()],
        )
        .map_err(map_sqlite_err)?;
        tx.execute(
            "UPDATE store_meta SET min_owner_epoch = ?1 WHERE id = 1",
            params![u64_to_i64(next_epoch.0, "owner_epoch")?],
        )
        .map_err(map_sqlite_err)?;

        tx.commit().map_err(map_sqlite_err)
    }

    fn scan_orphan_threads(&self) -> Result<Vec<ThreadId>, StoreError> {
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(map_sqlite_err)?;

        let checkpoint = load_checkpoint_in_tx(&tx)?;
        let checkpoint_threads: BTreeSet<ThreadId> = checkpoint
            .map(|snap| snap.threads.into_iter().map(|t| t.thread_id).collect())
            .unwrap_or_default();

        let mut stmt = tx
            .prepare(
                "SELECT thread_id FROM threads WHERE parent_thread_id IS NOT NULL ORDER BY thread_id ASC",
            )
            .map_err(map_sqlite_err)?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(map_sqlite_err)?;

        let mut orphans = Vec::new();
        for row in rows {
            let tid = ThreadId(row.map_err(map_sqlite_err)?);
            if !checkpoint_threads.contains(&tid) {
                orphans.push(tid);
            }
        }
        Ok(orphans)
    }

    fn load_commit_extension(
        &self,
        checkpoint_id: CheckpointId,
    ) -> Result<Option<CommitExtension>, StoreError> {
        if checkpoint_id.0 == 0 {
            return Ok(None);
        }
        let cp_i64 = u64_to_i64(checkpoint_id.0, "checkpoint_id")?;
        let mut conn = self.lock_conn()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(map_sqlite_err)?;
        let row: Option<(i64, Option<String>, Option<String>)> = tx
            .query_row(
                "SELECT has_extension, idempotency_key, outbox_payload_json FROM commit_batches WHERE checkpoint_id = ?1",
                params![cp_i64],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(map_sqlite_err)?;

        match row {
            None => Ok(None),
            Some((has_ext, idem_key, outbox_json)) => {
                decode_extension_row(has_ext, idem_key, outbox_json)
            }
        }
    }
}

fn u64_to_i64(value: u64, field: &str) -> Result<i64, StoreError> {
    i64::try_from(value).map_err(|_| StoreError::Corrupted {
        message: format!("{field} exceeds SQLite i64 range: {value}"),
    })
}

fn i64_to_u64(value: i64, field: &str) -> Result<u64, StoreError> {
    u64::try_from(value).map_err(|_| StoreError::Corrupted {
        message: format!("{field} is negative in SQLite: {value}"),
    })
}

fn i64_to_u32(value: i64, field: &str) -> Result<u32, StoreError> {
    u32::try_from(value).map_err(|_| StoreError::Corrupted {
        message: format!("{field} out of u32 range in SQLite: {value}"),
    })
}

fn map_sqlite_err(err: rusqlite::Error) -> StoreError {
    match &err {
        rusqlite::Error::SqliteFailure(ffi_err, _) => match ffi_err.code {
            ErrorCode::DatabaseCorrupt
            | ErrorCode::NotADatabase
            | ErrorCode::ConstraintViolation
            | ErrorCode::TypeMismatch => StoreError::Corrupted {
                message: err.to_string(),
            },
            _ => StoreError::Transient {
                message: err.to_string(),
            },
        },
        _ => StoreError::Transient {
            message: err.to_string(),
        },
    }
}
