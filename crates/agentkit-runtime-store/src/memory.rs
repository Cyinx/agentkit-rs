use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use agentkit_runtime_core::{CheckpointId, CommitBatch, RuntimeSnapshot, ThreadId};

use crate::validation::{
    validate_checkpoint_id, validate_dirty_cut, validate_owner_epoch, validate_snapshot,
    validate_stored_thread,
};
use crate::{CommitExtension, CommitReceipt, OwnerEpoch, Store, StoreError, StoredThread};

#[derive(Debug, Clone)]
struct CommittedRecord {
    batch: CommitBatch,
    extension: Option<CommitExtension>,
}

#[derive(Debug, Default)]
struct MemoryStoreInner {
    min_owner_epoch: Option<OwnerEpoch>,
    latest_checkpoint_id: Option<CheckpointId>,
    committed_batches: BTreeMap<CheckpointId, CommittedRecord>,
    checkpoint: Option<RuntimeSnapshot>,
    threads: BTreeMap<ThreadId, StoredThread>,
}

/// Thread-safe, atomic in-memory `Store` implementation for fast deterministic testing
/// and local ephemeral hosting (ADR-0001).
#[derive(Debug, Default)]
pub struct MemoryStore {
    inner: Mutex<MemoryStoreInner>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Store for MemoryStore {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError> {
        let mut inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;

        // Check owner epoch fencing before anything else.
        let next_epoch = validate_owner_epoch(inner.min_owner_epoch, owner_epoch)?;
        validate_checkpoint_id(batch.checkpoint_id)?;

        // Idempotency check on previously committed checkpoint_id.
        if let Some(existing) = inner.committed_batches.get(&batch.checkpoint_id) {
            if &existing.batch == batch && existing.extension.as_ref() == extension {
                inner.min_owner_epoch = Some(next_epoch);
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

        if let Some(latest) = inner.latest_checkpoint_id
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

        // Phase 1: Validate all dirty cuts atomically before applying any mutations.
        let mut seen_threads = BTreeSet::new();
        for cut in &batch.dirty_cuts {
            if !seen_threads.insert(&cut.thread_id) {
                return Err(StoreError::Corrupted {
                    message: format!("duplicate dirty cut for thread {}", cut.thread_id),
                });
            }
            let existing = inner.threads.get(&cut.thread_id);
            let existing_wm = existing.and_then(|t| t.persisted_watermark);
            let existing_leaf = existing.and_then(|t| t.leaf_id);
            validate_dirty_cut(cut, existing_wm, existing_leaf)?;
        }

        // Phase 2: All checks passed — apply mutations atomically.
        inner.min_owner_epoch = Some(next_epoch);

        let parent_lookup: BTreeMap<ThreadId, Option<ThreadId>> = batch
            .snapshot
            .threads
            .iter()
            .map(|t| (t.thread_id.clone(), t.parent_thread_id.clone()))
            .collect();

        for cut in &batch.dirty_cuts {
            let entry = inner
                .threads
                .entry(cut.thread_id.clone())
                .or_insert_with(|| StoredThread {
                    thread_id: cut.thread_id.clone(),
                    parent_thread_id: parent_lookup.get(&cut.thread_id).cloned().flatten(),
                    leaf_id: None,
                    persisted_watermark: None,
                    entries: Vec::new(),
                });
            if entry.parent_thread_id.is_none()
                && let Some(Some(parent)) = parent_lookup.get(&cut.thread_id)
            {
                entry.parent_thread_id = Some(parent.clone());
            }
            entry.entries.extend(cut.entries.iter().cloned());
            entry.leaf_id = cut.leaf_id;
            entry.persisted_watermark = cut.new_watermark;
        }

        inner.checkpoint = Some(batch.snapshot.clone());
        inner.latest_checkpoint_id = Some(batch.checkpoint_id);
        inner.committed_batches.insert(
            batch.checkpoint_id,
            CommittedRecord {
                batch: batch.clone(),
                extension: extension.cloned(),
            },
        );

        Ok(CommitReceipt {
            checkpoint_id: batch.checkpoint_id,
            owner_epoch,
        })
    }

    fn load_checkpoint(&self) -> Result<Option<RuntimeSnapshot>, StoreError> {
        let inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        Ok(inner.checkpoint.clone())
    }

    fn load_thread(&self, thread_id: &ThreadId) -> Result<Option<StoredThread>, StoreError> {
        let inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        Ok(inner.threads.get(thread_id).cloned())
    }

    fn create_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread: &StoredThread,
    ) -> Result<(), StoreError> {
        let mut inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        let next_epoch = validate_owner_epoch(inner.min_owner_epoch, owner_epoch)?;
        validate_stored_thread(thread)?;
        if inner.threads.contains_key(&thread.thread_id) {
            return Err(StoreError::ThreadAlreadyExists {
                thread_id: thread.thread_id.clone(),
            });
        }
        inner.min_owner_epoch = Some(next_epoch);
        inner
            .threads
            .insert(thread.thread_id.clone(), thread.clone());
        Ok(())
    }

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError> {
        let mut inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        let next_epoch = validate_owner_epoch(inner.min_owner_epoch, owner_epoch)?;
        validate_stored_thread(target)?;
        if !inner.threads.contains_key(source_thread_id) {
            return Err(StoreError::ThreadNotFound {
                thread_id: source_thread_id.clone(),
            });
        }
        if inner.threads.contains_key(&target.thread_id) {
            return Err(StoreError::ThreadAlreadyExists {
                thread_id: target.thread_id.clone(),
            });
        }
        inner.min_owner_epoch = Some(next_epoch);
        inner
            .threads
            .insert(target.thread_id.clone(), target.clone());
        Ok(())
    }

    fn delete_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread_id: &ThreadId,
    ) -> Result<(), StoreError> {
        let mut inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        let next_epoch = validate_owner_epoch(inner.min_owner_epoch, owner_epoch)?;
        inner.min_owner_epoch = Some(next_epoch);
        inner.threads.remove(thread_id);
        Ok(())
    }

    fn scan_orphan_threads(&self) -> Result<Vec<ThreadId>, StoreError> {
        let inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        let checkpoint_threads: BTreeSet<&ThreadId> = inner
            .checkpoint
            .as_ref()
            .map(|snap| snap.threads.iter().map(|t| &t.thread_id).collect())
            .unwrap_or_default();

        let orphans = inner
            .threads
            .values()
            .filter(|t| t.parent_thread_id.is_some() && !checkpoint_threads.contains(&t.thread_id))
            .map(|t| t.thread_id.clone())
            .collect();
        Ok(orphans)
    }

    fn load_commit_extension(
        &self,
        checkpoint_id: CheckpointId,
    ) -> Result<Option<CommitExtension>, StoreError> {
        let inner = self.inner.lock().map_err(|_| StoreError::Corrupted {
            message: "memory store lock poisoned".to_string(),
        })?;
        Ok(inner
            .committed_batches
            .get(&checkpoint_id)
            .and_then(|rec| rec.extension.clone()))
    }
}
