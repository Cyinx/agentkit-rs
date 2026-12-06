use agentkit_runtime_core::{CheckpointId, DirtyCut, EntryId, RuntimeSnapshot, ThreadId};

use crate::{OwnerEpoch, StoreError, StoredThread};

pub(crate) fn validate_owner_epoch(
    min_owner_epoch: Option<OwnerEpoch>,
    provided: OwnerEpoch,
) -> Result<OwnerEpoch, StoreError> {
    let expected_min = min_owner_epoch.unwrap_or(OwnerEpoch::INITIAL);
    if provided < expected_min {
        return Err(StoreError::StaleOwnerEpoch {
            expected_min,
            provided,
        });
    }
    Ok(expected_min.max(provided))
}

pub(crate) fn validate_checkpoint_id(checkpoint_id: CheckpointId) -> Result<(), StoreError> {
    if checkpoint_id.0 == 0 {
        return Err(StoreError::Corrupted {
            message: "checkpoint_id must be >= 1".to_string(),
        });
    }
    Ok(())
}

pub(crate) fn validate_thread_id(thread_id: &ThreadId) -> Result<(), StoreError> {
    if thread_id.as_str().trim().is_empty() {
        return Err(StoreError::Corrupted {
            message: "thread_id must not be empty".to_string(),
        });
    }
    Ok(())
}

pub(crate) fn validate_snapshot(snapshot: &RuntimeSnapshot) -> Result<(), StoreError> {
    snapshot.validate().map_err(|err| StoreError::Corrupted {
        message: format!("invalid commit batch snapshot: {err}"),
    })
}

pub(crate) fn validate_dirty_cut(
    cut: &DirtyCut,
    existing_wm: Option<EntryId>,
    existing_leaf: Option<EntryId>,
) -> Result<(), StoreError> {
    validate_thread_id(&cut.thread_id)?;

    if cut.previous_watermark != existing_wm {
        return Err(StoreError::StaleWatermark {
            thread_id: cut.thread_id.clone(),
            persisted: existing_wm,
            provided: cut.previous_watermark,
        });
    }

    let mut expected_parent = existing_wm;
    let mut last_seen_id = existing_wm;
    for entry in &cut.entries {
        if let Some(prev) = last_seen_id
            && entry.entry_id <= prev
        {
            return Err(StoreError::EntryGap {
                thread_id: cut.thread_id.clone(),
                expected_parent,
                actual: entry.entry_id,
            });
        }
        if entry.parent_entry_id != expected_parent {
            return Err(StoreError::EntryGap {
                thread_id: cut.thread_id.clone(),
                expected_parent,
                actual: entry.entry_id,
            });
        }
        expected_parent = Some(entry.entry_id);
        last_seen_id = Some(entry.entry_id);
    }

    if cut.new_watermark != last_seen_id {
        return Err(StoreError::StaleWatermark {
            thread_id: cut.thread_id.clone(),
            persisted: last_seen_id,
            provided: cut.new_watermark,
        });
    }

    match (cut.new_watermark, cut.leaf_id) {
        (Some(_), None) => {
            return Err(StoreError::Corrupted {
                message: format!(
                    "dirty cut for thread {} has new_watermark without leaf_id",
                    cut.thread_id
                ),
            });
        }
        (None, Some(_)) => {
            return Err(StoreError::Corrupted {
                message: format!(
                    "dirty cut for thread {} has leaf_id without new_watermark",
                    cut.thread_id
                ),
            });
        }
        (Some(wm), Some(leaf)) if wm > leaf => {
            return Err(StoreError::Corrupted {
                message: format!(
                    "dirty cut for thread {} new_watermark ({wm}) exceeds leaf_id ({leaf})",
                    cut.thread_id
                ),
            });
        }
        _ => {}
    }

    if cut.entries.is_empty() && existing_leaf.is_some() && cut.leaf_id != existing_leaf {
        return Err(StoreError::StaleWatermark {
            thread_id: cut.thread_id.clone(),
            persisted: existing_leaf,
            provided: cut.leaf_id,
        });
    }

    Ok(())
}

pub(crate) fn validate_stored_thread(thread: &StoredThread) -> Result<(), StoreError> {
    validate_thread_id(&thread.thread_id)?;
    if let Some(parent) = &thread.parent_thread_id {
        validate_thread_id(parent)?;
        if parent == &thread.thread_id {
            return Err(StoreError::Corrupted {
                message: format!(
                    "thread {} cannot reference itself as parent_thread_id",
                    thread.thread_id
                ),
            });
        }
    }

    let mut expected_parent: Option<EntryId> = None;
    let mut last_seen_id: Option<EntryId> = None;
    for entry in &thread.entries {
        if let Some(prev) = last_seen_id
            && entry.entry_id <= prev
        {
            return Err(StoreError::EntryGap {
                thread_id: thread.thread_id.clone(),
                expected_parent,
                actual: entry.entry_id,
            });
        }
        if entry.parent_entry_id != expected_parent {
            return Err(StoreError::EntryGap {
                thread_id: thread.thread_id.clone(),
                expected_parent,
                actual: entry.entry_id,
            });
        }
        expected_parent = Some(entry.entry_id);
        last_seen_id = Some(entry.entry_id);
    }

    if thread.persisted_watermark != last_seen_id {
        return Err(StoreError::StaleWatermark {
            thread_id: thread.thread_id.clone(),
            persisted: last_seen_id,
            provided: thread.persisted_watermark,
        });
    }
    if thread.leaf_id != last_seen_id {
        return Err(StoreError::Corrupted {
            message: format!(
                "thread {} leaf_id ({:?}) does not match last entry ({:?})",
                thread.thread_id, thread.leaf_id, last_seen_id
            ),
        });
    }

    Ok(())
}
