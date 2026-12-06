//! # `agentkit-runtime-store`
//!
//! Durable persistence seam centered on single-transaction atomic [`CommitBatch`] writes and
//! monotonic [`OwnerEpoch`] lease fencing for `agentkit-runtime`.
//!
//! ## Feature Flags
//!
//! - `default = ["sqlite"]`
//! - `sqlite` — Enables [`SqliteStore`] backed by bundled SQLite in WAL mode. Disable default
//!   features (`default-features = false`) to use the [`Store`] trait and [`MemoryStore`] with
//!   zero C dependencies.

use std::fmt;

use agentkit_runtime_core::{
    CheckpointId, CommitBatch, EntryId, OperationError, RuntimeSnapshot, StorageFailureKind,
    ThreadId, TranscriptEntry,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub mod memory;
#[cfg(feature = "sqlite")]
pub mod sqlite;
mod validation;

pub use memory::MemoryStore;
#[cfg(feature = "sqlite")]
pub use sqlite::{SQLITE_SCHEMA_VERSION, SqliteStore};

/// Monotonic service-layer lease generation identifying the sole writer authorized to commit
/// changes to a durable `Session`'s `Store` (strictly outside `agentkit-runtime-core`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OwnerEpoch(pub u64);

impl OwnerEpoch {
    pub const INITIAL: Self = Self(1);

    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl Default for OwnerEpoch {
    fn default() -> Self {
        Self::INITIAL
    }
}

impl fmt::Display for OwnerEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "owner_epoch:{}", self.0)
    }
}

/// Optional service-layer extension slot committed atomically within the same `CommitBatch`
/// transaction (outbox events, idempotency keys).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct CommitExtension {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outbox_payload: Option<Value>,
}

impl CommitExtension {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_idempotency_key(mut self, key: impl Into<String>) -> Self {
        self.idempotency_key = Some(key.into());
        self
    }

    pub fn with_outbox_payload(mut self, payload: Value) -> Self {
        self.outbox_payload = Some(payload);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CommitReceipt {
    pub checkpoint_id: CheckpointId,
    pub owner_epoch: OwnerEpoch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct StoredThread {
    pub thread_id: ThreadId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_thread_id: Option<ThreadId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_id: Option<EntryId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted_watermark: Option<EntryId>,
    pub entries: Vec<TranscriptEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "code", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StoreError {
    #[error("stale owner epoch: expected >= {expected_min}, provided {provided}")]
    StaleOwnerEpoch {
        expected_min: OwnerEpoch,
        provided: OwnerEpoch,
    },

    #[error(
        "stale watermark for thread {thread_id}: persisted {persisted:?}, provided {provided:?}"
    )]
    StaleWatermark {
        thread_id: ThreadId,
        persisted: Option<EntryId>,
        provided: Option<EntryId>,
    },

    #[error(
        "entry gap for thread {thread_id}: expected parent {expected_parent:?}, got entry {actual}"
    )]
    EntryGap {
        thread_id: ThreadId,
        expected_parent: Option<EntryId>,
        actual: EntryId,
    },

    #[error("thread not found: {thread_id}")]
    ThreadNotFound { thread_id: ThreadId },

    #[error("thread already exists: {thread_id}")]
    ThreadAlreadyExists { thread_id: ThreadId },

    #[error("transient store error: {message}")]
    Transient { message: String },

    #[error("corrupted store state: {message}")]
    Corrupted { message: String },
}

impl StoreError {
    pub fn to_operation_error(&self) -> OperationError {
        let kind = match self {
            Self::StaleOwnerEpoch { .. } => StorageFailureKind::StaleOwnerEpoch,
            Self::StaleWatermark { .. } => StorageFailureKind::StaleWatermark,
            Self::EntryGap { .. } => StorageFailureKind::EntryGap,
            Self::ThreadNotFound { .. } => StorageFailureKind::NotFound,
            Self::ThreadAlreadyExists { .. } | Self::Corrupted { .. } => {
                StorageFailureKind::Corrupted
            }
            Self::Transient { .. } => StorageFailureKind::Transient,
        };
        OperationError::storage(kind, self.to_string())
    }
}

/// Durable persistence seam centered on atomic `CommitBatch` transactions (ADR-0001).
pub trait Store: Send + Sync + 'static {
    fn commit_batch(
        &self,
        owner_epoch: OwnerEpoch,
        batch: &CommitBatch,
        extension: Option<&CommitExtension>,
    ) -> Result<CommitReceipt, StoreError>;

    fn load_checkpoint(&self) -> Result<Option<RuntimeSnapshot>, StoreError>;

    fn load_thread(&self, thread_id: &ThreadId) -> Result<Option<StoredThread>, StoreError>;

    fn create_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread: &StoredThread,
    ) -> Result<(), StoreError>;

    fn fork_thread(
        &self,
        owner_epoch: OwnerEpoch,
        source_thread_id: &ThreadId,
        target: &StoredThread,
    ) -> Result<(), StoreError>;

    fn delete_thread(
        &self,
        owner_epoch: OwnerEpoch,
        thread_id: &ThreadId,
    ) -> Result<(), StoreError>;

    /// Scans for unattached Durable child threads (`parent_thread_id.is_some()`) persisted in the
    /// `Store` that do not appear in the latest committed `RuntimeSnapshot`. Root threads
    /// (`parent_thread_id.is_none()`) are never returned as orphans.
    fn scan_orphan_threads(&self) -> Result<Vec<ThreadId>, StoreError>;

    /// Reads the optional service-layer `CommitExtension` atomically persisted with `checkpoint_id`.
    fn load_commit_extension(
        &self,
        _checkpoint_id: CheckpointId,
    ) -> Result<Option<CommitExtension>, StoreError> {
        Ok(None)
    }
}
