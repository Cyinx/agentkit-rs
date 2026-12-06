use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use agentkit_runtime_core::{
    OperationId, RunId, RuntimeEvent, RuntimeIncarnation, StepId, ThreadId, ToolCallId,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::broadcast;

/// Transient streaming delta payload emitted by a `ModelProvider` during `Operation::RunModel`.
/// Never written directly into `agentkit-runtime-core`'s transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "delta_type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamDeltaPayload {
    TextDelta {
        text: String,
    },
    ToolCallDelta {
        call_id: ToolCallId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        arguments_delta: String,
    },
    ThinkingDelta {
        text: String,
    },
    Custom {
        kind: String,
        data: Value,
    },
}

/// Transient model streaming delta carrying `(runtime_incarnation, operation_id, attempt, sequence)`
/// on `Host`'s dedicated transient lane (strictly outside `agentkit-runtime-core` transcript state).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelStreamDelta {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub attempt: u32,
    /// Strictly monotonic 1-based sequence within `(runtime_incarnation, operation_id, attempt)`.
    pub sequence: u64,
    pub thread_id: ThreadId,
    pub run_id: RunId,
    pub step_id: StepId,
    pub payload: StreamDeltaPayload,
}

/// Composite key identifying one active model attempt at `Host`'s lightweight stream egress gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct StreamGateKey {
    pub runtime_incarnation: RuntimeIncarnation,
    pub operation_id: OperationId,
    pub attempt: u32,
}

/// Unified lane item produced when the optional cross-lane sequencer is enabled on `Host`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "lane", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SequencedItem {
    RuntimeEvent(RuntimeEvent),
    StreamDelta(ModelStreamDelta),
}

/// Cross-lane envelope assigning a single strictly monotonic sequence number across
/// authoritative `RuntimeEvent`s and gated transient `ModelStreamDelta`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct SequencedEnvelope {
    pub sequence: u64,
    pub item: SequencedItem,
}

/// Optional assembly slot on `HostConfig` for merging `RuntimeEvent` and gated transient
/// `ModelStreamDelta` lanes into a single strictly monotonic total order.
pub trait CrossLaneSequencer: Send + Sync + 'static {
    fn record_runtime_event(&self, event: RuntimeEvent) -> SequencedEnvelope;
    fn record_stream_delta(&self, delta: ModelStreamDelta) -> SequencedEnvelope;

    /// Signals that `Host` has drained events and shut down so waiting subscribers unblock.
    fn close(&self) {}
}

/// Built-in cross-lane sequencer assigning strictly monotonic 1-based sequence numbers and
/// publishing `SequencedEnvelope`s over a closable broadcast channel.
pub struct MonotonicCrossLaneSequencer {
    next_seq: AtomicU64,
    tx: Mutex<Option<broadcast::Sender<SequencedEnvelope>>>,
}

impl MonotonicCrossLaneSequencer {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(16));
        Self {
            next_seq: AtomicU64::new(1),
            tx: Mutex::new(Some(tx)),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<SequencedEnvelope> {
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(tx) => tx.subscribe(),
            None => {
                let (tx, rx) = broadcast::channel(1);
                drop(tx);
                rx
            }
        }
    }

    fn publish(&self, item: SequencedItem) -> SequencedEnvelope {
        let sequence = self.next_seq.fetch_add(1, Ordering::SeqCst);
        let envelope = SequencedEnvelope { sequence, item };
        let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = guard.as_ref() {
            let _ = tx.send(envelope.clone());
        }
        envelope
    }
}

impl CrossLaneSequencer for MonotonicCrossLaneSequencer {
    fn record_runtime_event(&self, event: RuntimeEvent) -> SequencedEnvelope {
        self.publish(SequencedItem::RuntimeEvent(event))
    }

    fn record_stream_delta(&self, delta: ModelStreamDelta) -> SequencedEnvelope {
        self.publish(SequencedItem::StreamDelta(delta))
    }

    fn close(&self) {
        let mut guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

struct EgressGateInner {
    active_keys: HashSet<StreamGateKey>,
    next_delta_seq: HashMap<StreamGateKey, u64>,
    stream_tx: Option<broadcast::Sender<ModelStreamDelta>>,
    sequencer: Option<Arc<dyn CrossLaneSequencer>>,
}

/// Lightweight, default-closed active-operation stream egress gate built unconditionally into `Host`.
///
/// Ensures post-final, post-cancel, and old-attempt deltas are deterministically dropped even when
/// no cross-lane sequencer is enabled, and provides a single happens-before critical section when
/// the optional cross-lane sequencer IS enabled.
pub(crate) struct StreamEgressGate {
    inner: Mutex<EgressGateInner>,
    dropped_count: AtomicU64,
}

impl StreamEgressGate {
    pub(crate) fn new(
        stream_capacity: usize,
        sequencer: Option<Arc<dyn CrossLaneSequencer>>,
    ) -> Self {
        let (stream_tx, _) = broadcast::channel(stream_capacity.max(16));
        Self {
            inner: Mutex::new(EgressGateInner {
                active_keys: HashSet::new(),
                next_delta_seq: HashMap::new(),
                stream_tx: Some(stream_tx),
                sequencer,
            }),
            dropped_count: AtomicU64::new(0),
        }
    }

    pub(crate) fn subscribe(&self) -> broadcast::Receiver<ModelStreamDelta> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.stream_tx.as_ref() {
            Some(tx) => tx.subscribe(),
            None => {
                let (tx, rx) = broadcast::channel(1);
                drop(tx);
                rx
            }
        }
    }

    pub(crate) fn dropped_count(&self) -> u64 {
        self.dropped_count.load(Ordering::SeqCst)
    }

    pub(crate) fn open(&self, key: StreamGateKey) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_keys.insert(key);
        guard.next_delta_seq.insert(key, 1);
    }

    /// Closes all active stream gate entries matching `(runtime_incarnation, operation_id)`.
    pub(crate) fn close_operation(
        &self,
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_keys.retain(|k| {
            !(k.runtime_incarnation == runtime_incarnation && k.operation_id == operation_id)
        });
        guard.next_delta_seq.retain(|k, _| {
            !(k.runtime_incarnation == runtime_incarnation && k.operation_id == operation_id)
        });
    }

    /// Closes all active stream gate entries (e.g. during Host shutdown).
    pub(crate) fn close_all_operations(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_keys.clear();
        guard.next_delta_seq.clear();
    }

    /// Publishes an authoritative `RuntimeEvent` into the optional cross-lane sequencer under
    /// the same happens-before lock as stream deltas, guaranteeing zero sequence inversions.
    pub(crate) fn sequence_runtime_event(&self, event: RuntimeEvent) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sequencer) = guard.sequencer.as_ref() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let _ = sequencer.record_runtime_event(event);
            }));
        }
    }

    /// Closes all active gates, drops the transient broadcast sender, and closes the optional
    /// cross-lane sequencer so waiting subscribers observe `Closed` after draining buffered items.
    pub(crate) fn shutdown_channels(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_keys.clear();
        guard.next_delta_seq.clear();
        guard.stream_tx = None;
        if let Some(sequencer) = guard.sequencer.as_ref() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                sequencer.close();
            }));
        }
    }

    pub(crate) fn emit_delta(
        &self,
        key: StreamGateKey,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        payload: StreamDeltaPayload,
    ) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.active_keys.contains(&key) {
            self.dropped_count.fetch_add(1, Ordering::SeqCst);
            return false;
        }
        let seq = {
            let entry = guard.next_delta_seq.entry(key).or_insert(1);
            let current = *entry;
            *entry = current.saturating_add(1);
            current
        };
        let delta = ModelStreamDelta {
            runtime_incarnation: key.runtime_incarnation,
            operation_id: key.operation_id,
            attempt: key.attempt,
            sequence: seq,
            thread_id,
            run_id,
            step_id,
            payload,
        };
        if let Some(tx) = guard.stream_tx.as_ref() {
            let _ = tx.send(delta.clone());
        }
        if let Some(sequencer) = guard.sequencer.as_ref() {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let _ = sequencer.record_stream_delta(delta);
            }));
        }
        true
    }
}

/// Worker-side handle bound to one `(RuntimeIncarnation, OperationId, attempt)` for emitting
/// transient model streaming deltas through `Host`'s egress gate.
#[derive(Clone)]
pub struct StreamEmitter {
    gate: Arc<StreamEgressGate>,
    key: StreamGateKey,
    thread_id: ThreadId,
    run_id: RunId,
    step_id: StepId,
    emitted_any: Arc<AtomicBool>,
}

impl StreamEmitter {
    pub(crate) fn new(
        gate: Arc<StreamEgressGate>,
        key: StreamGateKey,
        thread_id: ThreadId,
        run_id: RunId,
        step_id: StepId,
        emitted_any: Arc<AtomicBool>,
    ) -> Self {
        Self {
            gate,
            key,
            thread_id,
            run_id,
            step_id,
            emitted_any,
        }
    }

    pub fn key(&self) -> StreamGateKey {
        self.key
    }

    /// Emits a transient streaming delta for this emitter's bound `(incarnation, op_id, attempt)`.
    /// Returns `true` if admitted through the egress gate, `false` if dropped because the gate is closed.
    pub fn emit(&self, payload: StreamDeltaPayload) -> bool {
        let accepted = self.gate.emit_delta(
            self.key,
            self.thread_id.clone(),
            self.run_id,
            self.step_id,
            payload,
        );
        if accepted {
            self.emitted_any.store(true, Ordering::SeqCst);
        }
        accepted
    }

    /// Emits a transient delta stamped with an explicit `attempt` number through the same gate.
    /// Any mismatch against the currently open attempt is deterministically dropped.
    pub fn emit_with_attempt(&self, attempt: u32, payload: StreamDeltaPayload) -> bool {
        let key = StreamGateKey {
            runtime_incarnation: self.key.runtime_incarnation,
            operation_id: self.key.operation_id,
            attempt,
        };
        let accepted = self.gate.emit_delta(
            key,
            self.thread_id.clone(),
            self.run_id,
            self.step_id,
            payload,
        );
        if accepted {
            self.emitted_any.store(true, Ordering::SeqCst);
        }
        accepted
    }

    /// Emits a transient delta stamped with an explicit `(runtime_incarnation, operation_id, attempt)`
    /// key through the same gate. Any non-open key is deterministically dropped.
    pub fn emit_for_key(&self, key: StreamGateKey, payload: StreamDeltaPayload) -> bool {
        let accepted = self.gate.emit_delta(
            key,
            self.thread_id.clone(),
            self.run_id,
            self.step_id,
            payload,
        );
        if accepted {
            self.emitted_any.store(true, Ordering::SeqCst);
        }
        accepted
    }

    /// Returns `true` if at least one delta was admitted through the egress gate for this attempt.
    pub fn has_emitted_any(&self) -> bool {
        self.emitted_any.load(Ordering::SeqCst)
    }
}
