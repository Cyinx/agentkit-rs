//! Stable tool-call and operation references shared by runtime facts, history, and event payloads.

use serde::{Deserialize, Serialize};

use crate::ids::{OperationId, RunId, RuntimeIncarnation, SessionId, StepId, ThreadId};

/// Stable identity of one tool call in the original ordered `ToolUse` sequence.
///
/// Every field is carried as an exact decimal/string value; identifiers that are numeric in Rust
/// are never serialized as JSON numbers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CallRef {
    pub session_id: String,
    pub thread_id: String,
    pub run_id: String,
    pub step_id: String,
    pub call_index: String,
}

impl CallRef {
    pub fn new(
        session_id: impl Into<String>,
        thread_id: impl Into<String>,
        run_id: impl Into<String>,
        step_id: impl Into<String>,
        call_index: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            thread_id: thread_id.into(),
            run_id: run_id.into(),
            step_id: step_id.into(),
            call_index: call_index.into(),
        }
    }

    pub fn from_ids(
        session_id: &SessionId,
        thread_id: &ThreadId,
        run_id: RunId,
        step_id: StepId,
        call_index: usize,
    ) -> Self {
        Self {
            session_id: session_id.as_str().to_string(),
            thread_id: thread_id.as_str().to_string(),
            run_id: run_id.0.to_string(),
            step_id: step_id.0.to_string(),
            call_index: call_index.to_string(),
        }
    }
}

/// Identity of one external operation, distinct for authorization, approval, and execution.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct OpRef {
    pub session_id: String,
    pub runtime_incarnation: String,
    pub operation_id: String,
}

impl OpRef {
    pub fn new(
        session_id: impl Into<String>,
        runtime_incarnation: impl Into<String>,
        operation_id: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            runtime_incarnation: runtime_incarnation.into(),
            operation_id: operation_id.into(),
        }
    }

    pub fn from_ids(
        session_id: &SessionId,
        runtime_incarnation: RuntimeIncarnation,
        operation_id: OperationId,
    ) -> Self {
        Self {
            session_id: session_id.as_str().to_string(),
            runtime_incarnation: runtime_incarnation.0.to_string(),
            operation_id: operation_id.0.to_string(),
        }
    }
}

/// Runtime-side context from which per-call and per-operation references are derived.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CallScope {
    pub(crate) session_id: SessionId,
    pub(crate) thread_id: ThreadId,
    pub(crate) run_id: RunId,
    pub(crate) step_id: StepId,
    pub(crate) runtime_incarnation: RuntimeIncarnation,
}

impl CallScope {
    pub(crate) fn call_ref(&self, call_index: usize) -> CallRef {
        CallRef::from_ids(
            &self.session_id,
            &self.thread_id,
            self.run_id,
            self.step_id,
            call_index,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_ref_and_op_ref_serialize_all_fields_as_exact_strings() {
        let call = CallRef::from_ids(
            &SessionId::new("s-1"),
            &ThreadId::new("main"),
            RunId(7),
            StepId(9),
            12,
        );
        assert_eq!(
            serde_json::to_value(&call).expect("serialize"),
            serde_json::json!({
                "session_id": "s-1",
                "thread_id": "main",
                "run_id": "7",
                "step_id": "9",
                "call_index": "12",
            })
        );
        let op = OpRef::from_ids(
            &SessionId::new("s-1"),
            RuntimeIncarnation(3),
            OperationId(42),
        );
        assert_eq!(
            serde_json::to_value(&op).expect("serialize"),
            serde_json::json!({
                "session_id": "s-1",
                "runtime_incarnation": "3",
                "operation_id": "42",
            })
        );
        let json = serde_json::to_value(&call).expect("serialize");
        assert!(
            json.as_object()
                .expect("object")
                .values()
                .all(serde_json::Value::is_string)
        );
        let json = serde_json::to_value(&op).expect("serialize");
        assert!(
            json.as_object()
                .expect("object")
                .values()
                .all(serde_json::Value::is_string)
        );
    }

    #[test]
    fn refs_roundtrip_and_treat_large_values_as_text() {
        let call = CallRef::new(
            "s",
            "t",
            "18446744073709551615",
            "18446744073709551614",
            "0",
        );
        assert_eq!(
            serde_json::from_value::<CallRef>(serde_json::to_value(&call).expect("serialize"))
                .expect("roundtrip"),
            call
        );
        let op = OpRef::new("s", "18446744073709551615", "18446744073709551614");
        assert_eq!(
            serde_json::from_value::<OpRef>(serde_json::to_value(&op).expect("serialize"))
                .expect("roundtrip"),
            op
        );
    }
}
