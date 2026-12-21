//! Stable execution, tool-call and operation references.

use std::fmt;

use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::ids::{CommandId, OperationId, RunId, RuntimeIncarnation, SessionId, StepId, ThreadId};

/// The execution a caller observed when deciding to stop, steer or follow up.
///
/// A Run retains its identity across Steps, including an overflow Compaction. Only work
/// outside a Run uses the standalone Compaction or Wait identity. All three are fenced by
/// Session, Thread and RuntimeIncarnation, and carry numeric IDs as exact decimal strings.
/// A standalone Wait retains both its initiating CommandId and its monotonic runtime
/// OperationId so reusing the command id cannot revive an old target.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct ControlTarget {
    pub session_id: SessionId,
    pub thread_id: ThreadId,
    #[serde(serialize_with = "serialize_incarnation")]
    pub runtime_incarnation: RuntimeIncarnation,
    #[serde(flatten)]
    pub(crate) work: ControlledWork,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawControlTarget {
    #[serde(deserialize_with = "deserialize_kind")]
    kind: String,
    #[serde(deserialize_with = "deserialize_session_id")]
    session_id: SessionId,
    #[serde(deserialize_with = "deserialize_thread_id")]
    thread_id: ThreadId,
    #[serde(deserialize_with = "deserialize_incarnation")]
    runtime_incarnation: RuntimeIncarnation,
    // Missing fields default to None. Present fields decode their value directly so null
    // cannot masquerade as a missing or irrelevant identifier.
    #[serde(default, deserialize_with = "present_run_id")]
    run_id: Option<RunId>,
    #[serde(default, deserialize_with = "present_operation_id")]
    operation_id: Option<OperationId>,
    #[serde(default, deserialize_with = "present_command_id")]
    command_id: Option<CommandId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum ControlledWork {
    Run {
        #[serde(serialize_with = "serialize_run_id")]
        run_id: RunId,
    },
    Compaction {
        #[serde(serialize_with = "serialize_operation_id")]
        operation_id: OperationId,
    },
    Wait {
        /// The initiating Wait command, not the Abort command.
        command_id: CommandId,
        /// A monotonic runtime allocation that distinguishes repeated waits in one incarnation.
        #[serde(serialize_with = "serialize_operation_id")]
        operation_id: OperationId,
    },
}

impl<'de> Deserialize<'de> for ControlTarget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = RawControlTarget;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a flat control target object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                RawControlTarget::deserialize(MapAccessDeserializer::new(map))
            }
        }

        // Struct and enum derives can also accept positional sequences. Only the map shape
        // reaches the derived decoder here, which owns field, duplicate and type validation.
        let raw = deserializer.deserialize_map(ObjectVisitor)?;
        control_target_from_raw(raw).map_err(serde::de::Error::custom)
    }
}

fn control_target_from_raw(raw: RawControlTarget) -> Result<ControlTarget, &'static str> {
    if raw.session_id.as_str().trim().is_empty() {
        return Err("control target session_id must not be blank");
    }
    if raw.thread_id.as_str().trim().is_empty() {
        return Err("control target thread_id must not be blank");
    }
    let work = match (
        raw.kind.as_str(),
        raw.run_id,
        raw.operation_id,
        raw.command_id,
    ) {
        ("run", Some(run_id), None, None) => ControlledWork::Run { run_id },
        ("compaction", None, Some(operation_id), None) => {
            ControlledWork::Compaction { operation_id }
        }
        ("wait", None, Some(operation_id), Some(command_id)) => {
            if command_id.as_str().trim().is_empty() {
                return Err("control target command_id must not be blank");
            }
            ControlledWork::Wait {
                command_id,
                operation_id,
            }
        }
        _ => return Err("control target kind must match its required execution identifiers"),
    };
    Ok(ControlTarget {
        session_id: raw.session_id,
        thread_id: raw.thread_id,
        runtime_incarnation: raw.runtime_incarnation,
        work,
    })
}

fn serialize_incarnation<S: Serializer>(
    value: &RuntimeIncarnation,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&value.0)
}

pub(crate) fn serialize_run_id<S: Serializer>(
    value: &RunId,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&value.0)
}

fn serialize_operation_id<S: Serializer>(
    value: &OperationId,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&value.0)
}

fn custom_error<E: serde::de::Error>(message: &'static str) -> E {
    E::custom(message)
}

fn deserialize_kind<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    String::deserialize(deserializer)
        .map_err(|_| custom_error::<D::Error>("control target kind must be a string"))
}

fn deserialize_session_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<SessionId, D::Error> {
    SessionId::deserialize(deserializer)
        .map_err(|_| custom_error::<D::Error>("control target session_id must be a string"))
}

fn deserialize_thread_id<'de, D: Deserializer<'de>>(deserializer: D) -> Result<ThreadId, D::Error> {
    ThreadId::deserialize(deserializer)
        .map_err(|_| custom_error::<D::Error>("control target thread_id must be a string"))
}

fn deserialize_command_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<CommandId, D::Error> {
    CommandId::deserialize(deserializer)
        .map_err(|_| custom_error::<D::Error>("control target command_id must be a string"))
}

fn deserialize_decimal<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    const EXPECTED: &str = "expected a canonical u64 decimal string";
    let text = String::deserialize(deserializer).map_err(|_| custom_error::<D::Error>(EXPECTED))?;
    text.parse::<u64>()
        .ok()
        .filter(|parsed| parsed.to_string() == text)
        .ok_or_else(|| custom_error::<D::Error>(EXPECTED))
}

fn deserialize_incarnation<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<RuntimeIncarnation, D::Error> {
    deserialize_decimal(deserializer).map(RuntimeIncarnation)
}

pub(crate) fn deserialize_run_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<RunId, D::Error> {
    deserialize_decimal(deserializer).map(RunId)
}

fn deserialize_operation_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<OperationId, D::Error> {
    deserialize_decimal(deserializer).map(OperationId)
}

pub(crate) fn serialize_optional_run_id<S: Serializer>(
    value: &Option<RunId>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        Some(run_id) => serialize_run_id(run_id, serializer),
        None => serializer.serialize_none(),
    }
}

pub(crate) fn present_run_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<RunId>, D::Error> {
    deserialize_run_id(deserializer).map(Some)
}

fn present_operation_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<OperationId>, D::Error> {
    deserialize_operation_id(deserializer).map(Some)
}

fn present_command_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<CommandId>, D::Error> {
    deserialize_command_id(deserializer).map(Some)
}

impl ControlTarget {
    pub fn run(
        session_id: SessionId,
        thread_id: ThreadId,
        runtime_incarnation: RuntimeIncarnation,
        run_id: RunId,
    ) -> Self {
        Self {
            session_id,
            thread_id,
            runtime_incarnation,
            work: ControlledWork::Run { run_id },
        }
    }

    pub fn is_run(&self) -> bool {
        matches!(self.work, ControlledWork::Run { .. })
    }
}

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
