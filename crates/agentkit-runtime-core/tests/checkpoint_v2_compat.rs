//! Checkpoint v2 -> v3 compatibility (ticket 11).
//!
//! The pinned sample in `fixtures/v2_0_3_0_checkpoint.json` / `..._windows.json` was produced
//! through the public 0.3.0 runtime interface and contains a running tool, a completed item
//! with unknown effects in an unclosed approval batch, a quiescent approval, and an
//! overflow-suspended compaction with a queued Prompt.

use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::{
    CheckpointCoverage, CheckpointExecutionFact, CheckpointMissingField, CoreCheckpointV3,
    DecodedCheckpoint, SCHEMA_VERSION_V2, SCHEMA_VERSION_V3, ToolCallItemStateCheckpoint,
    ToolItemReadState, decode_checkpoint_bytes, decode_checkpoint_envelope, decode_checkpoint_str,
    decode_checkpoint_value,
};
use agentkit_runtime_core::{
    AbortCommand, CommandId, CompactionPolicy, ControlTarget, CoreCheckpoint, CoreError,
    LogicalTime, MessageRole, Operation, OperationId, RecoveryPolicy, RunId, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeIncarnation, SCHEMA_VERSION, SessionId, SideEffectStatus,
    ThreadId, ThreadStatus, TranscriptEntry, TranscriptEntryKind,
};
use serde_json::{Value, json};

const V2_CHECKPOINT_JSON: &str = include_str!("fixtures/v2_0_3_0_checkpoint.json");
const V2_WINDOWS_JSON: &str = include_str!("fixtures/v2_0_3_0_windows.json");
const SAMPLE_SESSION: &str = "checkpoint-v2-0.3.0-sample";

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn sample_config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new(SAMPLE_SESSION))
        .with_tool(agentkit_runtime_core::ToolSpec {
            name: "write_file".into(),
            read_only: false,
            sequential: false,
            interrupts_run: false,
            schema_version: Some("1.0".into()),
            metadata: BTreeMap::new(),
        })
        .with_tool(agentkit_runtime_core::ToolSpec {
            name: "read_file".into(),
            read_only: true,
            sequential: false,
            interrupts_run: false,
            schema_version: Some("1.0".into()),
            metadata: BTreeMap::new(),
        });
    cfg.max_active_main_runs = 8;
    cfg.max_active_sub_runs = 8;
    cfg.compaction_policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(true)
        .with_keep_recent_messages(2);
    cfg
}

fn fixture_windows() -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    serde_json::from_str(V2_WINDOWS_JSON).expect("fixture windows parse")
}

fn replace_schema_version(raw: &str, from: u32, to: u32) -> String {
    let needle = format!("\"schema_version\": {from},");
    assert_eq!(raw.matches(&needle).count(), 1);
    raw.replacen(&needle, &format!("\"schema_version\": {to},"), 1)
}

#[test]
fn pinned_v2_sample_converts_explicitly_and_deterministically_without_touching_bodies() {
    assert_eq!(SCHEMA_VERSION, SCHEMA_VERSION_V2);
    assert_eq!(SCHEMA_VERSION, 2);
    assert_eq!(SCHEMA_VERSION_V3, 3);

    // Decoding needs only the stored checkpoint, not transcript bodies.
    let decoded = decode_checkpoint_str(V2_CHECKPOINT_JSON).expect("v2 sample decodes");
    assert_eq!(decoded.readout.source_schema_version, SCHEMA_VERSION_V2);
    assert_eq!(decoded.checkpoint.body.schema_version, SCHEMA_VERSION_V3);
    assert_eq!(
        decoded.checkpoint.coverage,
        CheckpointCoverage::LegacyPartial
    );
    assert_eq!(decoded.readout.coverage, CheckpointCoverage::LegacyPartial);
    assert!(decoded.checkpoint.execution_facts.is_empty());
    assert_eq!(
        decoded.readout.missing_fields,
        vec![CheckpointMissingField::RunSummary],
        "v2 has no complete per-run summary and must keep that gap explicit"
    );
    decoded
        .validate_for_session(&SessionId::new(SAMPLE_SESSION))
        .expect("sample belongs to its session");
    let err = decoded
        .validate_for_session(&SessionId::new("another-session"))
        .unwrap_err();
    assert_eq!(err.code(), "corrupted_checkpoint");

    // The converted v3 checkpoint validates and preserves every v2 durable field.
    decoded
        .checkpoint
        .validate()
        .expect("converted v3 validates");
    assert_eq!(
        decoded.checkpoint.body.session_id,
        SessionId::new(SAMPLE_SESSION)
    );
    assert_eq!(
        decoded.checkpoint.body.runtime_incarnation,
        RuntimeIncarnation(1)
    );
    assert_eq!(decoded.checkpoint.body.last_logical_time, ms(13));
    let threads: BTreeMap<&str, _> = decoded
        .checkpoint
        .body
        .threads
        .iter()
        .map(|t| (t.thread_id.as_str(), t))
        .collect();
    assert_eq!(threads["active"].status, ThreadStatus::Running);
    assert_eq!(threads["approval"].status, ThreadStatus::WaitingApproval);
    assert_eq!(threads["compacting"].status, ThreadStatus::Compacting);
    let compaction = threads["compacting"]
        .active_compaction
        .as_ref()
        .expect("suspended compaction preserved");
    assert_eq!(
        compaction
            .suspended_run
            .as_ref()
            .expect("suspended run preserved")
            .run_id
            .0,
        4
    );
    assert_eq!(compaction.queued_prompts.len(), 1);
    assert_eq!(
        compaction.queued_prompts[0].command_id.as_str(),
        "cmd-queued-compacting"
    );

    // Repeatability: same bytes -> identical conversion and serialization.
    let again = decode_checkpoint_str(V2_CHECKPOINT_JSON).expect("second decode");
    assert_eq!(again, decoded);
    let serialized = serde_json::to_string(&decoded.checkpoint).unwrap();
    let as_value: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(as_value["schema_version"], json!(3));
    assert_eq!(as_value["coverage"], json!("legacy_partial"));
    assert!(
        as_value.get("body").is_none(),
        "body is flattened, not nested"
    );
    assert!(as_value.get("execution_facts").is_none());
    let reparsed = decode_checkpoint_str(&serialized).expect("converted v3 re-decodes");
    assert_eq!(reparsed.checkpoint, decoded.checkpoint);
    assert_eq!(reparsed.readout.coverage, CheckpointCoverage::LegacyPartial);
    assert_eq!(
        reparsed.readout.missing_fields,
        decoded.readout.missing_fields
    );
    assert_eq!(reparsed.readout.tool_items, decoded.readout.tool_items);

    // The stored checkpoint format stays O(1): no transcript bodies were added by conversion.
    for marker in [
        "parent_entry_id",
        "\"transcript\"",
        "perform an active write",
    ] {
        assert!(
            !serialized.contains(marker),
            "converted checkpoint must not inline transcript bodies; found {marker}"
        );
    }
    assert!(V2_CHECKPOINT_JSON.contains("\"schema_version\": 2"));

    // The explicit v2 constructor and the decoder agree.
    let v2 = CoreCheckpoint::from_json_str(V2_CHECKPOINT_JSON).expect("v2 parses");
    let converted = CoreCheckpointV3::from_v2(v2.clone()).expect("v2 converts");
    assert_eq!(converted, decoded.checkpoint);
    assert_eq!(v2.readout(), decoded.readout);

    // Envelope decoding requires the outer and inner versions to agree before conversion.
    let v2_wrapped = decode_checkpoint_envelope(SCHEMA_VERSION_V2, V2_CHECKPOINT_JSON.as_bytes())
        .expect("matching v2 envelope decodes");
    assert_eq!(v2_wrapped, decoded);
    let v3_wrapped = decode_checkpoint_envelope(SCHEMA_VERSION_V3, serialized.as_bytes())
        .expect("matching v3 envelope decodes");
    assert_eq!(v3_wrapped.readout.source_schema_version, SCHEMA_VERSION_V3);
    assert_eq!(v3_wrapped.checkpoint, decoded.checkpoint);
    assert_eq!(
        decode_checkpoint_bytes(V2_CHECKPOINT_JSON.as_bytes()).unwrap(),
        decoded
    );
    assert_eq!(
        decode_checkpoint_value(serde_json::from_str(V2_CHECKPOINT_JSON).unwrap()).unwrap(),
        decoded
    );
}

#[test]
fn legacy_readout_exposes_completed_unknown_effects_without_inventing_execution_or_summary() {
    let decoded = decode_checkpoint_str(V2_CHECKPOINT_JSON).unwrap();
    let readout = &decoded.readout;

    // Three unclosed-batch items across the active run and the quiescent approval run.
    assert_eq!(readout.tool_items.len(), 3);
    let item = |call_id: &str| {
        readout
            .tool_items
            .iter()
            .find(|i| i.call_id.as_str() == call_id)
            .unwrap_or_else(|| panic!("missing readout item {call_id}"))
    };

    // Running active tool: its execution intent id is present.
    let active = item("call-active");
    assert_eq!(active.thread_id, ThreadId::new("active"));
    assert_eq!(active.state, ToolItemReadState::Running);
    assert!(!active.read_only);
    assert_eq!(active.execution_id, Some(OperationId(3)));
    assert_eq!(active.side_effect_status, None);
    assert!(active.missing_fields.is_empty());
    assert!(!active.suspended_by_compaction);
    assert_eq!(active.coverage, CheckpointCoverage::LegacyPartial);
    assert!(!active.is_unknown_write());

    // Completed item in the unclosed approval batch: explicit Unknown survives, execution id
    // is retained as missing, and the item is visible before any ToolResult enters history.
    let completed = item("call-approved");
    assert_eq!(completed.thread_id, ThreadId::new("approval"));
    assert_eq!(completed.state, ToolItemReadState::Completed);
    assert!(completed.is_completed());
    assert!(completed.is_unknown_write());
    assert_eq!(
        completed.side_effect_status,
        Some(SideEffectStatus::Unknown)
    );
    assert_eq!(completed.is_error, Some(true));
    assert_eq!(completed.error_code.as_deref(), Some("timeout"));
    assert_eq!(
        completed.execution_id, None,
        "v2 Completed has no execution id"
    );
    assert_eq!(
        completed.missing_fields,
        vec![CheckpointMissingField::ExecutionId]
    );
    assert_eq!(completed.coverage, CheckpointCoverage::LegacyPartial);

    // Quiescent approval item: its approval operation id must not be borrowed as execution.
    let approval_cp = decoded
        .checkpoint
        .body
        .threads
        .iter()
        .find(|t| t.thread_id.as_str() == "approval")
        .unwrap();
    let approval_batch = approval_cp
        .active_run
        .as_ref()
        .unwrap()
        .tool_batch
        .as_ref()
        .unwrap();
    match &approval_batch.items[0].state {
        ToolCallItemStateCheckpoint::Completed {
            side_effect_status, ..
        } => assert_eq!(*side_effect_status, SideEffectStatus::Unknown),
        other => panic!("expected Completed state, got {other:?}"),
    }
    let approval_operation_id = match &approval_batch.items[1].state {
        ToolCallItemStateCheckpoint::AwaitingApproval { operation_id, .. } => *operation_id,
        other => panic!("expected AwaitingApproval, got {other:?}"),
    };
    assert_eq!(approval_operation_id, OperationId(8));
    let waiting = item("call-waiting");
    assert_eq!(waiting.state, ToolItemReadState::AwaitingApproval);
    assert_eq!(waiting.execution_id, None);
    assert_ne!(waiting.execution_id, Some(approval_operation_id));
    assert_eq!(waiting.side_effect_status, None);
    assert!(waiting.missing_fields.is_empty());
    assert!(!waiting.is_unknown_write());

    // The completed item really is not in history yet (the batch has not grouped into
    // transcript entries).
    let windows = fixture_windows();
    let approval_transcript = &windows[&ThreadId::new("approval")];
    assert!(approval_transcript.iter().all(|entry| !matches!(
        &entry.kind,
        TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool
    )));

    // A recorded `none` comparison stays `none`; the reader does not turn missing execution
    // ids or legacy coverage into an unknown write or a complete summary.
    let mut control: Value = serde_json::from_str(V2_CHECKPOINT_JSON).unwrap();
    control["threads"][1]["active_run"]["tool_batch"]["items"][0]["state"]["side_effect_status"] =
        json!("none");
    let control = decode_checkpoint_value(control).unwrap();
    let control_item = control
        .readout
        .tool_items
        .iter()
        .find(|i| i.call_id.as_str() == "call-approved")
        .unwrap();
    assert_eq!(
        control_item.side_effect_status,
        Some(SideEffectStatus::None)
    );
    assert!(!control_item.is_unknown_write());
    assert_eq!(
        control_item.missing_fields,
        vec![CheckpointMissingField::ExecutionId]
    );
    assert_eq!(control.readout.coverage, CheckpointCoverage::LegacyPartial);
    assert_eq!(
        control.readout.missing_fields,
        vec![CheckpointMissingField::RunSummary]
    );
}

#[test]
fn legacy_readout_covers_completed_items_in_a_compaction_suspended_batch() {
    let mut decoded = decode_checkpoint_str(V2_CHECKPOINT_JSON).unwrap();
    let approval_batch = decoded
        .checkpoint
        .body
        .threads
        .iter()
        .find(|t| t.thread_id.as_str() == "approval")
        .unwrap()
        .active_run
        .as_ref()
        .unwrap()
        .tool_batch
        .clone()
        .unwrap();
    let compacting = decoded
        .checkpoint
        .body
        .threads
        .iter_mut()
        .find(|t| t.thread_id.as_str() == "compacting")
        .unwrap();
    compacting
        .active_compaction
        .as_mut()
        .unwrap()
        .suspended_run
        .as_mut()
        .unwrap()
        .tool_batch = Some(approval_batch);
    decoded
        .checkpoint
        .validate()
        .expect("suspended batch is valid");

    let serialized = serde_json::to_string(&decoded.checkpoint).unwrap();
    let suspended = decode_checkpoint_str(&serialized).unwrap();
    let items: Vec<_> = suspended
        .readout
        .tool_items
        .iter()
        .filter(|i| i.suspended_by_compaction)
        .collect();
    assert_eq!(items.len(), 2);
    let unknown = items
        .iter()
        .find(|i| i.call_id.as_str() == "call-approved")
        .unwrap();
    assert_eq!(unknown.thread_id, ThreadId::new("compacting"));
    assert_eq!(unknown.run_id.0, 4);
    assert_eq!(unknown.step_id.0, 4);
    assert!(unknown.is_unknown_write());
    assert_eq!(unknown.execution_id, None);
    assert_eq!(
        unknown.missing_fields,
        vec![CheckpointMissingField::ExecutionId]
    );
    let waiting = items
        .iter()
        .find(|i| i.call_id.as_str() == "call-waiting")
        .unwrap();
    assert_eq!(waiting.state, ToolItemReadState::AwaitingApproval);
    assert_eq!(waiting.execution_id, None);
}

#[test]
fn v2_sample_recovers_without_replaying_or_dropping_approval() {
    let checkpoint = CoreCheckpoint::from_json_str(V2_CHECKPOINT_JSON).unwrap();
    let windows = fixture_windows();
    let windows_before = windows.clone();

    let (recovered, out) = Runtime::recover(
        sample_config(),
        checkpoint,
        windows.clone(),
        ms(1000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("pinned v2 sample recovers");
    assert!(out.state_changed);
    assert_eq!(
        windows, windows_before,
        "reading/recovery does not rewrite bodies"
    );
    assert!(
        out.operations
            .iter()
            .all(|op| matches!(op, Operation::RequestApproval(_))),
        "only valid quiescent approvals may be re-requested: {:?}",
        out.operations
    );
    let renewed = out
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(req) if req.call_id.as_str() == "call-waiting" => {
                Some(req.clone())
            }
            _ => None,
        })
        .expect("valid approval is preserved and renewed");
    assert_eq!(renewed.runtime_incarnation, RuntimeIncarnation(2));
    assert_ne!(renewed.operation_id, OperationId(8));

    let active = recovered.inspect_thread(&ThreadId::new("active")).unwrap();
    assert_eq!(active.status, ThreadStatus::Errored);
    assert!(matches!(
        active.last_run_outcome,
        Some(agentkit_runtime_core::RunOutcome::Interrupted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        })
    ));

    let approval = recovered
        .inspect_thread(&ThreadId::new("approval"))
        .unwrap();
    assert_eq!(approval.status, ThreadStatus::WaitingApproval);
    assert_eq!(approval.active_run_id.map(|r| r.0), Some(2));
    assert!(
        approval
            .pending_approvals
            .iter()
            .any(|p| p.call_id.as_str() == "call-waiting")
    );
    // Completed item A is not re-emitted as a second completion event.
    assert!(out.events.iter().all(|ev| !matches!(
        &ev.payload,
        agentkit_runtime_core::RuntimeEventPayload::ToolCallCompleted { call_index: 0, .. }
            if ev.thread_id == ThreadId::new("approval")
    )));

    let compacting = recovered
        .inspect_thread(&ThreadId::new("compacting"))
        .unwrap();
    assert_eq!(compacting.status, ThreadStatus::Errored);
    assert!(matches!(
        compacting.last_run_outcome,
        Some(agentkit_runtime_core::RunOutcome::Failed { ref error })
            if error.code == "compaction_failed"
    ));
    assert!(out.events.iter().any(|ev| {
        ev.thread_id == ThreadId::new("compacting")
            && ev.command_id.as_ref().map(|c| c.as_str()) == Some("cmd-queued-compacting")
            && matches!(
                ev.payload,
                agentkit_runtime_core::RuntimeEventPayload::RunSettled {
                    outcome: agentkit_runtime_core::RunOutcome::Failed { .. },
                    ..
                }
            )
    }));
}

#[test]
fn legacy_v2_recovery_exposes_exact_run_target_for_preserved_approval() {
    let checkpoint = CoreCheckpoint::from_json_str(V2_CHECKPOINT_JSON).unwrap();
    let windows = fixture_windows();
    let (mut recovered, out) = Runtime::recover(
        sample_config(),
        checkpoint,
        windows,
        ms(1000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("pinned v2 sample recovers");

    let approval = ThreadId::new("approval");
    let target = recovered
        .control_target(&approval)
        .expect("preserved approval keeps its Run target");
    assert!(target.is_run());
    assert_eq!(
        target,
        ControlTarget::run(
            SessionId::new(SAMPLE_SESSION),
            approval.clone(),
            RuntimeIncarnation(2),
            RunId(2),
        )
    );
    let summary = recovered
        .inspect_graph()
        .threads
        .into_iter()
        .find(|summary| summary.thread_id == approval)
        .expect("approval summary");
    assert_eq!(summary.control_target, Some(target.clone()));
    let stale = ControlTarget::run(
        SessionId::new(SAMPLE_SESSION),
        approval.clone(),
        RuntimeIncarnation(1),
        RunId(2),
    );
    assert_eq!(
        recovered
            .ingest_command(RuntimeCommand::Abort(AbortCommand {
                command_id: CommandId::new("before-recovery"),
                thread_id: approval.clone(),
                target: stale,
                reason: None,
            }))
            .unwrap_err(),
        CoreError::ControlTargetChanged {
            thread_id: approval.clone()
        }
    );
    assert_eq!(recovered.control_target(&approval), Some(target));
    assert!(out.operations.iter().any(|operation| matches!(
        operation,
        Operation::RequestApproval(request) if request.thread_id == approval
    )));

    assert_eq!(recovered.control_target(&ThreadId::new("active")), None);
    assert_eq!(recovered.control_target(&ThreadId::new("compacting")), None);
}

#[test]
fn native_v3_decoding_and_version_rejection_are_strict() {
    let decoded = decode_checkpoint_str(V2_CHECKPOINT_JSON).unwrap();
    let mut native = decoded.checkpoint.clone();
    native.coverage = CheckpointCoverage::Complete;
    // Give the completed item a retained execution id below next_operation_id (12).
    native.execution_facts.push(CheckpointExecutionFact {
        thread_id: ThreadId::new("approval"),
        run_id: agentkit_runtime_core::RunId(2),
        step_id: agentkit_runtime_core::StepId(2),
        call_index: 0,
        execution_id: OperationId(7),
    });
    let native_json = serde_json::to_string(&native).unwrap();
    let native_decoded: DecodedCheckpoint =
        decode_checkpoint_str(&native_json).expect("native v3 decodes");
    assert_eq!(native_decoded.checkpoint, native);
    assert_eq!(
        native_decoded.readout.source_schema_version,
        SCHEMA_VERSION_V3
    );
    assert_eq!(
        native_decoded.readout.coverage,
        CheckpointCoverage::Complete
    );
    assert!(native_decoded.readout.missing_fields.is_empty());
    let completed = native_decoded
        .readout
        .tool_items
        .iter()
        .find(|i| i.call_id.as_str() == "call-approved")
        .unwrap();
    assert_eq!(completed.execution_id, Some(OperationId(7)));
    assert!(completed.missing_fields.is_empty());
    assert_eq!(completed.coverage, CheckpointCoverage::Complete);
    assert!(completed.is_unknown_write());

    // Unsupported schema versions fail machine-readably, including a v4 future version.
    for bad in [0u32, 1, 4, 99, u32::MAX] {
        let raw = replace_schema_version(V2_CHECKPOINT_JSON, 2, bad);
        let err = decode_checkpoint_str(&raw).expect_err("unsupported version must fail");
        assert_eq!(
            err,
            CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION_V3,
                actual: bad,
            }
        );
        assert_eq!(err.code(), "unsupported_schema_version");
    }

    // Missing / malformed version fields are corrupted, not silently defaulted.
    for broken in [
        "not json".to_string(),
        r#"{"session_id":"s"}"#.to_string(),
        r#"{"schema_version":null}"#.to_string(),
        r#"{"schema_version":"3"}"#.to_string(),
        r#"{"schema_version":-1}"#.to_string(),
        r#"{"schema_version":3.5}"#.to_string(),
        "[]".to_string(),
    ] {
        let err = decode_checkpoint_str(&broken).expect_err("malformed version must fail");
        assert_eq!(err.code(), "corrupted_checkpoint", "{broken}: {err:?}");
    }

    // Merely bumping the v2 schema number to 3 is not accepted: v3 requires an explicit
    // coverage marker and validates its own shape.
    let bumped = replace_schema_version(V2_CHECKPOINT_JSON, 2, 3);
    let err = decode_checkpoint_str(&bumped).expect_err("v2 shape bumped to v3 must fail");
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");

    // Envelope and payload versions must agree before conversion.
    let v3_bytes = native_json.as_bytes();
    let v2_bytes = V2_CHECKPOINT_JSON.as_bytes();
    for (outer, payload, expected_code) in [
        (SCHEMA_VERSION_V2, v3_bytes, "corrupted_checkpoint"),
        (SCHEMA_VERSION_V3, v2_bytes, "corrupted_checkpoint"),
        (9, v2_bytes, "unsupported_schema_version"),
        (9, v3_bytes, "unsupported_schema_version"),
    ] {
        let err = decode_checkpoint_envelope(outer, payload)
            .expect_err("mismatched or unsupported envelope must fail");
        assert_eq!(err.code(), expected_code, "outer={outer}");
    }

    // v3 execution facts must reference an active/suspended completed item and respect the
    // monotonic operation counter; duplicates and unknown items are rejected.
    for (label, fact) in [
        (
            "counter",
            CheckpointExecutionFact {
                execution_id: OperationId(12), // == counters.next_operation_id
                ..native.execution_facts[0].clone()
            },
        ),
        (
            "missing item",
            CheckpointExecutionFact {
                call_index: 9,
                ..native.execution_facts[0].clone()
            },
        ),
        (
            "unknown thread",
            CheckpointExecutionFact {
                thread_id: ThreadId::new("ghost"),
                ..native.execution_facts[0].clone()
            },
        ),
    ] {
        let mut bad = native.clone();
        bad.execution_facts = vec![fact];
        let raw = serde_json::to_string(&bad).unwrap();
        assert_eq!(
            decode_checkpoint_str(&raw).unwrap_err().code(),
            "corrupted_checkpoint",
            "fact case {label}"
        );
    }
    let mut duplicate = native.clone();
    duplicate
        .execution_facts
        .push(native.execution_facts[0].clone());
    let raw = serde_json::to_string(&duplicate).unwrap();
    assert_eq!(
        decode_checkpoint_str(&raw).unwrap_err().code(),
        "corrupted_checkpoint"
    );

    // v3 still enforces the shared graph/window invariants from v2.
    let mut duplicate_thread = native;
    let dup = duplicate_thread.body.threads[0].clone();
    duplicate_thread.body.threads.push(dup);
    let raw = serde_json::to_string(&duplicate_thread).unwrap();
    assert_eq!(
        decode_checkpoint_str(&raw).unwrap_err().code(),
        "duplicate_thread_id"
    );
}
