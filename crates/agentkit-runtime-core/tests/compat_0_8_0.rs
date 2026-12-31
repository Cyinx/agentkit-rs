//! Compatibility contract: checkpoints, events, and evidence written by 0.8.0 (which still
//! carried verified-ref/unknown-scope review metadata) decode and recover under the cleaned
//! schema. Removed keys are ignored as unknown fields; retained fields must survive intact.

use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::{
    CheckpointCoverage, CoreCheckpointV3, decode_checkpoint_envelope,
};
use agentkit_runtime_core::{
    CallDisposition, CallFact, CallRef, CanonicalMessage, ContentBlock, EntryId, LogicalTime,
    MessageRole, OperationId, RecoveryPolicy, RemainingEffect, RunFacts, Runtime, RuntimeConfig,
    RuntimeEvent, RuntimeEventPayload, SessionId, StepId, ThreadId, ToolCallId, ToolEvidence,
    ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
use serde_json::json;

const CHECKPOINT_0_8_0: &[u8] = include_bytes!("fixtures/v3_0_8_0_checkpoint.json");
const RUN_SETTLED_0_8_0: &str = include_str!("fixtures/run_settled_0_8_0.json");
const EVIDENCE_0_8_0: &str = include_str!("fixtures/evidence_0_8_0.json");

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("compat-080"));
    cfg.tools = vec![spec("write_seq")];
    cfg
}

fn waiting_entries() -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    let root = ThreadId::new("root");
    let entries = vec![
        TranscriptEntry {
            entry_id: EntryId(1),
            parent_entry_id: None,
            logical_time: ms(100),
            run_id: Some(agentkit_runtime_core::RunId(1)),
            step_id: Some(StepId(1)),
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::User,
                    content: vec![ContentBlock::Text {
                        text: "go".to_string(),
                        extra: BTreeMap::new(),
                    }],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
        TranscriptEntry {
            entry_id: EntryId(2),
            parent_entry_id: Some(EntryId(1)),
            logical_time: ms(100),
            run_id: Some(agentkit_runtime_core::RunId(1)),
            step_id: Some(StepId(1)),
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::Assistant,
                    content: vec![
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("a"),
                            name: "write_seq".to_string(),
                            arguments: json!({"target": "a.txt"}),
                            extra: BTreeMap::new(),
                        },
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("b"),
                            name: "write_seq".to_string(),
                            arguments: json!({"target": "b.txt"}),
                            extra: BTreeMap::new(),
                        },
                    ],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
    ];
    BTreeMap::from([(root, entries)])
}

#[test]
fn checkpoint_envelope_written_by_0_8_0_decodes_validates_and_recovers() {
    let decoded = decode_checkpoint_envelope(3, CHECKPOINT_0_8_0).expect("decode 0.8.0 checkpoint");
    decoded
        .validate_for_session(&SessionId::new("compat-080"))
        .expect("validate 0.8.0 checkpoint for session");
    assert_eq!(decoded.checkpoint.coverage, CheckpointCoverage::Complete);
    assert_eq!(
        decoded.checkpoint.execution_facts,
        vec![agentkit_runtime_core::checkpoint::CheckpointExecutionFact {
            thread_id: ThreadId::new("root"),
            run_id: agentkit_runtime_core::RunId(1),
            step_id: StepId(1),
            call_index: 0,
            execution_id: OperationId(3),
        }],
        "0.8.0 execution_facts entries must decode with their exact call/execution identity"
    );
    assert_eq!(decoded.checkpoint.run_facts.len(), 1);
    let restored = decoded.checkpoint.run_facts[0].facts;
    assert_eq!(restored.terminated, 1);
    assert_eq!(restored.unknown, 1);
    assert_eq!(restored.not_executed, 0);
    assert!(!restored.overflowed);
    assert_eq!(restored.coverage, CheckpointCoverage::Complete);

    let (mut runtime, output) = Runtime::recover_v3(
        config(),
        decoded.checkpoint.clone(),
        waiting_entries(),
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("0.8.0 checkpoint recovers");
    assert!(output.state_changed);
    assert!(output.call_facts.is_empty());
    assert!(
        output.operations.iter().any(|operation| matches!(
            operation,
            agentkit_runtime_core::Operation::RequestApproval(_)
        )),
        "valid quiescent approval is re-issued under a fresh operation id"
    );
    assert_eq!(
        runtime
            .inspect_thread(&ThreadId::new("root"))
            .unwrap()
            .active_run_facts,
        Some(restored)
    );
    assert_eq!(
        runtime
            .inspect_thread(&ThreadId::new("root"))
            .unwrap()
            .status,
        agentkit_runtime_core::ThreadStatus::WaitingApproval
    );
    let cp = runtime.checkpoint_v3();
    assert_eq!(
        cp.execution_facts, decoded.checkpoint.execution_facts,
        "execution_facts must survive 0.8.0 decode -> recover_v3 -> checkpoint_v3 unchanged"
    );
    assert_eq!(cp.run_facts[0].facts, restored);
    let reserialized = serde_json::to_value(&cp).unwrap();
    assert!(
        reserialized["run_facts"][0]["facts"]
            .get("verified")
            .is_none()
    );
    let raw_cp: serde_json::Value = serde_json::from_slice(CHECKPOINT_0_8_0).unwrap();
    assert_eq!(
        reserialized["execution_facts"], raw_cp["execution_facts"],
        "re-checkpointed execution_facts wire JSON must match the 0.8.0 input"
    );

    // The recovered runtime can be driven forward into settlement and checkpointed again.
    runtime
        .ingest_command(agentkit_runtime_core::RuntimeCommand::Abort(
            agentkit_runtime_core::AbortCommand {
                command_id: agentkit_runtime_core::CommandId::new("abort-after-compat"),
                thread_id: ThreadId::new("root"),
                target: runtime.control_target(&ThreadId::new("root")).unwrap(),
                reason: Some("stop".to_string()),
            },
        ))
        .unwrap();
    let settled = runtime.step(ms(210)).unwrap();
    let expected = RunFacts {
        terminated: 2,
        unknown: 1,
        not_executed: 1,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert!(
        settled
            .run_fact_updates
            .iter()
            .any(|update| update.terminal)
    );
    assert_eq!(settle_facts(&settled.events), Some(expected));
    assert_eq!(
        runtime
            .inspect_thread(&ThreadId::new("root"))
            .unwrap()
            .last_run_facts,
        Some(expected)
    );
}

fn settle_facts(events: &[RuntimeEvent]) -> Option<RunFacts> {
    events.iter().find_map(|event| match &event.payload {
        RuntimeEventPayload::RunSettled { run_facts, .. } => *run_facts,
        _ => None,
    })
}

#[test]
fn run_settled_event_and_evidence_written_by_0_8_0_decode_without_removed_fields() {
    let event: RuntimeEvent = serde_json::from_str(RUN_SETTLED_0_8_0).expect("decode 0.8.0 event");
    match &event.payload {
        RuntimeEventPayload::RunSettled {
            run_facts,
            abort_origin,
            ..
        } => {
            assert_eq!(
                *run_facts,
                Some(RunFacts {
                    terminated: 2,
                    unknown: 1,
                    not_executed: 1,
                    overflowed: false,
                    coverage: CheckpointCoverage::Complete,
                })
            );
            assert_eq!(
                *abort_origin,
                Some(agentkit_runtime_core::RunAbortOrigin::Command)
            );
        }
        other => panic!("expected RunSettled, got {other:?}"),
    }
    let reserialized = serde_json::to_value(&event).unwrap();
    assert!(
        reserialized["payload"]["run_facts"]
            .get("verified")
            .is_none()
    );

    let wire: serde_json::Value = serde_json::from_str(EVIDENCE_0_8_0).unwrap();
    let evidence: ToolEvidence =
        serde_json::from_value(wire["tool_evidence"].clone()).expect("decode 0.8.0 evidence");
    assert_eq!(evidence.source.as_deref(), Some("fs-adapter"));
    assert_eq!(evidence.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        evidence.uncertainty_reason.as_deref(),
        Some("tail not observed")
    );
    let fact: CallFact =
        serde_json::from_value(wire["call_fact"].clone()).expect("decode 0.8.0 call fact");
    assert_eq!(fact.call, CallRef::new("compat-080", "root", "1", "1", "0"));
    assert_eq!(fact.source.as_deref(), Some("fs-adapter"));
    assert_eq!(fact.disposition, CallDisposition::ReturnedOk);
    assert_eq!(fact.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        fact.uncertainty_reason.as_deref(),
        Some("tail not observed")
    );
    assert_eq!(
        serde_json::to_value(&evidence)
            .unwrap()
            .get("unknown_scope"),
        None
    );
    let fact_json = serde_json::to_value(&fact).unwrap();
    assert_eq!(fact_json.get("verified_refs"), None);
    assert_eq!(fact_json.get("unknown_scope"), None);
    assert_eq!(
        fact_json.get("remaining_effect").and_then(|v| v.as_str()),
        Some("unknown")
    );
    let facts: RunFacts =
        serde_json::from_value(wire["run_facts"].clone()).expect("decode 0.8.0 run facts");
    assert_eq!(facts.terminated, 2);
    assert_eq!(facts.unknown, 1);
    assert_eq!(facts.not_executed, 1);
    assert_eq!(
        serde_json::to_value(&evidence)
            .unwrap()
            .get("verified_refs"),
        None,
        "removed fields must not reappear on newly serialized evidence"
    );

    let checkpoint: CoreCheckpointV3 = serde_json::from_slice(CHECKPOINT_0_8_0).unwrap();
    assert!(checkpoint.validate().is_ok());
}
