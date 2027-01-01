use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::{
    ActiveCompactionCheckpoint, ActiveRunCheckpoint, ActiveWaitCheckpoint,
    BatchExecutionModeCheckpoint, CheckpointCoverage, FrozenApprovalCheckpoint,
    QueuedUserInputCheckpoint, ToolBatchCheckpoint, ToolCallItemCheckpoint,
    ToolCallItemStateCheckpoint, WaitSourceCheckpoint,
};
use agentkit_runtime_core::{
    AbortCommand, ApprovalRejectionAction, ApprovalResolutionOutcome, AttachThreadSpec,
    AuthorizeToolOperationResult, BlobRef, CallDisposition, CancelOperation, CanonicalMessage,
    ChildNotice, CloseAgentArgs, CommandAck, CommandId, CommandOutcome, CompactionOperationResult,
    CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock, ContinueRunCommand,
    ControlTarget, CoreCheckpoint, CoreError, DurabilityClass, EntryId, GraphView, IdCounters,
    IgnoredResultReason, LogicalTime, MessageRole, ModelFailureKind, ModelOperationResult,
    ModelResponse, ModelRetryPolicy, Operation, OperationError, OperationErrorKind, OperationId,
    OperationKind, OperationResult, OperationResultPayload, PendingApprovalView, PromptCommand,
    RecoveryPolicy, RemainingEffect, RequestApprovalOperation, ResolveApprovalCommand,
    RunAbortOrigin, RunFacts, RunId, RunOutcome, RunPhase, RunTimeoutCheckpoint, RuntimeCommand,
    RuntimeConfig, RuntimeEvent, RuntimeEventPayload, RuntimeIncarnation, SCHEMA_VERSION,
    SessionId, SideEffectStatus, SpawnAgentArgs, SpawnMode, StepId, StepOutput, SystemPrompt,
    ThreadCheckpoint, ThreadEntryDelta, ThreadHeader, ThreadId, ThreadStatus, ThreadSummary,
    ThreadView, TokenUsage, ToolAuthorizationDecision, ToolAuthorizationMode,
    ToolAuthorizationOutcome, ToolCall, ToolCallId, ToolFailureKind, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, UpdateSessionSurfaceCommand, WaitAgentsArgs, WaitMode, WaitOutcomeStatus,
    WaitResult, WaitTargetSnapshot, WaitView, jcs_canonicalize,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const COMMANDS_GOLDEN: &str = include_str!("fixtures/commands.json");
const OPERATIONS_GOLDEN: &str = include_str!("fixtures/operations.json");
const OPERATION_RESULTS_GOLDEN: &str = include_str!("fixtures/operation_results.json");
const MESSAGES_AND_TOOLS_GOLDEN: &str = include_str!("fixtures/messages_and_tools.json");
const EVENTS_AND_ERRORS_GOLDEN: &str = include_str!("fixtures/events_and_errors.json");
const EXECUTION_WIRE_GOLDEN: &str = include_str!("fixtures/execution_wire.json");

fn is_snake_case_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Recursively verifies that all schema keys (excluding opaque user payload containers)
/// strictly conform to `snake_case`.
fn assert_schema_keys_snake_case(value: &Value, path: &str) {
    const OPAQUE_KEY_CONTAINERS: &[&str] = &[
        "extra",
        "metadata",
        "provider_metadata",
        "raw",
        "raw_arguments",
        "canonical_arguments",
        "arguments",
    ];

    match value {
        Value::Object(map) => {
            for (k, v) in map {
                assert!(
                    is_snake_case_identifier(k),
                    "non-snake_case key `{k}` found at `{path}.{k}`"
                );
                if OPAQUE_KEY_CONTAINERS.contains(&k.as_str()) {
                    continue;
                }
                // `ToolResult.content` and `ToolOperationResult.outcome.ok` can hold arbitrary tool JSON.
                if (k == "content"
                    && map.get("type").and_then(Value::as_str) == Some("tool_result"))
                    || (k == "ok" && path.contains("run_tool"))
                {
                    continue;
                }
                assert_schema_keys_snake_case(v, &format!("{path}.{k}"));
            }
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                assert_schema_keys_snake_case(item, &format!("{path}[{idx}]"));
            }
        }
        _ => {}
    }
}

#[test]
fn golden_control_targets_roundtrip_flat_and_canonical() {
    let targets = vec![
        ControlTarget::run(
            SessionId::new("sess-golden"),
            ThreadId::new("root"),
            RuntimeIncarnation(0),
            RunId(0),
        ),
        ControlTarget::run(
            SessionId::new("sess-golden"),
            ThreadId::new("root"),
            RuntimeIncarnation(u64::MAX),
            RunId(u64::MAX),
        ),
        serde_json::from_value(json!({
            "kind": "compaction",
            "session_id": "sess-golden",
            "thread_id": "root",
            "runtime_incarnation": "3",
            "operation_id": "9007199254740993"
        }))
        .unwrap(),
        serde_json::from_value(json!({
            "kind": "wait",
            "session_id": "sess-golden",
            "thread_id": "root",
            "runtime_incarnation": "4",
            "command_id": "wait-original",
            "operation_id": "9007199254740993"
        }))
        .unwrap(),
    ];
    let rendered = pretty(&targets);
    check_golden("control_targets.json", &rendered);
    let reparsed: Vec<ControlTarget> = serde_json::from_str(&rendered).unwrap();
    assert_eq!(reparsed, targets);
    assert!(reparsed[0].is_run());
    assert!(!reparsed[2].is_run());
    assert!(!reparsed[3].is_run());
    assert_schema_keys_snake_case(&serde_json::to_value(&targets).unwrap(), "control_targets");
}

#[test]
fn golden_run_abort_origins_are_optional_and_independent_of_reason_text() {
    let payloads = [
        Some(RunAbortOrigin::Command),
        Some(RunAbortOrigin::Finalization),
        None,
    ]
    .map(|abort_origin| RuntimeEventPayload::RunSettled {
        outcome: RunOutcome::Aborted {
            reason: Some("daemon shutdown".into()),
            side_effect_status: SideEffectStatus::None,
        },
        run_facts: None,
        abort_origin,
    });
    let rendered = pretty(&payloads);
    check_golden("run_abort_origins.json", &rendered);
    let decoded: [RuntimeEventPayload; 3] = serde_json::from_str(&rendered).unwrap();
    assert_eq!(decoded, payloads);
    let wire = serde_json::to_value(payloads).unwrap();
    assert_eq!(wire[0]["abort_origin"], "command");
    assert_eq!(wire[1]["abort_origin"], "finalization");
    assert!(wire[2].get("abort_origin").is_none());
}

#[test]
fn golden_commands_roundtrip_and_uniform_snake_case() {
    let expected_json: Value = serde_json::from_str(COMMANDS_GOLDEN).expect("valid fixture");
    let commands: Vec<RuntimeCommand> =
        serde_json::from_str(COMMANDS_GOLDEN).expect("deserialize RuntimeCommand golden");
    assert_eq!(commands.len(), 11);
    for (command, wire) in commands.iter().zip(expected_json.as_array().unwrap()) {
        assert_eq!(command.kind_name(), wire["kind"]);
        assert_eq!(
            command
                .control_target()
                .map(|target| serde_json::to_value(target).unwrap()),
            wire.get("target").cloned(),
            "only Abort, Steer and FollowUp carry control targets"
        );
    }

    let reserialized = serde_json::to_value(&commands).expect("reserialize commands");
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "commands");

    // Verify CommandAck golden as well.
    let ack = CommandAck {
        command_id: CommandId::new("cmd-1"),
        thread_id: ThreadId::new("root"),
    };
    let ack_val = serde_json::to_value(&ack).unwrap();
    assert_eq!(ack_val, json!({"command_id": "cmd-1", "thread_id": "root"}));
    assert_eq!(serde_json::from_value::<CommandAck>(ack_val).unwrap(), ack);
}

#[test]
fn update_session_surface_command_roundtrips_and_omits_none_default_prompt() {
    let fixture: Value = serde_json::from_str(COMMANDS_GOLDEN).unwrap();
    let golden_wire = fixture
        .as_array()
        .unwrap()
        .iter()
        .find(|command| command["kind"] == "update_session_surface")
        .expect("commands golden carries update_session_surface")
        .clone();
    let golden_command: RuntimeCommand = serde_json::from_value(golden_wire.clone()).unwrap();
    assert_eq!(
        golden_command,
        RuntimeCommand::UpdateSessionSurface(UpdateSessionSurfaceCommand {
            command_id: CommandId::new("cmd-surface-1"),
            thread_id: ThreadId::new("root"),
            tools: vec![ToolSpec {
                name: "read_file".to_string(),
                read_only: true,
                sequential: false,
                interrupts_run: false,
                schema_version: Some("1.0".to_string()),
                metadata: BTreeMap::from([("category".to_string(), json!("filesystem"))]),
            }],
            default_system_prompt: Some(SystemPrompt {
                content: "You are a careful coding agent.".to_string(),
                version: 1,
                content_hash: "481ace4539d8c8dd2105d3192f3379cc2a9358a3734268efd34fc639b2a7817b"
                    .to_string(),
            }),
            signature: "31fc104a2d3a38cf00373eaf1bacfbffb6d292396b93f8ba27d63a1885156acd"
                .to_string(),
        })
    );
    assert_eq!(
        serde_json::to_value(&golden_command).unwrap(),
        golden_wire,
        "golden update_session_surface must round-trip losslessly"
    );

    let tools = vec![ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: None,
        metadata: BTreeMap::new(),
    }];
    let command = UpdateSessionSurfaceCommand {
        command_id: CommandId::new("cmd-surface-none"),
        thread_id: ThreadId::new("root"),
        tools: tools.clone(),
        default_system_prompt: None,
        signature: "sig-none".to_string(),
    };
    let wire = serde_json::to_value(&command).unwrap();
    assert!(
        wire.get("default_system_prompt").is_none(),
        "None default_system_prompt must be omitted from the wire"
    );
    assert_eq!(wire["command_id"], "cmd-surface-none");
    assert_eq!(wire["thread_id"], "root");
    assert_eq!(wire["tools"], serde_json::to_value(&tools).unwrap());
    assert_eq!(wire["signature"], "sig-none");
    assert_schema_keys_snake_case(&wire, "update_session_surface_command");
    assert_eq!(
        serde_json::from_value::<UpdateSessionSurfaceCommand>(wire.clone()).unwrap(),
        command
    );

    // Explicit null for the optional field decodes as None, matching missing.
    let mut with_null = wire.clone();
    with_null["default_system_prompt"] = Value::Null;
    assert_eq!(
        serde_json::from_value::<UpdateSessionSurfaceCommand>(with_null).unwrap(),
        command
    );

    // Required fields and strict unknown-field rejection.
    for required in ["command_id", "thread_id", "tools", "signature"] {
        let mut missing = wire.clone();
        missing.as_object_mut().unwrap().remove(required);
        assert!(
            serde_json::from_value::<UpdateSessionSurfaceCommand>(missing).is_err(),
            "missing required field `{required}` must fail"
        );
    }
    let mut unknown = wire.clone();
    unknown["unexpected"] = json!(true);
    assert!(
        serde_json::from_value::<UpdateSessionSurfaceCommand>(unknown).is_err(),
        "unknown command field must be rejected"
    );
    let mut malformed_tools = wire.clone();
    malformed_tools["tools"] = json!("not-an-array");
    assert!(serde_json::from_value::<UpdateSessionSurfaceCommand>(malformed_tools).is_err());

    // The durable event payload carries a JSON number tool_count and round-trips.
    let payload = RuntimeEventPayload::SessionSurfaceUpdated {
        signature: "sig-none".to_string(),
        tool_count: 1,
    };
    let payload_wire = serde_json::to_value(&payload).unwrap();
    assert_eq!(
        payload_wire,
        json!({
            "event_type": "session_surface_updated",
            "signature": "sig-none",
            "tool_count": 1
        })
    );
    assert!(payload_wire["tool_count"].is_u64());
    assert_eq!(
        serde_json::from_value::<RuntimeEventPayload>(payload_wire).unwrap(),
        payload
    );
}

#[test]
fn golden_operations_roundtrip_and_uniform_snake_case() {
    let expected_json: Value = serde_json::from_str(OPERATIONS_GOLDEN).expect("valid fixture");
    let operations: Vec<Operation> =
        serde_json::from_str(OPERATIONS_GOLDEN).expect("deserialize Operation golden");
    assert_eq!(operations.len(), 6);

    let reserialized = serde_json::to_value(&operations).expect("reserialize operations");
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "operations");
}

#[test]
fn golden_operation_results_roundtrip_and_snake_case_ok_err_envelope() {
    let expected_json: Value =
        serde_json::from_str(OPERATION_RESULTS_GOLDEN).expect("valid fixture");
    let results: Vec<OperationResult> =
        serde_json::from_str(OPERATION_RESULTS_GOLDEN).expect("deserialize OperationResult golden");
    assert_eq!(results.len(), 4);

    let reserialized = serde_json::to_value(&results).expect("reserialize operation results");
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "operation_results");

    // Explicitly verify NO PascalCase "Ok"/"Err" leaks exist anywhere in raw JSON text.
    let raw_out = serde_json::to_string(&results).unwrap();
    assert!(
        !raw_out.contains("\"Ok\"") && !raw_out.contains("\"Err\""),
        "OperationResult must serialize Result in snake_case, got: {raw_out}"
    );
}

#[test]
fn golden_messages_blob_ref_provider_metadata_extra_and_unknown_variant_roundtrip_losslessly() {
    let expected_json: Value =
        serde_json::from_str(MESSAGES_AND_TOOLS_GOLDEN).expect("valid fixture");
    let response: ModelResponse = serde_json::from_str(MESSAGES_AND_TOOLS_GOLDEN)
        .expect("deserialize ModelResponse golden with Unknown + BlobRef + metadata/extra");

    // Verify BlobRef fields survived intact.
    assert_eq!(
        response.message.content[1],
        ContentBlock::BlobRef {
            blob: BlobRef {
                id: "blob_screenshot_01".to_string(),
                media_type: "image/png".to_string(),
                byte_size: 4096,
                sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                    .to_string(),
            },
            extra: BTreeMap::from([(
                "alt".to_string(),
                Value::String("terminal screenshot".to_string())
            )]),
        }
    );

    // A thinking block is a block of its own: its text is the block's, and what the provider
    // wants back with it (a signature, a budget) stays in `extra`, nulls included.
    assert_eq!(
        response.message.content[4],
        ContentBlock::Thinking {
            thinking: "Let me verify the dependency closure.".to_string(),
            extra: BTreeMap::from([
                (
                    "signature".to_string(),
                    Value::String("sig_opaque_xyz".to_string())
                ),
                ("budget".to_string(), Value::Null),
            ]),
        }
    );

    // Verify an unrecognized provider block is still captured losslessly as Unknown.
    match &response.message.content[6] {
        ContentBlock::Unknown { raw } => {
            assert_eq!(
                raw,
                &json!({"type": "redacted_thinking", "data": "opaque_encrypted_blob"})
            );
        }
        other => panic!("expected ContentBlock::Unknown, got {other:?}"),
    }

    // Verify explicit `{"type": "unknown", "raw": ...}` also preserved losslessly.
    match &response.message.content[5] {
        ContentBlock::Unknown { raw } => {
            assert_eq!(raw, &json!({"opaque_without_type": [1, "two", null]}));
        }
        other => panic!("expected ContentBlock::Unknown, got {other:?}"),
    }

    // Verify provider_metadata and opaque extra preserve explicit null values.
    assert_eq!(
        response.message.provider_metadata.get("future_vendor_flag"),
        Some(&Value::Null)
    );
    assert_eq!(
        response.provider_metadata.get("vendor_null"),
        Some(&Value::Null)
    );
    assert_eq!(response.extra.get("null_marker"), Some(&Value::Null));

    // Exact lossless round-trip back to JSON (the thinking block and the unrecognized one too).
    let reserialized = serde_json::to_value(&response).expect("reserialize ModelResponse");
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "messages_and_tools");

    // Verify JCS canonicalization succeeds identically across round-trip.
    let reparsed: ModelResponse = serde_json::from_value(reserialized).unwrap();
    assert_eq!(
        jcs_canonicalize(&response).unwrap(),
        jcs_canonicalize(&reparsed).unwrap()
    );

    // Edge case: ContentBlock::Unknown whose raw object happens to collide with a known tag ("text")
    // MUST still round-trip safely via `{"type": "unknown", "raw": ...}` without corrupting into Text.
    let colliding = ContentBlock::Unknown {
        raw: json!({"type": "text", "not_a_text_block": 123}),
    };
    let colliding_val = serde_json::to_value(&colliding).unwrap();
    assert_eq!(colliding_val["type"], "unknown");
    let colliding_rt: ContentBlock = serde_json::from_value(colliding_val).unwrap();
    assert_eq!(colliding_rt, colliding);

    // `"thinking"` now names a known block, so an `Unknown` whose raw object carries that tag
    // is written wrapped too, exactly as one that collides with `"text"`.
    let mistagged = ContentBlock::Unknown {
        raw: json!({"type": "thinking", "budget": null}),
    };
    let mistagged_val = serde_json::to_value(&mistagged).unwrap();
    assert_eq!(mistagged_val["type"], "unknown");
    let mistagged_rt: ContentBlock = serde_json::from_value(mistagged_val).unwrap();
    assert_eq!(mistagged_rt, mistagged);

    // A `thinking` object without its text is not a Thinking block.
    assert!(serde_json::from_value::<ContentBlock>(json!({"type": "thinking"})).is_err());
}

#[derive(Deserialize)]
struct EventsAndErrorsFixture {
    events: Vec<RuntimeEvent>,
    run_outcomes: Vec<RunOutcome>,
    core_errors: Vec<CoreError>,
}

#[test]
fn golden_events_outcomes_and_core_errors_roundtrip_and_code_matches_wire_tag() {
    let expected_json: Value =
        serde_json::from_str(EVENTS_AND_ERRORS_GOLDEN).expect("valid fixture");
    let parsed: EventsAndErrorsFixture =
        serde_json::from_str(EVENTS_AND_ERRORS_GOLDEN).expect("deserialize events & errors");

    assert_eq!(parsed.events.len(), 11);
    assert_eq!(parsed.run_outcomes.len(), 5);
    assert_eq!(parsed.core_errors.len(), 30);

    // Every CoreError variant's serialized JSON `"code"` MUST match `CoreError::code()` 1-to-1.
    for err in &parsed.core_errors {
        let val = serde_json::to_value(err).expect("serialize CoreError");
        assert_eq!(
            val["code"].as_str(),
            Some(err.code()),
            "CoreError wire tag drifted from code() for {err:?}"
        );
        assert_schema_keys_snake_case(&val, "core_error");
    }

    let reserialized = json!({
        "events": parsed.events,
        "run_outcomes": parsed.run_outcomes,
        "core_errors": parsed.core_errors,
    });
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "events_and_errors");
}

#[test]
fn continue_run_and_run_started_link_use_canonical_decimal_strings() {
    let commands: Vec<Value> = serde_json::from_str(COMMANDS_GOLDEN).unwrap();
    let base = commands
        .iter()
        .find(|cmd| cmd["kind"] == "continue_run")
        .unwrap();
    let started = json!({"event_type": "run_started", "prompt_entry_id": 4});
    for id in [0, 9_007_199_254_740_993, u64::MAX] {
        let mut wire = base.clone();
        wire["predecessor_run_id"] = json!(id.to_string());
        let command: RuntimeCommand = serde_json::from_value(wire.clone()).unwrap();
        assert!(
            matches!(command, RuntimeCommand::ContinueRun(ContinueRunCommand { predecessor_run_id: RunId(value), .. }) if value == id)
        );
        assert_eq!(serde_json::to_value(command).unwrap(), wire);

        let mut event = started.clone();
        event["continued_from"] = json!(id.to_string());
        let payload: RuntimeEventPayload = serde_json::from_value(event.clone()).unwrap();
        assert_eq!(
            payload,
            RuntimeEventPayload::RunStarted {
                prompt_entry_id: EntryId(4),
                continued_from: Some(RunId(id)),
            }
        );
        assert_eq!(serde_json::to_value(payload).unwrap(), event);
    }
    for invalid in [
        json!(1),
        json!(9007199254740993_u64),
        json!(null),
        json!(""),
        json!("01"),
        json!("+1"),
        json!(" 1"),
        json!("1 "),
        json!("-1"),
        json!("18446744073709551616"),
    ] {
        let mut bad = base.clone();
        bad["predecessor_run_id"] = invalid.clone();
        assert!(serde_json::from_value::<RuntimeCommand>(bad).is_err());
        let mut event = started.clone();
        event["continued_from"] = invalid;
        assert!(serde_json::from_value::<RuntimeEventPayload>(event).is_err());
    }
    for required in ["command_id", "thread_id", "predecessor_run_id", "text"] {
        let mut missing = base.clone();
        missing.as_object_mut().unwrap().remove(required);
        assert!(serde_json::from_value::<RuntimeCommand>(missing).is_err());
    }
    let mut unknown = base.clone();
    unknown["content"] = json!([]);
    assert!(serde_json::from_value::<RuntimeCommand>(unknown).is_err());
    let legacy: RuntimeEventPayload = serde_json::from_value(started.clone()).unwrap();
    assert!(matches!(
        legacy,
        RuntimeEventPayload::RunStarted {
            continued_from: None,
            ..
        }
    ));
    assert_eq!(serde_json::to_value(legacy).unwrap(), started);
}

#[test]
fn missing_null_and_default_semantics_are_distinguished_across_core_types() {
    // 1. Option<T> fields: missing == null == None (omitted on serialize),
    //    while explicit 0 / "" are Some(0) / Some("") and preserved on serialize!
    let cfg_missing: RuntimeConfig = serde_json::from_value(json!({
        "session_id": "s1",
        "max_active_main_runs": 4,
        "max_active_sub_runs": 2
    }))
    .expect("missing optional/default fields succeed");
    assert_eq!(cfg_missing.default_system_prompt, None);
    assert_eq!(cfg_missing.run_timeout_ms, None);
    assert_eq!(cfg_missing.model_timeout_ms, None);
    assert_eq!(cfg_missing.model_retry_policy, ModelRetryPolicy::default());
    assert_eq!(
        cfg_missing.tool_authorization_mode,
        ToolAuthorizationMode::Always
    );
    assert!(cfg_missing.tools.is_empty());

    let cfg_null_opt: RuntimeConfig = serde_json::from_value(json!({
        "session_id": "s1",
        "default_system_prompt": null,
        "run_timeout_ms": null,
        "model_timeout_ms": null,
        "max_active_main_runs": 4,
        "max_active_sub_runs": 2
    }))
    .expect("explicit null for Option<T> deserializes as None");
    assert_eq!(cfg_null_opt, cfg_missing);
    let serialized_cfg = serde_json::to_value(&cfg_null_opt).unwrap();
    assert!(serialized_cfg.get("run_timeout_ms").is_none());
    assert!(serialized_cfg.get("tools").is_none());
    assert_eq!(serialized_cfg["tool_authorization_mode"], "always");

    // Explicit 0 for Option<u64> MUST remain Some(0), distinct from missing/null!
    let cfg_zero_opt: RuntimeConfig = serde_json::from_value(json!({
        "session_id": "s1",
        "run_timeout_ms": 0,
        "model_timeout_ms": 0,
        "max_active_main_runs": 4,
        "max_active_sub_runs": 2
    }))
    .expect("explicit 0 deserializes as Some(0)");
    assert_eq!(cfg_zero_opt.run_timeout_ms, Some(0));
    assert_eq!(cfg_zero_opt.model_timeout_ms, Some(0));
    assert_eq!(
        serde_json::to_value(&cfg_zero_opt).unwrap()["run_timeout_ms"],
        0
    );

    // Explicit "" for Option<String> MUST remain Some(""), distinct from missing/null!
    let abort_target = json!({
        "kind": "run",
        "session_id": "sess-1",
        "thread_id": "root",
        "runtime_incarnation": "1",
        "run_id": "1"
    });
    let abort_missing: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root",
        "target": abort_target
    }))
    .unwrap();
    let abort_null: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root",
        "target": abort_target,
        "reason": null
    }))
    .unwrap();
    let abort_empty: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root",
        "target": abort_target,
        "reason": ""
    }))
    .unwrap();
    assert_eq!(abort_missing.reason, None);
    assert_eq!(abort_null.reason, None);
    assert_eq!(abort_empty.reason, Some(String::new()));
    assert_eq!(serde_json::to_value(&abort_empty).unwrap()["reason"], "");

    // 2. Non-Option defaulted fields MUST reject explicit `null` (not silently coerce to default).
    for null_field in ["model_retry_policy", "tool_authorization_mode", "tools"] {
        let mut obj = json!({
            "session_id": "s1",
            "max_active_main_runs": 4,
            "max_active_sub_runs": 2
        });
        obj[null_field] = Value::Null;
        assert!(
            serde_json::from_value::<RuntimeConfig>(obj).is_err(),
            "explicit null for non-Option defaulted field `{null_field}` must fail"
        );
    }

    // Explicit null for CanonicalMessage.extra / provider_metadata must fail,
    // whereas missing or `{}` produces an empty map omitted on serialization.
    assert!(
        serde_json::from_value::<CanonicalMessage>(json!({
            "role": "user",
            "content": [],
            "extra": null
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<CanonicalMessage>(json!({
            "role": "user",
            "content": [],
            "provider_metadata": null
        }))
        .is_err()
    );
    let msg_empty_maps: CanonicalMessage = serde_json::from_value(json!({
        "role": "user",
        "content": [],
        "extra": {},
        "provider_metadata": {}
    }))
    .unwrap();
    let msg_val = serde_json::to_value(&msg_empty_maps).unwrap();
    assert!(msg_val.get("extra").is_none());
    assert!(msg_val.get("provider_metadata").is_none());

    // 3. Required fields MUST NOT silently default when missing; Value fields distinguish null vs {} vs missing.
    assert!(
        serde_json::from_value::<ModelOperationResult>(json!({
            "outcome": { "ok": { "message": { "role": "assistant", "content": [] } } }
        }))
        .is_err(),
        "missing required emitted_partial_output must fail"
    );
    assert!(
        serde_json::from_value::<ToolCall>(json!({
            "call_id": "c1",
            "name": "bash"
        }))
        .is_err(),
        "missing required ToolCall.arguments must fail"
    );
    let tc_null: ToolCall = serde_json::from_value(json!({
        "call_id": "c1",
        "name": "bash",
        "arguments": null
    }))
    .unwrap();
    let tc_obj: ToolCall = serde_json::from_value(json!({
        "call_id": "c1",
        "name": "bash",
        "arguments": {}
    }))
    .unwrap();
    assert_eq!(tc_null.arguments, Value::Null);
    assert_eq!(tc_obj.arguments, json!({}));
    assert_ne!(tc_null, tc_obj);

    // 4. Malformed known ContentBlock variants and untagged objects MUST error, not degrade to Unknown.
    for malformed in [
        json!({"type": "text"}),
        json!({"type": "text", "text": null}),
        json!({"type": "text", "text": "ok", "extra": null}),
        json!({"type": "tool_use", "call_id": "c1", "name": "x"}),
        json!({"type": "tool_result", "call_id": "c1", "content": "ok"}),
        json!({"type": "blob_ref", "blob": {"id": "b1"}}),
        json!({"no_type_tag": true}),
    ] {
        assert!(
            serde_json::from_value::<ContentBlock>(malformed.clone()).is_err(),
            "malformed ContentBlock {malformed} must fail rather than silently becoming Unknown"
        );
    }

    // 5. TokenUsage Option<u64> distinguishes None vs Some(0).
    let usage_missing: TokenUsage = serde_json::from_value(json!({
        "input_tokens": 10,
        "output_tokens": 5
    }))
    .unwrap();
    let usage_zero: TokenUsage = serde_json::from_value(json!({
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_tokens": 0,
        "cache_write_tokens": null
    }))
    .unwrap();
    assert_eq!(usage_missing.cache_read_tokens, None);
    assert_eq!(usage_zero.cache_read_tokens, Some(0));
    assert_eq!(usage_zero.cache_write_tokens, None);
    assert_eq!(
        serde_json::to_value(&usage_zero).unwrap()["cache_read_tokens"],
        0
    );
    assert!(
        serde_json::to_value(&usage_zero)
            .unwrap()
            .get("cache_write_tokens")
            .is_none()
    );
}

#[test]
fn all_remaining_public_enums_specs_and_views_serialize_uniformly_in_snake_case() {
    let enum_samples = json!({
        "tool_authorization_modes": [ToolAuthorizationMode::Always, ToolAuthorizationMode::SkipInTests],
        "thread_statuses": [
            ThreadStatus::Idle,
            ThreadStatus::Running,
            ThreadStatus::WaitingApproval,
            ThreadStatus::WaitingAgents,
            ThreadStatus::WaitingInput,
            ThreadStatus::Compacting,
            ThreadStatus::Closed,
            ThreadStatus::Errored,
        ],
        "run_phases": [
            RunPhase::AwaitModel,
            RunPhase::AwaitAuthorize,
            RunPhase::AwaitTools,
            RunPhase::AwaitingSlot,
            RunPhase::RetryWait,
        ],
        "durability_classes": [
            DurabilityClass::Durable,
            DurabilityClass::Transient,
            DurabilityClass::Diagnostic,
        ],
        "restore_policies": [
            RecoveryPolicy::PreserveValidApprovals,
            RecoveryPolicy::ExpireApprovals,
        ],
        "message_roles": [
            MessageRole::System,
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
        ],
        "ignored_reasons": [
            IgnoredResultReason::StaleIncarnation,
            IgnoredResultReason::Late,
            IgnoredResultReason::Duplicate,
        ],
        "side_effect_statuses": [
            SideEffectStatus::None,
            SideEffectStatus::Unknown,
            SideEffectStatus::Committed,
        ],
        "model_failure_kinds": [
            ModelFailureKind::RateLimited,
            ModelFailureKind::Transient,
            ModelFailureKind::Timeout,
            ModelFailureKind::ContextOverflow,
            ModelFailureKind::Authentication,
            ModelFailureKind::InvalidRequest,
            ModelFailureKind::ContentPolicy,
            ModelFailureKind::WorkerPanic,
            ModelFailureKind::Fatal,
        ],
        "tool_failure_kinds": [
            ToolFailureKind::ExecutionFailed,
            ToolFailureKind::Timeout,
            ToolFailureKind::Denied,
            ToolFailureKind::UnknownTool,
            ToolFailureKind::MalformedArguments,
            ToolFailureKind::WorkerPanic,
        ],
        "operation_kinds": [
            OperationKind::RunModel,
            OperationKind::AuthorizeTool,
            OperationKind::RequestApproval,
            OperationKind::RunTool,
            OperationKind::CompactContext,
            OperationKind::Cancel,
        ],
        "operation_error_kinds": [
            OperationErrorKind::Model { failure_kind: ModelFailureKind::Timeout },
            OperationErrorKind::Tool { failure_kind: ToolFailureKind::UnknownTool },
            OperationErrorKind::CompactionFailed,
            OperationErrorKind::WorkerPanic,
            OperationErrorKind::Cancelled,
            OperationErrorKind::Timeout,
        ],
    });

    assert_schema_keys_snake_case(&enum_samples, "enums");

    // Verify every serialized enum string value is itself snake_case.
    for (group, arr) in enum_samples.as_object().unwrap() {
        for item in arr.as_array().unwrap() {
            if let Some(s) = item.as_str() {
                assert!(
                    is_snake_case_identifier(s),
                    "enum value `{s}` in `{group}` is not snake_case"
                );
            }
        }
    }

    // Verify specs, views, and StepOutput round-trip cleanly in snake_case.
    let attach_spec = AttachThreadSpec::new(ThreadId::new("root"));
    let entry = TranscriptEntry {
        entry_id: EntryId(1),
        parent_entry_id: None,
        logical_time: LogicalTime::from_millis(10),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::SystemPrompt {
            system_prompt: SystemPrompt::new("hello"),
        },
    };
    let view = ThreadView {
        thread_id: ThreadId::new("root"),
        parent_thread_id: None,
        forked_from: None,
        depth: 0,
        created_at: LogicalTime::from_millis(10),
        status: ThreadStatus::Idle,
        run_phase: None,
        active_run_id: None,
        active_step_id: None,
        system_prompt: Some(SystemPrompt::new("hello")),
        active_from_entry_id: None,
        leaf_id: Some(EntryId(1)),
        entry_count: 1,
        transcript: vec![entry.clone()],
        pending_approvals: Vec::new(),
        active_wait: None,
        pending_child_notices: Vec::new(),
        last_run_outcome: None,
        last_run_facts: None,
        active_run_facts: None,
        suspended_run_facts: None,
    };
    let graph = GraphView {
        session_id: SessionId::new("sess-1"),
        runtime_incarnation: RuntimeIncarnation(1),
        last_logical_time: LogicalTime::from_millis(10),
        threads: vec![ThreadSummary {
            thread_id: ThreadId::new("root/child-1"),
            parent_thread_id: Some(ThreadId::new("root")),
            forked_from: Some((ThreadId::new("root"), EntryId(1))),
            depth: 1,
            child_thread_ids: Vec::new(),
            status: ThreadStatus::Idle,
            active_run_id: None,
            latest_run_id: None,
            has_pending_work: false,
            control_target: None,
            leaf_id: Some(EntryId(1)),
            system_prompt_version: Some(1),
            last_run_facts: None,
            active_run_facts: None,
            suspended_run_facts: None,
        }],
        active_main_runs: 0,
        active_sub_runs: 0,
    };
    let step_output = StepOutput {
        state_changed: true,
        command_outcomes: vec![
            CommandOutcome::Admitted {
                command_id: CommandId::new("cmd-1"),
                thread_id: ThreadId::new("root"),
            },
            CommandOutcome::Rejected {
                command_id: CommandId::new("cmd-2"),
                error: CoreError::ThreadBusy {
                    thread_id: ThreadId::new("root"),
                    status: ThreadStatus::Running,
                },
            },
        ],
        new_threads: vec![ThreadHeader {
            thread_id: ThreadId::new("root/child-1"),
            parent_thread_id: Some(ThreadId::new("root")),
            forked_from: None,
            depth: 1,
            created_at: LogicalTime::from_millis(10),
        }],
        new_entries: vec![ThreadEntryDelta {
            thread_id: ThreadId::new("root/child-1"),
            entry,
        }],
        operations: Vec::new(),
        events: Vec::new(),
        call_facts: Vec::new(),
        run_fact_updates: Vec::new(),
        next_wakeup: Some(LogicalTime::from_millis(500)),
    };
    let op_err = OperationError::timeout("timed out", SideEffectStatus::None);
    let tool_spec = ToolSpec {
        name: "read".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    };
    let snapshot: CoreCheckpoint = serde_json::from_value(json!({
        "schema_version": SCHEMA_VERSION,
        "session_id": "sess-1",
        "runtime_incarnation": 1,
        "last_logical_time": 10,
        "counters": {
            "next_operation_id": 1,
            "next_run_id": 1,
            "next_step_id": 1,
            "next_entry_id": 2,
            "next_thread_seq": 1
        },
        "known_thread_ids": ["root"],
        "threads": [{
            "thread_id": "root",
            "depth": 0,
            "created_at": 0,
            "status": "idle",
            "leaf_id": 1
        }]
    }))
    .unwrap();

    let bundle = json!({
        "attach_spec": attach_spec,
        "thread_view": view,
        "graph_view": graph,
        "step_output": step_output,
        "operation_error": op_err,
        "tool_spec": tool_spec,
        "checkpoint": snapshot,
    });
    assert_schema_keys_snake_case(&bundle, "bundle");

    // Round-trip checks
    assert_eq!(
        serde_json::from_value::<AttachThreadSpec>(bundle["attach_spec"].clone()).unwrap(),
        attach_spec
    );
    assert_eq!(
        serde_json::from_value::<ThreadView>(bundle["thread_view"].clone()).unwrap(),
        view
    );
    assert_eq!(
        serde_json::from_value::<GraphView>(bundle["graph_view"].clone()).unwrap(),
        graph
    );
    assert_eq!(
        serde_json::from_value::<StepOutput>(bundle["step_output"].clone()).unwrap(),
        step_output
    );
    assert_eq!(
        serde_json::from_value::<OperationError>(bundle["operation_error"].clone()).unwrap(),
        op_err
    );
    assert_eq!(
        serde_json::from_value::<ToolSpec>(bundle["tool_spec"].clone()).unwrap(),
        tool_spec
    );
    assert_eq!(
        serde_json::from_value::<CoreCheckpoint>(bundle["checkpoint"].clone()).unwrap(),
        snapshot
    );
}

#[test]
fn authorize_tool_results_decisions_and_tool_events_roundtrip_uniformly_in_snake_case() {
    let allow = ToolAuthorizationDecision::allow(json!({"b": 2, "a": 1}))
        .expect("allow decision")
        .with_target_scope("workspace:/repo")
        .with_policy_version("pol-v1")
        .with_metadata("rule", json!("allow_read"));
    let deny = ToolAuthorizationDecision::deny("blocked by hook")
        .with_code("hook_denied")
        .with_policy_version("pol-v1");
    let require_approval =
        ToolAuthorizationDecision::require_approval(json!({"cmd": "rm"}), "pol-v1")
            .expect("require_approval decision")
            .with_target_scope("shell:/repo")
            .with_approval_timeout_ms(30_000);

    let results = vec![
        OperationResult::authorize_tool_ok(
            RuntimeIncarnation(1),
            OperationId(10),
            ThreadId::new("root"),
            RunId(1),
            StepId(1),
            ToolCallId::new("c1"),
            allow,
        ),
        OperationResult::authorize_tool_ok(
            RuntimeIncarnation(1),
            OperationId(11),
            ThreadId::new("root"),
            RunId(1),
            StepId(1),
            ToolCallId::new("c2"),
            deny,
        ),
        OperationResult::authorize_tool_ok(
            RuntimeIncarnation(1),
            OperationId(12),
            ThreadId::new("root"),
            RunId(1),
            StepId(1),
            ToolCallId::new("c3"),
            require_approval,
        ),
        OperationResult::authorize_tool_err(
            RuntimeIncarnation(1),
            OperationId(13),
            ThreadId::new("root"),
            RunId(1),
            StepId(1),
            ToolCallId::new("c4"),
            OperationError::worker_panic(
                OperationKind::AuthorizeTool,
                "authorizer panicked",
                SideEffectStatus::None,
            ),
        ),
    ];

    let raw = serde_json::to_string(&results).expect("serialize authorize results");
    assert!(
        !raw.contains("\"Ok\"") && !raw.contains("\"Err\""),
        "AuthorizeTool OperationResult must serialize Result in snake_case, got: {raw}"
    );
    let val = serde_json::to_value(&results).expect("to_value");
    assert_schema_keys_snake_case(&val, "authorize_tool_results");
    let roundtrip: Vec<OperationResult> = serde_json::from_value(val).expect("roundtrip");
    assert_eq!(roundtrip, results);

    // Explicit check on AuthorizeToolOperationResult standalone as well.
    let standalone = AuthorizeToolOperationResult {
        outcome: Err(OperationError::tool(
            ToolFailureKind::Denied,
            "policy denied",
            SideEffectStatus::None,
        )),
    };
    let standalone_val = serde_json::to_value(&standalone).unwrap();
    assert_schema_keys_snake_case(&standalone_val, "authorize_tool_op_result");
    assert_eq!(
        serde_json::from_value::<AuthorizeToolOperationResult>(standalone_val).unwrap(),
        standalone
    );

    // Verify new RuntimeEventPayload tool variants and ToolAuthorizationOutcome enum.
    let tool_events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(200),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ToolAuthorizationResolved {
                call_index: 0,
                call_id: ToolCallId::new("c1"),
                tool_name: "read_file".to_string(),
                decision: ToolAuthorizationOutcome::Allowed,
                args_hash: Some(
                    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
                ),
                reason: None,
                call_ref: None,
                op_ref: None,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(210),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                call_id: ToolCallId::new("c1"),
                tool_name: "read_file".to_string(),
                is_error: false,
                side_effect_status: SideEffectStatus::None,
                error_code: None,
                call_ref: None,
                op_ref: None,
            },
        },
    ];
    let ev_val = serde_json::to_value(&tool_events).unwrap();
    assert_schema_keys_snake_case(&ev_val, "tool_events");
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(ev_val).unwrap(),
        tool_events
    );

    for outcome in [
        ToolAuthorizationOutcome::Allowed,
        ToolAuthorizationOutcome::Denied,
        ToolAuthorizationOutcome::ApprovalRequired,
        ToolAuthorizationOutcome::Failed,
    ] {
        let s = serde_json::to_value(outcome).unwrap();
        assert!(is_snake_case_identifier(s.as_str().unwrap()));
    }
}

#[test]
fn approval_events_views_policies_and_strict_resolve_command_roundtrip_snake_case() {
    let approval_events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(300),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ApprovalRequested {
                operation_id: OperationId(5),
                call_index: 0,
                call_id: ToolCallId::new("call_1"),
                tool_name: "shell".to_string(),
                canonical_arguments: json!({"cmd": "cargo test"}),
                args_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .to_string(),
                schema_version: Some("1.0".to_string()),
                target_scope: Some("workspace:/repo".to_string()),
                policy_version: "pol-v1".to_string(),
                approval_deadline: LogicalTime::from_millis(60_300),
                metadata: BTreeMap::from([("risk".to_string(), json!("medium"))]),
                call_ref: None,
                op_ref: None,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(350),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-approve")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ApprovalResolved {
                operation_id: OperationId(5),
                call_index: 0,
                call_id: ToolCallId::new("call_1"),
                tool_name: "shell".to_string(),
                outcome: ApprovalResolutionOutcome::Approved,
                reason: Some("looks safe".to_string()),
                call_ref: None,
                op_ref: None,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(60_300),
            durability: DurabilityClass::Diagnostic,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-late")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ApprovalResolutionRejected {
                operation_id: OperationId(5),
                call_id: ToolCallId::new("call_1"),
                reason: "approval already expired".to_string(),
            },
        },
    ];
    let ev_val = serde_json::to_value(&approval_events).unwrap();
    assert_schema_keys_snake_case(&ev_val, "approval_events");
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(ev_val).unwrap(),
        approval_events
    );

    let pending_view = PendingApprovalView {
        thread_id: ThreadId::new("root"),
        runtime_incarnation: RuntimeIncarnation(1),
        operation_id: OperationId(5),
        run_id: RunId(1),
        step_id: StepId(1),
        call_index: 0,
        call_id: ToolCallId::new("call_1"),
        tool_name: "shell".to_string(),
        canonical_arguments: json!({"cmd": "cargo test"}),
        args_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        schema_version: Some("1.0".to_string()),
        target_scope: Some("workspace:/repo".to_string()),
        policy_version: "pol-v1".to_string(),
        approval_deadline: LogicalTime::from_millis(60_300),
        metadata: BTreeMap::new(),
        call_ref: None,
        op_ref: None,
    };
    let pv_val = serde_json::to_value(&pending_view).unwrap();
    assert_schema_keys_snake_case(&pv_val, "pending_approval_view");
    assert_eq!(
        serde_json::from_value::<PendingApprovalView>(pv_val).unwrap(),
        pending_view
    );

    for action in [
        ApprovalRejectionAction::ReturnToModel,
        ApprovalRejectionAction::AbortRun,
    ] {
        let val = serde_json::to_value(action).unwrap();
        assert!(is_snake_case_identifier(val.as_str().unwrap()));
        assert_eq!(
            serde_json::from_value::<ApprovalRejectionAction>(val).unwrap(),
            action
        );
    }

    for outcome in [
        ApprovalResolutionOutcome::Approved,
        ApprovalResolutionOutcome::Denied,
        ApprovalResolutionOutcome::Expired,
        ApprovalResolutionOutcome::Aborted,
        ApprovalResolutionOutcome::Steered,
    ] {
        let val = serde_json::to_value(outcome).unwrap();
        assert!(is_snake_case_identifier(val.as_str().unwrap()));
        assert_eq!(
            serde_json::from_value::<ApprovalResolutionOutcome>(val).unwrap(),
            outcome
        );
    }

    let decision_abort = ToolAuthorizationDecision::require_approval(json!({"x": 1}), "pol-v1")
        .unwrap()
        .with_on_reject(ApprovalRejectionAction::AbortRun);
    let dec_val = serde_json::to_value(&decision_abort).unwrap();
    assert_eq!(dec_val["on_reject"], "abort_run");
    assert_eq!(
        serde_json::from_value::<ToolAuthorizationDecision>(dec_val).unwrap(),
        decision_abort
    );

    // ResolveApprovalCommand MUST reject unknown argument fields (anti-rewrite guard).
    assert!(
        serde_json::from_value::<ResolveApprovalCommand>(json!({
            "command_id": "c1",
            "thread_id": "root",
            "runtime_incarnation": 1,
            "operation_id": 5,
            "call_id": "call_1",
            "args_hash": "abcd",
            "policy_version": "pol-v1",
            "decision": "approve",
            "arguments": {"cmd": "evil"}
        }))
        .is_err()
    );
}

#[test]
fn thread_lifecycle_events_roundtrip_in_snake_case() {
    let events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(210),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root/child-1"),
            command_id: Some(CommandId::new("cmd-spawn")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::ThreadSpawned {
                parent_thread_id: ThreadId::new("root"),
                child_thread_id: ThreadId::new("root/child-1"),
                mode: SpawnMode::Fork,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(220),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-close")),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::ThreadClosed,
        },
    ];
    let ev_val = serde_json::to_value(&events).unwrap();
    assert_schema_keys_snake_case(&ev_val, "lifecycle_events");
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(ev_val).unwrap(),
        events
    );
}

#[test]
fn steer_and_followup_events_roundtrip_in_snake_case_and_next_run_is_rejected() {
    let mid_run_events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(400),
            durability: DurabilityClass::Transient,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-steer-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::SteerQueued,
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(410),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-steer-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(2)),
            payload: RuntimeEventPayload::SteerApplied {
                entry_id: EntryId(7),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(420),
            durability: DurabilityClass::Transient,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-fu-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(2)),
            payload: RuntimeEventPayload::FollowUpQueued,
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(430),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-fu-1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(3)),
            payload: RuntimeEventPayload::FollowUpApplied {
                entry_id: EntryId(9),
            },
        },
    ];
    let val = serde_json::to_value(&mid_run_events).expect("serialize mid-run events");
    assert_schema_keys_snake_case(&val, "mid_run_events");
    assert_eq!(val[0]["payload"]["event_type"], "steer_queued");
    assert_eq!(val[1]["payload"]["event_type"], "steer_applied");
    assert_eq!(val[2]["payload"]["event_type"], "follow_up_queued");
    assert_eq!(val[3]["payload"]["event_type"], "follow_up_applied");
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(val).expect("roundtrip mid-run events"),
        mid_run_events
    );

    // NextRun command mode must never exist in RuntimeCommand wire schema.
    assert!(
        serde_json::from_value::<RuntimeCommand>(json!({
            "kind": "next_run",
            "command_id": "cmd-forbidden",
            "thread_id": "root",
            "content": [{"type": "text", "text": "forbidden"}]
        }))
        .is_err()
    );
}

#[test]
fn collab_types_results_events_and_args_roundtrip_uniformly_in_snake_case() {
    let spawn_args = SpawnAgentArgs {
        mode: SpawnMode::Fork,
        task: Some("analyze module".to_string()),
        system_prompt: Some("Be focused.".to_string()),
        suppress_parent_notify: Some(false),
    };
    let wait_args = WaitAgentsArgs {
        targets: vec![ThreadId::new("root/child-2"), ThreadId::new("root/child-1")],
        mode: WaitMode::Any,
        timeout_ms: Some(10_000),
    };
    let wait_result = WaitResult {
        mode: WaitMode::All,
        status: WaitOutcomeStatus::Completed,
        timed_out: false,
        targets: vec![ThreadId::new("root/child-1")],
        completed_targets: vec![ThreadId::new("root/child-1")],
        snapshots: vec![WaitTargetSnapshot {
            thread_id: ThreadId::new("root/child-1"),
            status: ThreadStatus::Idle,
            ready: true,
            last_run_outcome: Some(RunOutcome::Settled {
                final_entry_id: Some(EntryId(5)),
            }),
            final_text: Some("completed".to_string()),
            leaf_id: Some(EntryId(5)),
        }],
    };
    let wait_view = WaitView {
        call_id: Some(ToolCallId::new("call_wait_1")),
        operation_id: None,
        mode: WaitMode::All,
        targets: vec![ThreadId::new("root/child-1")],
        deadline: Some(LogicalTime::from_millis(5_000)),
    };
    let standalone_wait_view = WaitView {
        call_id: None,
        operation_id: Some(OperationId(42)),
        mode: WaitMode::Any,
        targets: vec![ThreadId::new("root/child-2")],
        deadline: None,
    };
    let child_notice = ChildNotice {
        child_thread_id: ThreadId::new("root/child-1"),
        child_status: ThreadStatus::Idle,
        run_id: Some(RunId(2)),
        outcome: Some(RunOutcome::Settled {
            final_entry_id: Some(EntryId(5)),
        }),
        final_text: Some("done".to_string()),
        completed_at: LogicalTime::from_millis(4_500),
    };
    let collab_events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(100),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root/child-1"),
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::ThreadSpawned {
                parent_thread_id: ThreadId::new("root"),
                child_thread_id: ThreadId::new("root/child-1"),
                mode: SpawnMode::Fork,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(110),
            durability: DurabilityClass::Transient,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("p1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::WaitStarted {
                call_id: Some(ToolCallId::new("call_wait_1")),
                mode: WaitMode::All,
                targets: vec![ThreadId::new("root/child-1")],
                deadline: Some(LogicalTime::from_millis(5_110)),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(200),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("p1")),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            payload: RuntimeEventPayload::WaitCompleted {
                call_id: Some(ToolCallId::new("call_wait_1")),
                result: wait_result.clone(),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(300),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::SubagentCompleted {
                child_thread_id: ThreadId::new("root/child-1"),
                child_status: ThreadStatus::Idle,
                child_run_id: Some(RunId(2)),
                outcome: Some(RunOutcome::Settled {
                    final_entry_id: Some(EntryId(5)),
                }),
                final_text: Some("done".to_string()),
            },
        },
    ];

    let bundle = json!({
        "spawn_args": spawn_args,
        "wait_args": wait_args,
        "wait_result": wait_result,
        "wait_view": wait_view,
        "standalone_wait_view": standalone_wait_view,
        "child_notice": child_notice,
        "collab_events": collab_events,
    });
    assert_schema_keys_snake_case(&bundle, "collab_bundle");
    assert_eq!(
        serde_json::from_value::<SpawnAgentArgs>(bundle["spawn_args"].clone()).unwrap(),
        spawn_args
    );
    assert_eq!(
        serde_json::from_value::<WaitAgentsArgs>(bundle["wait_args"].clone()).unwrap(),
        wait_args
    );
    assert_eq!(
        serde_json::from_value::<WaitResult>(bundle["wait_result"].clone()).unwrap(),
        wait_result
    );
    assert_eq!(
        serde_json::from_value::<WaitView>(bundle["wait_view"].clone()).unwrap(),
        wait_view
    );
    assert_eq!(
        serde_json::from_value::<WaitView>(bundle["standalone_wait_view"].clone()).unwrap(),
        standalone_wait_view
    );
    assert_eq!(
        serde_json::from_value::<ChildNotice>(bundle["child_notice"].clone()).unwrap(),
        child_notice
    );
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(bundle["collab_events"].clone()).unwrap(),
        collab_events
    );
}

#[test]
fn compaction_types_results_barrier_and_events_roundtrip_uniformly_in_snake_case() {
    let policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(true)
        .with_auto_compact_threshold_tokens(40_000)
        .with_keep_recent_messages(4)
        .with_compaction_timeout_ms(30_000);
    let opaque_summary = CompactionSummary::from_messages(vec![CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Unknown {
            raw: json!({
                "type": "compaction",
                "encrypted_content": "opaque_blob_payload_123"
            }),
        }],
        provider_metadata: BTreeMap::from([("endpoint".to_string(), json!("/responses/compact"))]),
        extra: BTreeMap::new(),
    }]);

    let compaction_results = vec![
        OperationResult::compaction_ok(
            RuntimeIncarnation(1),
            OperationId(30),
            ThreadId::new("root"),
            EntryId(12),
            "aaaa".to_string(),
            CompactionSummary::from_text("[compaction_summary] done"),
        ),
        OperationResult::compaction_ok(
            RuntimeIncarnation(1),
            OperationId(31),
            ThreadId::new("root"),
            EntryId(14),
            "bbbb".to_string(),
            opaque_summary.clone(),
        ),
        OperationResult::compaction_err(
            RuntimeIncarnation(1),
            OperationId(32),
            ThreadId::new("root"),
            EntryId(14),
            "bbbb".to_string(),
            OperationError::compaction_failed("summarizer timed out"),
        ),
    ];

    let raw = serde_json::to_string(&compaction_results).unwrap();
    assert!(
        !raw.contains("\"Ok\"") && !raw.contains("\"Err\""),
        "Compaction OperationResult must serialize Result in snake_case, got: {raw}"
    );
    let val = serde_json::to_value(&compaction_results).unwrap();
    assert_schema_keys_snake_case(&val, "compaction_results");
    assert_eq!(
        serde_json::from_value::<Vec<OperationResult>>(val).unwrap(),
        compaction_results
    );

    let standalone = CompactionOperationResult {
        source_leaf_id: EntryId(12),
        context_hash: "aaaa".to_string(),
        outcome: Ok(opaque_summary),
    };
    let standalone_val = serde_json::to_value(&standalone).unwrap();
    assert_schema_keys_snake_case(&standalone_val, "standalone_compaction_result");
    assert_eq!(
        serde_json::from_value::<CompactionOperationResult>(standalone_val).unwrap(),
        standalone
    );

    let barrier_entry = TranscriptEntry {
        entry_id: EntryId(15),
        parent_entry_id: Some(EntryId(14)),
        logical_time: LogicalTime::from_millis(500),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::Compaction {
            source_leaf_id: EntryId(14),
            context_hash: "bbbb".to_string(),
            reason: CompactionReason::Overflow,
            pinned_system_prompt: Some(SystemPrompt::with_version("Pinned", 2)),
            summary_messages: vec![CanonicalMessage::text(MessageRole::User, "summary")],
            first_kept_entry_id: Some(EntryId(12)),
            metadata: BTreeMap::from([("endpoint".to_string(), json!("/responses/compact"))]),
        },
    };

    let compaction_events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(400),
            durability: DurabilityClass::Transient,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-compact-1")),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionStarted {
                operation_id: OperationId(30),
                source_leaf_id: EntryId(12),
                context_hash: "aaaa".to_string(),
                reason: CompactionReason::Manual,
                deadline: Some(LogicalTime::from_millis(10_400)),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(500),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-compact-1")),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionCompleted {
                operation_id: OperationId(30),
                barrier_entry_id: EntryId(15),
                source_leaf_id: EntryId(12),
                context_hash: "aaaa".to_string(),
                reason: CompactionReason::Threshold,
                first_kept_entry_id: Some(EntryId(10)),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(600),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionFailed {
                operation_id: OperationId(31),
                source_leaf_id: EntryId(14),
                context_hash: "bbbb".to_string(),
                reason: CompactionReason::Overflow,
                error: OperationError::compaction_failed("provider 500"),
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(700),
            durability: DurabilityClass::Durable,
            thread_id: ThreadId::new("root"),
            command_id: Some(CommandId::new("cmd-abort-1")),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::CompactionAborted {
                operation_id: OperationId(32),
                source_leaf_id: EntryId(14),
                context_hash: "bbbb".to_string(),
                reason: CompactionReason::Manual,
                abort_reason: Some("user_cancelled".to_string()),
            },
        },
    ];

    let bundle = json!({
        "compaction_policy": policy,
        "reasons": [CompactionReason::Manual, CompactionReason::Threshold, CompactionReason::Overflow],
        "barrier_entry": barrier_entry,
        "compaction_events": compaction_events,
    });
    assert_schema_keys_snake_case(&bundle, "compaction_bundle");
    assert_eq!(
        serde_json::from_value::<CompactionPolicy>(bundle["compaction_policy"].clone()).unwrap(),
        policy
    );
    assert_eq!(
        serde_json::from_value::<TranscriptEntry>(bundle["barrier_entry"].clone()).unwrap(),
        barrier_entry
    );
    assert_eq!(
        serde_json::from_value::<Vec<RuntimeEvent>>(bundle["compaction_events"].clone()).unwrap(),
        compaction_events
    );
}

#[test]
fn close_agent_args_roundtrip_in_snake_case_and_reject_unknown_fields() {
    let close_args = CloseAgentArgs {
        thread_id: ThreadId::new("root/child-1"),
        reason: Some("subtask finished".to_string()),
    };
    let close_args_val = serde_json::to_value(&close_args).unwrap();
    assert_schema_keys_snake_case(&close_args_val, "close_agent_args");
    assert_eq!(
        serde_json::from_value::<CloseAgentArgs>(close_args_val).unwrap(),
        close_args
    );
    // CloseAgentArgs denies unknown fields.
    assert!(
        serde_json::from_value::<CloseAgentArgs>(json!({
            "thread_id": "root/child-1",
            "unknown_field": true
        }))
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// v0.2.0 golden files: the `O(1)` checkpoint, the per-step delta, and the read views.
// ---------------------------------------------------------------------------

fn check_golden(name: &str, rendered: &str) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    // Golden files pin the wire format. `UPDATE_GOLDEN=1` rewrites them after an intentional
    // change so the diff of the fixture is the reviewable record of that change.
    if std::env::var_os("UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, rendered)
            .unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    }
    let golden = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    assert_eq!(
        rendered, golden,
        "`tests/fixtures/{name}` is stale; run with UPDATE_GOLDEN=1 after an intentional change"
    );
}

fn pretty<T: Serialize>(value: &T) -> String {
    let mut text = serde_json::to_string_pretty(value).expect("pretty JSON");
    text.push('\n');
    text
}

const HASH_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const HASH_B: &str = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

fn frozen_approval() -> FrozenApprovalCheckpoint {
    FrozenApprovalCheckpoint {
        canonical_arguments: json!({"cmd": "rm -rf tmp"}),
        args_hash: HASH_A.to_string(),
        target_scope: Some("shell:/workspace".to_string()),
        policy_version: "pol-v2".to_string(),
        approval_deadline: LogicalTime::from_millis(50_000),
        on_reject: ApprovalRejectionAction::ReturnToModel,
        metadata: BTreeMap::from([("tier".to_string(), json!("high"))]),
    }
}

/// A checkpoint that exercises every per-thread shape the wire format can carry: a parent
/// waiting on its children, a forked child paused on an approval, an interrupted compaction
/// with a suspended run, and a closed child whose id stays reserved.
fn rich_checkpoint() -> CoreCheckpoint {
    let root = ThreadId::new("root");
    let child_approval = ThreadId::new("root/child-1");
    let child_compact = ThreadId::new("root/child-2");
    let child_closed = ThreadId::new("root/child-3");
    let retired_child = ThreadId::new("root/child-0");

    CoreCheckpoint {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new("sess-rich-recover"),
        runtime_incarnation: RuntimeIncarnation(3),
        last_logical_time: LogicalTime::from_millis(12_000),
        counters: IdCounters {
            next_operation_id: 50,
            next_run_id: 10,
            next_step_id: 20,
            next_entry_id: 30,
            next_thread_seq: 10,
        },
        known_thread_ids: [
            root.clone(),
            child_approval.clone(),
            child_compact.clone(),
            child_closed.clone(),
            retired_child.clone(),
        ]
        .into_iter()
        .collect(),
        main_slot_queue: Vec::new(),
        sub_slot_queue: vec![child_approval.clone()],
        threads: vec![
            ThreadCheckpoint {
                pinned_system_prompt: Some(SystemPrompt::with_version("Root prompt", 2)),
                active_from_entry_id: Some(EntryId(5)),
                leaf_id: Some(EntryId(10)),
                last_run_id: Some(RunId(5)),
                last_run_outcome: Some(RunOutcome::Settled {
                    final_entry_id: Some(EntryId(4)),
                }),
                pending_child_notices: vec![ChildNotice {
                    child_thread_id: child_closed.clone(),
                    child_status: ThreadStatus::Closed,
                    run_id: Some(RunId(2)),
                    outcome: Some(RunOutcome::Aborted {
                        reason: Some("thread closed".to_string()),
                        side_effect_status: SideEffectStatus::None,
                    }),
                    final_text: None,
                    completed_at: LogicalTime::from_millis(9_000),
                }],
                active_run: Some(ActiveRunCheckpoint {
                    run_id: RunId(5),
                    step_id: StepId(9),
                    trigger_command_id: CommandId::new("cmd-root-wait"),
                    phase: RunPhase::AwaitTools,
                    attempt: 1,
                    overflow_compactions: 0,
                    has_in_flight_model: false,
                    run_timeout: RunTimeoutCheckpoint::Paused {
                        remaining_ms: 45_000,
                    },
                    tool_batch: Some(ToolBatchCheckpoint {
                        mode: BatchExecutionModeCheckpoint::Sequential,
                        items: vec![ToolCallItemCheckpoint {
                            call_index: 0,
                            call_id: ToolCallId::new("call-wait-1"),
                            tool_name: "wait_agents".to_string(),
                            raw_arguments: json!({"targets": ["root/child-1"]}),
                            read_only: true,
                            interrupts_run: false,
                            schema_version: Some("1.0".to_string()),
                            state: ToolCallItemStateCheckpoint::WaitingAgents,
                        }],
                        interrupted_by_tool: None,
                        assistant_entry_id: Some(EntryId(9)),
                    }),
                    pending_steers: vec![QueuedUserInputCheckpoint {
                        command_id: CommandId::new("cmd-steer-1"),
                        content: vec![ContentBlock::text("focus")],
                    }],
                    pending_follow_ups: vec![QueuedUserInputCheckpoint {
                        command_id: CommandId::new("cmd-fu-1"),
                        content: vec![ContentBlock::text("summarize")],
                    }],
                }),
                active_wait: Some(ActiveWaitCheckpoint {
                    source: WaitSourceCheckpoint::ToolCall {
                        call_index: 0,
                        call_id: ToolCallId::new("call-wait-1"),
                        run_id: RunId(5),
                        step_id: StepId(9),
                        trigger_command_id: CommandId::new("cmd-root-wait"),
                    },
                    targets: vec![child_approval.clone()],
                    mode: WaitMode::All,
                    deadline: Some(LogicalTime::from_millis(60_000)),
                    operation_id: None,
                }),
                ..ThreadCheckpoint::new(root, ThreadStatus::WaitingAgents)
            },
            ThreadCheckpoint {
                parent_thread_id: Some(ThreadId::new("root")),
                depth: 1,
                forked_from: Some((ThreadId::new("root"), EntryId(8))),
                leaf_id: Some(EntryId(15)),
                suppress_parent_notify: true,
                last_run_id: Some(RunId(6)),
                queued_prompts: vec![PromptCommand::text(
                    CommandId::new("cmd-queued-prompt"),
                    child_approval.clone(),
                    "queued while approving",
                )],
                active_run: Some(ActiveRunCheckpoint {
                    run_id: RunId(6),
                    step_id: StepId(11),
                    trigger_command_id: CommandId::new("cmd-child-appr"),
                    phase: RunPhase::AwaitTools,
                    attempt: 2,
                    overflow_compactions: 1,
                    has_in_flight_model: false,
                    run_timeout: RunTimeoutCheckpoint::None,
                    tool_batch: Some(ToolBatchCheckpoint {
                        mode: BatchExecutionModeCheckpoint::Shared,
                        items: vec![
                            ToolCallItemCheckpoint {
                                call_index: 0,
                                call_id: ToolCallId::new("call-appr-1"),
                                tool_name: "shell".to_string(),
                                raw_arguments: json!({"cmd": "rm -rf tmp"}),
                                read_only: false,
                                interrupts_run: false,
                                schema_version: Some("1.0".to_string()),
                                state: ToolCallItemStateCheckpoint::AwaitingApproval {
                                    operation_id: OperationId(21),
                                    spec: frozen_approval(),
                                },
                            },
                            ToolCallItemCheckpoint {
                                call_index: 1,
                                call_id: ToolCallId::new("call-read"),
                                tool_name: "read".to_string(),
                                raw_arguments: json!({"path": "a.rs"}),
                                read_only: true,
                                interrupts_run: false,
                                schema_version: None,
                                state: ToolCallItemStateCheckpoint::Completed {
                                    content: json!({"ok": true}),
                                    is_error: false,
                                    side_effect_status: SideEffectStatus::None,
                                    error_code: None,
                                    event_emitted: true,
                                },
                            },
                        ],
                        interrupted_by_tool: None,
                        assistant_entry_id: Some(EntryId(14)),
                    }),
                    pending_steers: Vec::new(),
                    pending_follow_ups: Vec::new(),
                }),
                ..ThreadCheckpoint::new(child_approval, ThreadStatus::WaitingApproval)
            },
            ThreadCheckpoint {
                parent_thread_id: Some(ThreadId::new("root")),
                depth: 1,
                active_compaction: Some(ActiveCompactionCheckpoint {
                    operation_id: OperationId(30),
                    source_leaf_id: EntryId(18),
                    context_hash: HASH_B.to_string(),
                    reason: CompactionReason::Overflow,
                    trigger_command_id: None,
                    suspended_run: Some(ActiveRunCheckpoint {
                        run_id: RunId(7),
                        step_id: StepId(12),
                        trigger_command_id: CommandId::new("cmd-ovf"),
                        phase: RunPhase::AwaitingSlot,
                        attempt: 1,
                        overflow_compactions: 0,
                        has_in_flight_model: false,
                        run_timeout: RunTimeoutCheckpoint::Active {
                            deadline: LogicalTime::from_millis(70_000),
                        },
                        tool_batch: None,
                        pending_steers: Vec::new(),
                        pending_follow_ups: Vec::new(),
                    }),
                    queued_prompts: vec![PromptCommand::text(
                        CommandId::new("cmd-queued-during-compact"),
                        child_compact.clone(),
                        "follow up after compact",
                    )],
                    return_status_on_idle: ThreadStatus::Idle,
                }),
                ..ThreadCheckpoint::new(child_compact, ThreadStatus::Compacting)
            },
            ThreadCheckpoint {
                parent_thread_id: Some(ThreadId::new("root")),
                depth: 1,
                last_run_id: Some(RunId(2)),
                last_run_outcome: Some(RunOutcome::Aborted {
                    reason: Some("thread closed".to_string()),
                    side_effect_status: SideEffectStatus::None,
                }),
                ..ThreadCheckpoint::new(child_closed, ThreadStatus::Closed)
            },
        ],
    }
}

#[test]
fn golden_checkpoint_roundtrip_snake_case_validates_and_omits_transcript_bodies() {
    assert_eq!(
        serde_json::to_value(WaitOutcomeStatus::Recovered).unwrap(),
        json!("recovered")
    );

    let checkpoint = rich_checkpoint();
    checkpoint
        .validate()
        .expect("rich checkpoint must validate cleanly");

    // The checkpoint is O(1) in transcript length: it never carries an entry body.
    let json_text = pretty(&checkpoint);
    for body_marker in ["parent_entry_id", "\"transcript\"", "logical_time\": 110"] {
        assert!(
            !json_text.contains(body_marker),
            "checkpoint must not inline transcript bodies; found `{body_marker}`"
        );
    }
    check_golden("checkpoint.json", &json_text);
    assert_schema_keys_snake_case(&serde_json::to_value(&checkpoint).unwrap(), "checkpoint");

    // JCS round trip.
    let canonical = jcs_canonicalize(&checkpoint).expect("JCS checkpoint");
    let reparsed = CoreCheckpoint::from_json_str(&canonical).expect("reparse checkpoint");
    assert_eq!(reparsed, checkpoint);
    assert_eq!(
        pretty(&reparsed),
        json_text,
        "a reparsed checkpoint must serialize identically"
    );

    // Negative validation checks.
    let mut bad_run_id = checkpoint.clone();
    bad_run_id.threads[0].active_run.as_mut().unwrap().run_id = RunId(10); // == next_run_id
    assert_eq!(
        bad_run_id.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_policy = checkpoint.clone();
    if let ToolCallItemStateCheckpoint::AwaitingApproval { spec, .. } = &mut bad_policy.threads[1]
        .active_run
        .as_mut()
        .unwrap()
        .tool_batch
        .as_mut()
        .unwrap()
        .items[0]
        .state
    {
        spec.policy_version = "   ".to_string();
    } else {
        panic!("expected the approval item to be AwaitingApproval");
    }
    assert_eq!(
        bad_policy.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_wait = checkpoint.clone();
    bad_wait.threads[0]
        .active_wait
        .as_mut()
        .unwrap()
        .targets
        .clear();
    assert_eq!(
        bad_wait.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_depth = checkpoint.clone();
    bad_depth.threads[1].depth = 2;
    assert_eq!(
        bad_depth.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_fork_parent = checkpoint.clone();
    bad_fork_parent.threads[1].forked_from = Some((ThreadId::new("root/child-2"), EntryId(8)));
    assert_eq!(
        bad_fork_parent.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_slot_waiter = checkpoint.clone();
    bad_slot_queue(&mut bad_slot_waiter);
    assert_eq!(
        bad_slot_waiter.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut bad_fork_leaf = checkpoint;
    bad_fork_leaf.threads[1].forked_from = Some((ThreadId::new("root"), EntryId(30)));
    assert_eq!(
        bad_fork_leaf.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );
}

fn bad_slot_queue(checkpoint: &mut CoreCheckpoint) {
    checkpoint.sub_slot_queue = vec![ThreadId::new("stranger")];
}

#[test]
fn golden_step_output_roundtrip_in_snake_case() {
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    let request = Operation::RequestApproval(RequestApprovalOperation {
        runtime_incarnation: RuntimeIncarnation(3),
        operation_id: OperationId(31),
        thread_id: child.clone(),
        run_id: RunId(6),
        step_id: StepId(11),
        call_id: ToolCallId::new("call-appr-1"),
        tool_name: "shell".to_string(),
        canonical_arguments: json!({"cmd": "rm -rf tmp"}),
        args_hash: HASH_A.to_string(),
        schema_version: Some("1.0".to_string()),
        target_scope: Some("shell:/workspace".to_string()),
        policy_version: "pol-v2".to_string(),
        approval_deadline: LogicalTime::from_millis(60_000),
        metadata: BTreeMap::from([("tier".to_string(), json!("high"))]),
    });
    let cancel = Operation::Cancel(CancelOperation {
        runtime_incarnation: RuntimeIncarnation(3),
        operation_id: OperationId(32),
        thread_id: root.clone(),
        target_operation_id: OperationId(20),
        target_operation_kind: OperationKind::RunModel,
        reason: Some("run aborted".to_string()),
    });
    let seed_entry = TranscriptEntry {
        entry_id: EntryId(8),
        parent_entry_id: Some(EntryId(7)),
        logical_time: LogicalTime::from_millis(1_100),
        run_id: Some(RunId(5)),
        step_id: Some(StepId(9)),
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage::text(MessageRole::Assistant, "delegating"),
        },
    };
    let step_output = StepOutput {
        state_changed: true,
        command_outcomes: vec![
            CommandOutcome::Admitted {
                command_id: CommandId::new("cmd-spawn"),
                thread_id: root.clone(),
            },
            CommandOutcome::Rejected {
                command_id: CommandId::new("cmd-late-prompt"),
                error: CoreError::ThreadBusy {
                    thread_id: root.clone(),
                    status: ThreadStatus::WaitingAgents,
                },
            },
        ],
        new_threads: vec![ThreadHeader {
            thread_id: child.clone(),
            parent_thread_id: Some(root.clone()),
            forked_from: Some((root.clone(), EntryId(8))),
            depth: 1,
            created_at: LogicalTime::from_millis(12_000),
        }],
        new_entries: vec![ThreadEntryDelta {
            thread_id: child.clone(),
            entry: seed_entry,
        }],
        operations: vec![request.clone(), cancel.clone()],
        events: vec![
            RuntimeEvent {
                runtime_incarnation: RuntimeIncarnation(3),
                logical_time: LogicalTime::from_millis(12_000),
                durability: DurabilityClass::Durable,
                thread_id: child.clone(),
                command_id: Some(CommandId::new("cmd-spawn")),
                run_id: None,
                step_id: None,
                payload: RuntimeEventPayload::ThreadSpawned {
                    parent_thread_id: root.clone(),
                    child_thread_id: child.clone(),
                    mode: SpawnMode::Fork,
                },
            },
            RuntimeEvent {
                runtime_incarnation: RuntimeIncarnation(3),
                logical_time: LogicalTime::from_millis(12_000),
                durability: DurabilityClass::Durable,
                thread_id: child.clone(),
                command_id: Some(CommandId::new("cmd-spawn")),
                run_id: Some(RunId(6)),
                step_id: Some(StepId(11)),
                payload: RuntimeEventPayload::MessageAppended {
                    entry_id: EntryId(8),
                    role: MessageRole::Assistant,
                },
            },
            RuntimeEvent {
                runtime_incarnation: RuntimeIncarnation(3),
                logical_time: LogicalTime::from_millis(12_000),
                durability: DurabilityClass::Transient,
                thread_id: root.clone(),
                command_id: Some(CommandId::new("cmd-spawn")),
                run_id: Some(RunId(5)),
                step_id: Some(StepId(9)),
                payload: RuntimeEventPayload::StepStarted,
            },
            RuntimeEvent {
                runtime_incarnation: RuntimeIncarnation(3),
                logical_time: LogicalTime::from_millis(12_000),
                durability: DurabilityClass::Diagnostic,
                thread_id: root.clone(),
                command_id: None,
                run_id: Some(RunId(5)),
                step_id: Some(StepId(9)),
                payload: RuntimeEventPayload::IgnoredOperationResult {
                    operation_id: OperationId(20),
                    operation_kind: OperationKind::RunModel,
                    result_incarnation: RuntimeIncarnation(2),
                    reason: IgnoredResultReason::StaleIncarnation,
                },
            },
        ],
        call_facts: Vec::new(),
        run_fact_updates: Vec::new(),
        next_wakeup: Some(LogicalTime::from_millis(60_000)),
    };

    check_golden("step_output.json", &pretty(&step_output));
    assert_schema_keys_snake_case(&serde_json::to_value(&step_output).unwrap(), "step_output");
    assert_eq!(
        serde_json::to_value(&step_output.operations).unwrap(),
        serde_json::to_value(&[request, cancel]).unwrap()
    );

    let reparsed: StepOutput = serde_json::from_str(&pretty(&step_output)).unwrap();
    assert_eq!(reparsed, step_output);

    // `next_wakeup` and optional correlation ids are omitted, never null.
    let idle = StepOutput::default();
    let idle_json = serde_json::to_value(&idle).unwrap();
    assert_eq!(
        idle_json,
        json!({"state_changed": false, "command_outcomes": [], "new_threads": [], "new_entries": [], "operations": [], "events": []})
    );
    assert_eq!(
        serde_json::from_value::<StepOutput>(idle_json).unwrap(),
        idle
    );
}

#[test]
fn golden_read_views_roundtrip_in_snake_case() {
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    let window_entry = TranscriptEntry {
        entry_id: EntryId(6),
        parent_entry_id: Some(EntryId(5)),
        logical_time: LogicalTime::from_millis(1_000),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::Compaction {
            source_leaf_id: EntryId(5),
            context_hash: HASH_B.to_string(),
            reason: CompactionReason::Manual,
            pinned_system_prompt: Some(SystemPrompt::with_version("Root prompt", 2)),
            summary_messages: vec![CanonicalMessage::text(MessageRole::User, "summary")],
            first_kept_entry_id: None,
            metadata: BTreeMap::new(),
        },
    };
    let waiting = ThreadView {
        thread_id: child.clone(),
        parent_thread_id: Some(root.clone()),
        forked_from: Some((root.clone(), EntryId(5))),
        depth: 1,
        created_at: LogicalTime::from_millis(900),
        status: ThreadStatus::WaitingApproval,
        run_phase: Some(RunPhase::AwaitTools),
        active_run_id: Some(RunId(6)),
        active_step_id: Some(StepId(11)),
        system_prompt: None,
        active_from_entry_id: None,
        leaf_id: Some(EntryId(7)),
        entry_count: 2,
        transcript: Vec::new(),
        pending_approvals: vec![PendingApprovalView {
            thread_id: child.clone(),
            runtime_incarnation: RuntimeIncarnation(3),
            operation_id: OperationId(21),
            run_id: RunId(6),
            step_id: StepId(11),
            call_index: 0,
            call_id: ToolCallId::new("call-appr-1"),
            tool_name: "shell".to_string(),
            canonical_arguments: json!({"cmd": "rm -rf tmp"}),
            args_hash: HASH_A.to_string(),
            schema_version: Some("1.0".to_string()),
            target_scope: Some("shell:/workspace".to_string()),
            policy_version: "pol-v2".to_string(),
            approval_deadline: LogicalTime::from_millis(50_000),
            metadata: BTreeMap::from([("tier".to_string(), json!("high"))]),
            call_ref: None,
            op_ref: None,
        }],
        active_wait: None,
        pending_child_notices: Vec::new(),
        last_run_outcome: None,
        last_run_facts: None,
        active_run_facts: None,
        suspended_run_facts: None,
    };
    let compacted_parent = ThreadView {
        thread_id: root.clone(),
        parent_thread_id: None,
        forked_from: None,
        depth: 0,
        created_at: LogicalTime::from_millis(0),
        status: ThreadStatus::WaitingAgents,
        run_phase: Some(RunPhase::AwaitTools),
        active_run_id: Some(RunId(5)),
        active_step_id: Some(StepId(9)),
        system_prompt: Some(SystemPrompt::with_version("Root prompt", 2)),
        // Only the barrier and what followed it is still in memory.
        active_from_entry_id: Some(EntryId(6)),
        leaf_id: Some(EntryId(7)),
        entry_count: 2,
        transcript: vec![
            window_entry,
            TranscriptEntry {
                entry_id: EntryId(7),
                parent_entry_id: Some(EntryId(6)),
                logical_time: LogicalTime::from_millis(1_100),
                run_id: Some(RunId(5)),
                step_id: Some(StepId(9)),
                kind: TranscriptEntryKind::Message {
                    message: CanonicalMessage::text(MessageRole::User, "continue"),
                },
            },
        ],
        pending_approvals: Vec::new(),
        active_wait: Some(WaitView {
            call_id: Some(ToolCallId::new("call-wait-1")),
            operation_id: None,
            mode: WaitMode::All,
            targets: vec![child.clone()],
            deadline: Some(LogicalTime::from_millis(60_000)),
        }),
        pending_child_notices: Vec::new(),
        last_run_outcome: Some(RunOutcome::Settled {
            final_entry_id: Some(EntryId(4)),
        }),
        last_run_facts: None,
        active_run_facts: None,
        suspended_run_facts: None,
    };
    let graph = GraphView {
        session_id: SessionId::new("sess-rich-recover"),
        runtime_incarnation: RuntimeIncarnation(3),
        last_logical_time: LogicalTime::from_millis(12_000),
        threads: vec![
            ThreadSummary {
                thread_id: root.clone(),
                parent_thread_id: None,
                forked_from: None,
                depth: 0,
                child_thread_ids: vec![child.clone()],
                status: ThreadStatus::WaitingAgents,
                active_run_id: Some(RunId(5)),
                latest_run_id: Some(RunId(5)),
                has_pending_work: true,
                control_target: Some(ControlTarget::run(
                    SessionId::new("sess-rich-recover"),
                    root.clone(),
                    RuntimeIncarnation(3),
                    RunId(5),
                )),
                leaf_id: Some(EntryId(7)),
                system_prompt_version: Some(2),
                last_run_facts: None,
                active_run_facts: None,
                suspended_run_facts: None,
            },
            ThreadSummary {
                thread_id: child.clone(),
                parent_thread_id: Some(root.clone()),
                forked_from: Some((root.clone(), EntryId(5))),
                depth: 1,
                child_thread_ids: Vec::new(),
                status: ThreadStatus::WaitingApproval,
                active_run_id: Some(RunId(6)),
                latest_run_id: Some(RunId(6)),
                has_pending_work: true,
                control_target: Some(ControlTarget::run(
                    SessionId::new("sess-rich-recover"),
                    child.clone(),
                    RuntimeIncarnation(3),
                    RunId(6),
                )),
                leaf_id: Some(EntryId(7)),
                system_prompt_version: None,
                last_run_facts: None,
                active_run_facts: None,
                suspended_run_facts: None,
            },
        ],
        active_main_runs: 0,
        active_sub_runs: 0,
    };
    let views = json!({
        "thread_waiting_approval": waiting,
        "thread_compacted_parent": compacted_parent,
        "graph": graph,
    });

    let views_text = pretty(&views);
    check_golden("views.json", &views_text);
    assert_schema_keys_snake_case(&views, "views");

    let reparsed = serde_json::from_str::<serde_json::Value>(&views_text).unwrap();
    assert_eq!(
        reparsed["thread_waiting_approval"]["pending_approvals"][0]["operation_id"],
        21
    );
    assert_eq!(
        reparsed["thread_compacted_parent"]["active_from_entry_id"],
        6
    );
    assert_eq!(
        reparsed["graph"]["threads"][1]["forked_from"],
        json!(["root", 5])
    );
}

#[derive(Debug, Deserialize, Serialize)]
struct ExecutionWireFixture {
    step_output: StepOutput,
    operation_results: Vec<OperationResult>,
}

#[test]
fn golden_execution_wire_roundtrip_non_empty_facts_refs_evidence_and_run_facts() {
    let expected_json: Value =
        serde_json::from_str(EXECUTION_WIRE_GOLDEN).expect("valid execution wire fixture");
    let fixture: ExecutionWireFixture =
        serde_json::from_str(EXECUTION_WIRE_GOLDEN).expect("deserialize execution wire fixture");

    let step = &fixture.step_output;
    assert!(step.state_changed);
    assert_eq!(step.call_facts.len(), 2);
    let fact0 = step
        .call_facts
        .iter()
        .find(|fact| fact.call.call_index == "0")
        .expect("fact 0");
    assert_eq!(fact0.call.session_id, "sess-exec-golden");
    assert_eq!(fact0.call.run_id, "7");
    assert_eq!(
        fact0.execution.as_ref().map(|op| op.operation_id.as_str()),
        Some("42")
    );
    assert_eq!(fact0.disposition, CallDisposition::ReturnedError);
    assert_eq!(fact0.source.as_deref(), Some("agentkit-tools"));
    assert_eq!(fact0.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        fact0.uncertainty_reason.as_deref(),
        Some("the bash command timed out before its effects were confirmed")
    );
    let fact1 = step
        .call_facts
        .iter()
        .find(|fact| fact.call.call_index == "1")
        .expect("fact 1");
    assert_eq!(fact1.disposition, CallDisposition::ReturnedOk);
    assert_eq!(
        fact1.execution.as_ref().map(|op| op.operation_id.as_str()),
        Some("43")
    );
    assert_eq!(fact1.remaining_effect, RemainingEffect::None);
    assert_eq!(fact1.uncertainty_reason, None);

    assert_eq!(step.run_fact_updates.len(), 1);
    let update = &step.run_fact_updates[0];
    assert_eq!(update.thread_id, ThreadId::new("root"));
    assert_eq!(update.run_id, RunId(7));
    assert!(update.terminal);
    let expected_facts = RunFacts {
        terminated: 2,
        unknown: 1,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update.facts, expected_facts);

    // Tool events carry both CallRef and OpRef, and RunSettled carries the bounded RunFacts.
    let mut refs = Vec::new();
    let mut settled_facts = None;
    for event in &step.events {
        match &event.payload {
            RuntimeEventPayload::ToolAuthorizationResolved {
                call_ref, op_ref, ..
            } => {
                assert!(call_ref.is_some());
                assert!(op_ref.is_some());
            }
            RuntimeEventPayload::ToolCallCompleted {
                call_ref, op_ref, ..
            } => refs.push((call_ref.clone(), op_ref.clone())),
            RuntimeEventPayload::RunSettled {
                run_facts,
                outcome: RunOutcome::Failed { error },
                abort_origin: None,
            } => {
                assert_eq!(error.code, "tool_timeout");
                assert_eq!(error.side_effect_status, SideEffectStatus::Unknown);
                settled_facts = *run_facts;
            }
            _ => {}
        }
    }
    assert_eq!(refs.len(), 2);
    assert_eq!(
        refs[0]
            .0
            .as_ref()
            .map(|call_ref| call_ref.call_index.as_str()),
        Some("0")
    );
    assert_eq!(
        refs[0]
            .1
            .as_ref()
            .map(|op_ref| op_ref.operation_id.as_str()),
        Some("42")
    );
    assert_eq!(
        refs[1]
            .0
            .as_ref()
            .map(|call_ref| call_ref.call_index.as_str()),
        Some("1")
    );
    assert_eq!(
        refs[1]
            .1
            .as_ref()
            .map(|op_ref| op_ref.operation_id.as_str()),
        Some("43")
    );
    assert_eq!(settled_facts, Some(expected_facts));

    // Tool receipts carry pure-data evidence on both error and success outcomes.
    assert_eq!(fixture.operation_results.len(), 2);
    let evidence = |index: usize| {
        let OperationResultPayload::RunTool(result) = &fixture.operation_results[index].payload
        else {
            panic!("expected RunTool payload at index {index}");
        };
        result.evidence.as_ref().expect("evidence present")
    };
    let evidence0 = evidence(0);
    assert_eq!(evidence0.source.as_deref(), Some("agentkit-tools"));
    assert_eq!(evidence0.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        evidence0.uncertainty_reason.as_deref(),
        Some("the bash command timed out before its effects were confirmed")
    );
    let evidence1 = evidence(1);
    assert_eq!(evidence1.source.as_deref(), Some("agentkit-tools"));
    assert_eq!(evidence1.remaining_effect, RemainingEffect::None);
    assert_eq!(evidence1.uncertainty_reason, None);

    let reserialized = serde_json::to_value(&fixture).expect("reserialize execution wire");
    assert_eq!(reserialized, expected_json);
    assert_schema_keys_snake_case(&reserialized, "execution_wire");
    let raw_results = serde_json::to_string(&fixture.operation_results).unwrap();
    assert!(
        !raw_results.contains("\"Ok\"") && !raw_results.contains("\"Err\""),
        "OperationResult must serialize Result in snake_case, got: {raw_results}"
    );

    // Old shape samples stay readable: omitted evidence, refs, and run_facts are all optional.
    let legacy_result: OperationResult = serde_json::from_value(json!({
        "runtime_incarnation": 1,
        "operation_id": 1,
        "operation_kind": "run_tool",
        "thread_id": "root",
        "run_id": 1,
        "step_id": 1,
        "call_id": "legacy-call",
        "payload": {
            "result_kind": "run_tool",
            "outcome": {"ok": {"stdout": "legacy"}}
        }
    }))
    .expect("legacy tool result without evidence decodes");
    let OperationResultPayload::RunTool(legacy_tool) = &legacy_result.payload else {
        panic!("expected legacy RunTool payload");
    };
    assert_eq!(legacy_tool.evidence, None);

    let legacy_completed: RuntimeEventPayload = serde_json::from_value(json!({
        "event_type": "tool_call_completed",
        "call_index": 0,
        "call_id": "legacy-call",
        "tool_name": "read_file",
        "is_error": false,
        "side_effect_status": "none"
    }))
    .expect("legacy completion without refs decodes");
    let RuntimeEventPayload::ToolCallCompleted {
        call_ref, op_ref, ..
    } = legacy_completed
    else {
        panic!("expected legacy ToolCallCompleted");
    };
    assert_eq!((call_ref, op_ref), (None, None));

    let legacy_settled: RuntimeEventPayload = serde_json::from_value(json!({
        "event_type": "run_settled",
        "outcome": {"status": "input_required", "final_entry_id": 3}
    }))
    .expect("legacy RunSettled without run_facts decodes");
    let RuntimeEventPayload::RunSettled { run_facts, .. } = legacy_settled else {
        panic!("expected legacy RunSettled");
    };
    assert_eq!(run_facts, None);
}
