use std::collections::BTreeMap;

use agentkit_runtime_core::snapshot::{
    ActiveCompactionSnapshot, ActiveRunSnapshot, ActiveWaitSnapshot, BatchExecutionModeSnapshot,
    FrozenApprovalSnapshot, PendingCreateSnapshot, QueuedUserInputSnapshot, ToolBatchSnapshot,
    ToolCallItemSnapshot, ToolCallItemStateSnapshot, WaitSourceSnapshot,
};
use agentkit_runtime_core::{
    AbortCommand, ApprovalRejectionAction, ApprovalResolutionOutcome, AttachThreadSpec,
    AuthorizeToolOperationResult, BlobRef, CanonicalMessage, CheckpointId, ChildNotice,
    CloseAgentArgs, ColdThreadSpec, CommandAck, CommandId, CompactionOperationResult,
    CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock, CoreError,
    CreateThreadOperationResult, DeleteThreadOperationResult, DurabilityClass, EntryId,
    ForkThreadOperationResult, GraphView, IdCounters, IgnoredResultReason,
    LoadThreadOperationResult, LoadedThreadPayload, LogicalTime, MessageRole, ModelFailureKind,
    ModelOperationResult, ModelResponse, ModelRetryPolicy, Operation, OperationError,
    OperationErrorKind, OperationId, OperationKind, OperationResult, PendingApprovalView,
    PersistenceMode, PromptCommand, ResolveApprovalCommand, RestorePolicy, RunId, RunOutcome,
    RunPhase, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload, RuntimeIncarnation,
    RuntimeSnapshot, SCHEMA_VERSION, SessionId, SideEffectStatus, SpawnAgentArgs, SpawnMode,
    StepId, StepOutput, StorageFailureKind, SystemPrompt, ThreadId, ThreadSnapshot, ThreadStatus,
    ThreadSummary, ThreadView, TokenUsage, ToolAuthorizationDecision, ToolAuthorizationMode,
    ToolAuthorizationOutcome, ToolCall, ToolCallId, ToolFailureKind, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, WaitAgentsArgs, WaitMode, WaitOutcomeStatus, WaitResult,
    WaitTargetSnapshot, WaitView, jcs_canonicalize,
};
use serde::Deserialize;
use serde_json::{Value, json};

const COMMANDS_GOLDEN: &str = include_str!("fixtures/commands.json");
const OPERATIONS_GOLDEN: &str = include_str!("fixtures/operations.json");
const OPERATION_RESULTS_GOLDEN: &str = include_str!("fixtures/operation_results.json");
const MESSAGES_AND_TOOLS_GOLDEN: &str = include_str!("fixtures/messages_and_tools.json");
const EVENTS_AND_ERRORS_GOLDEN: &str = include_str!("fixtures/events_and_errors.json");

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
fn golden_commands_roundtrip_and_uniform_snake_case() {
    let expected_json: Value = serde_json::from_str(COMMANDS_GOLDEN).expect("valid fixture");
    let commands: Vec<RuntimeCommand> =
        serde_json::from_str(COMMANDS_GOLDEN).expect("deserialize RuntimeCommand golden");
    assert_eq!(commands.len(), 10);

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
fn golden_operations_roundtrip_and_uniform_snake_case() {
    let expected_json: Value = serde_json::from_str(OPERATIONS_GOLDEN).expect("valid fixture");
    let operations: Vec<Operation> =
        serde_json::from_str(OPERATIONS_GOLDEN).expect("deserialize Operation golden");
    assert_eq!(operations.len(), 11);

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
    assert_eq!(results.len(), 6);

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

    // Verify unrecognized provider block ("type": "thinking") was captured losslessly as Unknown.
    match &response.message.content[4] {
        ContentBlock::Unknown { raw } => {
            assert_eq!(raw["type"], "thinking");
            assert_eq!(raw["thinking"], "Let me verify the dependency closure.");
            assert_eq!(raw["signature"], "sig_opaque_xyz");
            assert_eq!(raw["budget"], Value::Null);
        }
        other => panic!("expected ContentBlock::Unknown for thinking block, got {other:?}"),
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

    // Exact lossless round-trip back to JSON (including unrecognized "thinking" block!).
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

    assert_eq!(parsed.events.len(), 10);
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
fn missing_null_and_default_semantics_are_distinguished_across_core_types() {
    // 1. Option<T> fields: missing == null == None (omitted on serialize),
    //    while explicit 0 / "" are Some(0) / Some("") and preserved on serialize!
    let cfg_missing: RuntimeConfig = serde_json::from_value(json!({
        "session_id": "s1",
        "max_active_main_runs": 4,
        "max_active_sub_runs": 2,
        "max_persist_retries": 3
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
        "max_active_sub_runs": 2,
        "max_persist_retries": 3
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
        "max_active_sub_runs": 2,
        "max_persist_retries": 3
    }))
    .expect("explicit 0 deserializes as Some(0)");
    assert_eq!(cfg_zero_opt.run_timeout_ms, Some(0));
    assert_eq!(cfg_zero_opt.model_timeout_ms, Some(0));
    assert_eq!(
        serde_json::to_value(&cfg_zero_opt).unwrap()["run_timeout_ms"],
        0
    );

    // Explicit "" for Option<String> MUST remain Some(""), distinct from missing/null!
    let abort_missing: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root"
    }))
    .unwrap();
    let abort_null: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root",
        "reason": null
    }))
    .unwrap();
    let abort_empty: AbortCommand = serde_json::from_value(json!({
        "command_id": "c1",
        "thread_id": "root",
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
            "max_active_sub_runs": 2,
            "max_persist_retries": 3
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
        "persistence_modes": [PersistenceMode::Durable, PersistenceMode::Ephemeral],
        "tool_authorization_modes": [ToolAuthorizationMode::Always, ToolAuthorizationMode::SkipInTests],
        "thread_statuses": [
            ThreadStatus::PendingCreate,
            ThreadStatus::Loading,
            ThreadStatus::Idle,
            ThreadStatus::Running,
            ThreadStatus::WaitingApproval,
            ThreadStatus::WaitingAgents,
            ThreadStatus::WaitingInput,
            ThreadStatus::Compacting,
            ThreadStatus::Closing,
            ThreadStatus::OrphanCleanupPending,
            ThreadStatus::Closed,
            ThreadStatus::Errored,
        ],
        "run_phases": [
            RunPhase::AwaitModel,
            RunPhase::AwaitAuthorize,
            RunPhase::AwaitTools,
            RunPhase::AwaitingWal,
            RunPhase::AwaitingSlot,
            RunPhase::RetryWait,
        ],
        "durability_classes": [
            DurabilityClass::Durable,
            DurabilityClass::Transient,
            DurabilityClass::Diagnostic,
        ],
        "restore_policies": [
            RestorePolicy::PreserveValidApprovals,
            RestorePolicy::ExpireApprovals,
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
        "storage_failure_kinds": [
            StorageFailureKind::Transient,
            StorageFailureKind::PersistenceFailed,
            StorageFailureKind::StaleOwnerEpoch,
            StorageFailureKind::StaleWatermark,
            StorageFailureKind::EntryGap,
            StorageFailureKind::NotFound,
            StorageFailureKind::Corrupted,
            StorageFailureKind::WorkerPanic,
        ],
        "operation_kinds": [
            OperationKind::RunModel,
            OperationKind::AuthorizeTool,
            OperationKind::RequestApproval,
            OperationKind::RunTool,
            OperationKind::CompactContext,
            OperationKind::PersistCommitBatch,
            OperationKind::LoadThread,
            OperationKind::CreateThread,
            OperationKind::ForkThread,
            OperationKind::DeleteThread,
            OperationKind::Cancel,
        ],
        "operation_error_kinds": [
            OperationErrorKind::Model { failure_kind: ModelFailureKind::Timeout },
            OperationErrorKind::Tool { failure_kind: ToolFailureKind::UnknownTool },
            OperationErrorKind::Storage { failure_kind: StorageFailureKind::EntryGap },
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
    let attach_spec = AttachThreadSpec::new(ThreadId::new("root"), PersistenceMode::Durable);
    let cold_spec = ColdThreadSpec {
        thread_id: ThreadId::new("root/child-1"),
        parent_thread_id: Some(ThreadId::new("root")),
        persisted_watermark: Some(EntryId(3)),
        leaf_id: Some(EntryId(3)),
    };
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
        persistence_mode: PersistenceMode::Durable,
        status: ThreadStatus::Idle,
        run_phase: None,
        active_run_id: None,
        active_step_id: None,
        system_prompt: Some(SystemPrompt::new("hello")),
        leaf_id: Some(EntryId(1)),
        persisted_watermark: Some(EntryId(1)),
        entry_count: 1,
        transcript: vec![entry],
        loaded: true,
        pending_approvals: Vec::new(),
        active_wait: None,
        pending_child_notices: Vec::new(),
        last_run_outcome: None,
    };
    let graph = GraphView {
        session_id: SessionId::new("sess-1"),
        runtime_incarnation: RuntimeIncarnation(1),
        last_logical_time: LogicalTime::from_millis(10),
        owner_fenced: false,
        threads: vec![ThreadSummary {
            thread_id: ThreadId::new("root"),
            parent_thread_id: None,
            child_thread_ids: vec![ThreadId::new("root/child-1")],
            persistence_mode: PersistenceMode::Durable,
            status: ThreadStatus::Idle,
            active_run_id: None,
            leaf_id: Some(EntryId(1)),
            persisted_watermark: Some(EntryId(1)),
            system_prompt_version: Some(1),
        }],
        active_main_runs: 0,
        active_sub_runs: 0,
    };
    let step_output = StepOutput {
        operations: Vec::new(),
        events: Vec::new(),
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
    let snapshot: RuntimeSnapshot = serde_json::from_value(json!({
        "schema_version": 1,
        "session_id": "sess-1",
        "runtime_incarnation": 1,
        "last_logical_time": 10,
        "counters": {
            "next_operation_id": 1,
            "next_run_id": 1,
            "next_step_id": 1,
            "next_entry_id": 2,
            "next_thread_seq": 1,
            "next_checkpoint_id": 1
        },
        "known_thread_ids": ["root"],
        "threads": [{
            "thread_id": "root",
            "persistence_mode": "durable",
            "status": "idle",
            "leaf_id": 1,
            "persisted_watermark": 1,
            "loaded": true
        }],
        "owner_fenced": false
    }))
    .unwrap();

    let bundle = json!({
        "attach_spec": attach_spec,
        "cold_spec": cold_spec,
        "thread_view": view,
        "graph_view": graph,
        "step_output": step_output,
        "operation_error": op_err,
        "tool_spec": tool_spec,
        "snapshot": snapshot,
    });
    assert_schema_keys_snake_case(&bundle, "bundle");

    // Round-trip checks
    assert_eq!(
        serde_json::from_value::<AttachThreadSpec>(bundle["attach_spec"].clone()).unwrap(),
        attach_spec
    );
    assert_eq!(
        serde_json::from_value::<ColdThreadSpec>(bundle["cold_spec"].clone()).unwrap(),
        cold_spec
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
        serde_json::from_value::<RuntimeSnapshot>(bundle["snapshot"].clone()).unwrap(),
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
fn wal_entries_load_thread_results_persist_retry_and_thread_lifecycle_events_roundtrip_snake_case()
{
    let wal_entries = vec![
        TranscriptEntry {
            entry_id: EntryId(1),
            parent_entry_id: None,
            logical_time: LogicalTime::from_millis(100),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            kind: TranscriptEntryKind::ToolStarted {
                call_index: 0,
                call_id: ToolCallId::new("call_1"),
                tool_name: "write_file".to_string(),
                canonical_arguments: json!({"path": "/repo/a.rs"}),
                args_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .to_string(),
                read_only: false,
            },
        },
        TranscriptEntry {
            entry_id: EntryId(2),
            parent_entry_id: Some(EntryId(1)),
            logical_time: LogicalTime::from_millis(110),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            kind: TranscriptEntryKind::ApprovalRequested {
                operation_id: OperationId(9),
                call_index: 0,
                call_id: ToolCallId::new("call_2"),
                tool_name: "shell".to_string(),
                canonical_arguments: json!({"cmd": "cargo test"}),
                args_hash: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
                    .to_string(),
                schema_version: Some("1.0".to_string()),
                target_scope: Some("shell:/repo".to_string()),
                policy_version: "pol-v2".to_string(),
                approval_deadline: LogicalTime::from_millis(60_110),
                on_reject: ApprovalRejectionAction::ReturnToModel,
                metadata: BTreeMap::from([("tier".to_string(), json!("elevated"))]),
            },
        },
        TranscriptEntry {
            entry_id: EntryId(3),
            parent_entry_id: Some(EntryId(2)),
            logical_time: LogicalTime::from_millis(120),
            run_id: Some(RunId(1)),
            step_id: Some(StepId(1)),
            kind: TranscriptEntryKind::ApprovalResolved {
                operation_id: OperationId(9),
                call_index: 0,
                call_id: ToolCallId::new("call_2"),
                tool_name: "shell".to_string(),
                outcome: ApprovalResolutionOutcome::Approved,
                reason: Some("looks safe".to_string()),
            },
        },
    ];
    let entries_val = serde_json::to_value(&wal_entries).unwrap();
    assert_schema_keys_snake_case(&entries_val, "wal_entries");
    assert_eq!(
        serde_json::from_value::<Vec<TranscriptEntry>>(entries_val).unwrap(),
        wal_entries
    );

    let load_results = vec![
        OperationResult::load_thread_ok(
            RuntimeIncarnation(1),
            OperationId(20),
            ThreadId::new("cold-root"),
            wal_entries.clone(),
            Some(EntryId(3)),
            Some(EntryId(3)),
        ),
        OperationResult::load_thread_err(
            RuntimeIncarnation(1),
            OperationId(21),
            ThreadId::new("cold-missing"),
            OperationError::storage(StorageFailureKind::NotFound, "thread not found")
                .with_side_effect_status(SideEffectStatus::None),
        ),
    ];
    let load_raw = serde_json::to_string(&load_results).unwrap();
    assert!(
        !load_raw.contains("\"Ok\"") && !load_raw.contains("\"Err\""),
        "LoadThread OperationResult must serialize Result in snake_case, got: {load_raw}"
    );
    let load_val = serde_json::to_value(&load_results).unwrap();
    assert_schema_keys_snake_case(&load_val, "load_thread_results");
    assert_eq!(
        serde_json::from_value::<Vec<OperationResult>>(load_val).unwrap(),
        load_results
    );

    let standalone_load = LoadThreadOperationResult {
        outcome: Ok(LoadedThreadPayload {
            entries: wal_entries,
            leaf_id: Some(EntryId(3)),
            persisted_watermark: Some(EntryId(3)),
        }),
    };
    let standalone_val = serde_json::to_value(&standalone_load).unwrap();
    assert_schema_keys_snake_case(&standalone_val, "standalone_load_result");
    assert_eq!(
        serde_json::from_value::<LoadThreadOperationResult>(standalone_val).unwrap(),
        standalone_load
    );

    let persist_failed_err =
        OperationError::persistence_failed("retry limit exceeded", SideEffectStatus::None);
    assert_eq!(persist_failed_err.code, "persistence_failed");
    let err_val = serde_json::to_value(&persist_failed_err).unwrap();
    assert_schema_keys_snake_case(&err_val, "persistence_failed_error");
    assert_eq!(
        serde_json::from_value::<OperationError>(err_val).unwrap(),
        persist_failed_err
    );

    let events = vec![
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(200),
            durability: DurabilityClass::Transient,
            thread_id: ThreadId::new("root"),
            command_id: None,
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::PersistRetryScheduled {
                checkpoint_id: CheckpointId(2),
                failed_operation_id: OperationId(15),
                failed_attempt: 1,
                next_attempt: 2,
                retry_at: LogicalTime::from_millis(300),
                failure_kind: StorageFailureKind::Transient,
            },
        },
        RuntimeEvent {
            runtime_incarnation: RuntimeIncarnation(1),
            logical_time: LogicalTime::from_millis(210),
            durability: DurabilityClass::Diagnostic,
            thread_id: ThreadId::new("cold-root"),
            command_id: Some(CommandId::new("cmd-cold")),
            run_id: None,
            step_id: None,
            payload: RuntimeEventPayload::ThreadLoaded {
                entry_count: 3,
                leaf_id: Some(EntryId(3)),
                persisted_watermark: Some(EntryId(3)),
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
    assert_schema_keys_snake_case(&ev_val, "wal_and_lifecycle_events");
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
    let create_fork_results = vec![
        OperationResult::create_thread_ok(
            RuntimeIncarnation(1),
            OperationId(30),
            ThreadId::new("root/child-1"),
        ),
        OperationResult::create_thread_err(
            RuntimeIncarnation(1),
            OperationId(31),
            ThreadId::new("root/child-2"),
            OperationError::storage(StorageFailureKind::PersistenceFailed, "disk full"),
        ),
        OperationResult::fork_thread_ok(
            RuntimeIncarnation(1),
            OperationId(32),
            ThreadId::new("root/child-3"),
        ),
        OperationResult::fork_thread_err(
            RuntimeIncarnation(1),
            OperationId(33),
            ThreadId::new("root/child-4"),
            OperationError::storage(StorageFailureKind::NotFound, "source missing"),
        ),
    ];
    let raw = serde_json::to_string(&create_fork_results).unwrap();
    assert!(
        !raw.contains("\"Ok\"") && !raw.contains("\"Err\""),
        "CreateThread/ForkThread results must serialize Result in snake_case, got: {raw}"
    );
    let val = serde_json::to_value(&create_fork_results).unwrap();
    assert_schema_keys_snake_case(&val, "create_fork_results");
    assert_eq!(
        serde_json::from_value::<Vec<OperationResult>>(val).unwrap(),
        create_fork_results
    );

    let standalone_create = CreateThreadOperationResult { outcome: Ok(()) };
    let standalone_fork = ForkThreadOperationResult { outcome: Ok(()) };
    assert_eq!(
        serde_json::from_value::<CreateThreadOperationResult>(
            serde_json::to_value(&standalone_create).unwrap()
        )
        .unwrap(),
        standalone_create
    );
    assert_eq!(
        serde_json::from_value::<ForkThreadOperationResult>(
            serde_json::to_value(&standalone_fork).unwrap()
        )
        .unwrap(),
        standalone_fork
    );

    let spawn_args = SpawnAgentArgs {
        mode: SpawnMode::Fork,
        persistence_mode: Some(PersistenceMode::Durable),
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
        mode: WaitMode::All,
        targets: vec![ThreadId::new("root/child-1")],
        deadline: Some(LogicalTime::from_millis(5_000)),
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
                persistence_mode: PersistenceMode::Durable,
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
fn close_agent_args_delete_thread_results_and_closing_timeout_roundtrip_snake_case() {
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

    let delete_results = vec![
        OperationResult::delete_thread_ok(
            RuntimeIncarnation(1),
            OperationId(40),
            ThreadId::new("root/child-1"),
        ),
        OperationResult::delete_thread_err(
            RuntimeIncarnation(1),
            OperationId(41),
            ThreadId::new("root/child-2"),
            OperationError::storage(StorageFailureKind::Transient, "sqlite busy"),
        ),
    ];
    let raw = serde_json::to_string(&delete_results).unwrap();
    assert!(
        !raw.contains("\"Ok\"") && !raw.contains("\"Err\""),
        "DeleteThread OperationResult must serialize Result in snake_case, got: {raw}"
    );
    let del_val = serde_json::to_value(&delete_results).unwrap();
    assert_schema_keys_snake_case(&del_val, "delete_thread_results");
    assert_eq!(
        serde_json::from_value::<Vec<OperationResult>>(del_val).unwrap(),
        delete_results
    );

    let standalone_del = DeleteThreadOperationResult { outcome: Ok(()) };
    assert_eq!(
        serde_json::from_value::<DeleteThreadOperationResult>(
            serde_json::to_value(&standalone_del).unwrap()
        )
        .unwrap(),
        standalone_del
    );

    let mut cfg = RuntimeConfig::new(SessionId::new("closing-timeout-cfg"));
    cfg.closing_persist_timeout_ms = Some(1500);
    let cfg_val = serde_json::to_value(&cfg).unwrap();
    assert_eq!(cfg_val["closing_persist_timeout_ms"], 1500);
    assert_schema_keys_snake_case(&cfg_val, "runtime_config_closing_timeout");
    assert_eq!(
        serde_json::from_value::<RuntimeConfig>(cfg_val).unwrap(),
        cfg
    );
}

#[test]
fn rich_runtime_snapshot_and_wait_outcome_recovered_roundtrip_snake_case_and_validate() {
    assert_eq!(
        serde_json::to_value(WaitOutcomeStatus::Recovered).unwrap(),
        json!("recovered")
    );

    let root = ThreadId::new("root");
    let child_approval = ThreadId::new("root/child-1");
    let child_compact = ThreadId::new("root/child-2");
    let child_create = ThreadId::new("root/child-3");
    let orphan_tid = ThreadId::new("root/orphan-9");

    let frozen = FrozenApprovalSnapshot {
        canonical_arguments: json!({"cmd": "rm -rf tmp"}),
        args_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        target_scope: Some("shell:/workspace".to_string()),
        policy_version: "pol-v2".to_string(),
        approval_deadline: LogicalTime::from_millis(50_000),
        on_reject: ApprovalRejectionAction::ReturnToModel,
        metadata: BTreeMap::from([("tier".to_string(), json!("high"))]),
    };

    let rich_snapshot = RuntimeSnapshot {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new("sess-rich-restore"),
        runtime_incarnation: RuntimeIncarnation(3),
        last_logical_time: LogicalTime::from_millis(12_000),
        counters: IdCounters {
            next_operation_id: 50,
            next_run_id: 10,
            next_step_id: 20,
            next_entry_id: 30,
            next_thread_seq: 10,
            next_checkpoint_id: 8,
        },
        known_thread_ids: [
            root.clone(),
            child_approval.clone(),
            child_compact.clone(),
            child_create.clone(),
            orphan_tid.clone(),
        ]
        .into_iter()
        .collect(),
        threads: vec![
            ThreadSnapshot {
                leaf_id: Some(EntryId(10)),
                persisted_watermark: Some(EntryId(10)),
                system_prompt: Some(SystemPrompt::with_version("Root prompt", 2)),
                last_run_id: Some(RunId(1)),
                last_run_outcome: Some(RunOutcome::Settled {
                    final_entry_id: Some(EntryId(4)),
                }),
                pending_child_notices: vec![ChildNotice {
                    child_thread_id: child_approval.clone(),
                    child_status: ThreadStatus::Idle,
                    run_id: Some(RunId(2)),
                    outcome: Some(RunOutcome::Settled {
                        final_entry_id: Some(EntryId(8)),
                    }),
                    final_text: Some("done".to_string()),
                    completed_at: LogicalTime::from_millis(9_000),
                }],
                active_run: Some(ActiveRunSnapshot {
                    run_id: RunId(5),
                    step_id: StepId(9),
                    trigger_command_id: CommandId::new("cmd-root-wait"),
                    phase: RunPhase::AwaitTools,
                    attempt: 1,
                    overflow_compactions: 0,
                    has_in_flight_model: false,
                    run_timeout_remaining_ms: Some(45_000),
                    tool_batch: Some(ToolBatchSnapshot {
                        mode: BatchExecutionModeSnapshot::Sequential,
                        items: vec![ToolCallItemSnapshot {
                            call_index: 0,
                            call_id: ToolCallId::new("call-wait-1"),
                            tool_name: "wait_agents".to_string(),
                            raw_arguments: json!({"targets": ["root/child-1"]}),
                            read_only: true,
                            interrupts_run: false,
                            schema_version: Some("1.0".to_string()),
                            state: ToolCallItemStateSnapshot::WaitingAgents,
                        }],
                        interrupted_by_tool: None,
                        assistant_entry_id: Some(EntryId(9)),
                    }),
                    pending_steers: vec![QueuedUserInputSnapshot {
                        command_id: CommandId::new("cmd-steer-1"),
                        content: vec![ContentBlock::text("focus")],
                    }],
                    pending_follow_ups: vec![QueuedUserInputSnapshot {
                        command_id: CommandId::new("cmd-fu-1"),
                        content: vec![ContentBlock::text("summarize")],
                    }],
                }),
                active_wait: Some(ActiveWaitSnapshot {
                    source: WaitSourceSnapshot::ToolCall {
                        call_index: 0,
                        call_id: ToolCallId::new("call-wait-1"),
                        run_id: RunId(5),
                        step_id: StepId(9),
                        trigger_command_id: CommandId::new("cmd-root-wait"),
                    },
                    targets: vec![child_approval.clone()],
                    mode: WaitMode::All,
                    deadline: Some(LogicalTime::from_millis(60_000)),
                }),
                ..ThreadSnapshot::new(
                    root.clone(),
                    PersistenceMode::Durable,
                    ThreadStatus::WaitingAgents,
                )
            },
            ThreadSnapshot {
                parent_thread_id: Some(root.clone()),
                leaf_id: Some(EntryId(15)),
                persisted_watermark: Some(EntryId(15)),
                suppress_parent_notify: true,
                active_run: Some(ActiveRunSnapshot {
                    run_id: RunId(6),
                    step_id: StepId(11),
                    trigger_command_id: CommandId::new("cmd-child-appr"),
                    phase: RunPhase::AwaitTools,
                    attempt: 1,
                    overflow_compactions: 0,
                    has_in_flight_model: false,
                    run_timeout_remaining_ms: Some(30_000),
                    tool_batch: Some(ToolBatchSnapshot {
                        mode: BatchExecutionModeSnapshot::Shared,
                        items: vec![
                            ToolCallItemSnapshot {
                                call_index: 0,
                                call_id: ToolCallId::new("call-appr-1"),
                                tool_name: "shell".to_string(),
                                raw_arguments: json!({"cmd": "rm -rf tmp"}),
                                read_only: false,
                                interrupts_run: false,
                                schema_version: Some("1.0".to_string()),
                                state: ToolCallItemStateSnapshot::AwaitingApproval {
                                    operation_id: OperationId(21),
                                    spec: frozen.clone(),
                                },
                            },
                            ToolCallItemSnapshot {
                                call_index: 1,
                                call_id: ToolCallId::new("call-wal-appr"),
                                tool_name: "shell".to_string(),
                                raw_arguments: json!({"cmd": "rm -rf tmp"}),
                                read_only: false,
                                interrupts_run: false,
                                schema_version: Some("1.0".to_string()),
                                state: ToolCallItemStateSnapshot::AwaitingWalForApproval {
                                    operation_id: OperationId(22),
                                    required_watermark: EntryId(15),
                                    spec: frozen,
                                },
                            },
                            ToolCallItemSnapshot {
                                call_index: 2,
                                call_id: ToolCallId::new("call-done"),
                                tool_name: "read".to_string(),
                                raw_arguments: json!({"path": "a.rs"}),
                                read_only: true,
                                interrupts_run: false,
                                schema_version: None,
                                state: ToolCallItemStateSnapshot::Completed {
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
                ..ThreadSnapshot::new(
                    child_approval.clone(),
                    PersistenceMode::Durable,
                    ThreadStatus::WaitingApproval,
                )
            },
            ThreadSnapshot {
                parent_thread_id: Some(root.clone()),
                leaf_id: Some(EntryId(18)),
                persisted_watermark: Some(EntryId(18)),
                active_compaction: Some(ActiveCompactionSnapshot {
                    operation_id: OperationId(30),
                    source_leaf_id: EntryId(18),
                    context_hash:
                        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                            .to_string(),
                    reason: CompactionReason::Overflow,
                    trigger_command_id: None,
                    suspended_run: Some(ActiveRunSnapshot {
                        run_id: RunId(7),
                        step_id: StepId(12),
                        trigger_command_id: CommandId::new("cmd-ovf"),
                        phase: RunPhase::AwaitModel,
                        attempt: 1,
                        overflow_compactions: 0,
                        has_in_flight_model: false,
                        run_timeout_remaining_ms: None,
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
                ..ThreadSnapshot::new(
                    child_compact,
                    PersistenceMode::Durable,
                    ThreadStatus::Compacting,
                )
            },
            ThreadSnapshot {
                parent_thread_id: Some(root),
                pending_create: Some(PendingCreateSnapshot {
                    parent_thread_id: ThreadId::new("root"),
                    parent_run_id: RunId(5),
                    parent_step_id: StepId(9),
                    parent_call_id: ToolCallId::new("call-spawn-3"),
                    spawn_mode: SpawnMode::Fork,
                    queued_prompt: Some(PromptCommand::text(
                        CommandId::new("cmd-queued-create"),
                        child_create.clone(),
                        "opening task",
                    )),
                }),
                ..ThreadSnapshot::new(
                    child_create,
                    PersistenceMode::Durable,
                    ThreadStatus::PendingCreate,
                )
            },
        ],
        owner_fenced: false,
        pending_orphan_deletions: vec![orphan_tid],
    };

    rich_snapshot
        .validate()
        .expect("rich snapshot must validate cleanly");
    let snap_val = serde_json::to_value(&rich_snapshot).expect("serialize rich snapshot");
    assert_schema_keys_snake_case(&snap_val, "rich_snapshot");
    let snap_json = jcs_canonicalize(&rich_snapshot).expect("JCS rich snapshot");
    let reparsed = RuntimeSnapshot::from_json_str(&snap_json).expect("reparse rich snapshot");
    assert_eq!(reparsed, rich_snapshot);

    // Negative validation checks on new snapshot fields:
    let mut bad_run_id = rich_snapshot.clone();
    bad_run_id.threads[0].active_run.as_mut().unwrap().run_id = RunId(10); // == next_run_id
    assert_eq!(
        bad_run_id.validate().unwrap_err().code(),
        "corrupted_snapshot"
    );

    let mut bad_policy = rich_snapshot.clone();
    if let ToolCallItemStateSnapshot::AwaitingApproval { spec, .. } = &mut bad_policy.threads[1]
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
    }
    assert_eq!(
        bad_policy.validate().unwrap_err().code(),
        "corrupted_snapshot"
    );

    let mut bad_wait = rich_snapshot.clone();
    bad_wait.threads[0]
        .active_wait
        .as_mut()
        .unwrap()
        .targets
        .clear();
    assert_eq!(
        bad_wait.validate().unwrap_err().code(),
        "corrupted_snapshot"
    );

    let mut bad_orphan = rich_snapshot;
    bad_orphan.pending_orphan_deletions.push(ThreadId::new(" "));
    assert_eq!(
        bad_orphan.validate().unwrap_err().code(),
        "invalid_thread_id"
    );
}
