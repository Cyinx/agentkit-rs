use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, DurabilityClass,
    FollowUpCommand, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation,
    OperationError, OperationKind, OperationResult, PersistenceMode, PromptCommand, RunId,
    RunOutcome, RunPhase, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId,
    SideEffectStatus, SteerCommand, StepId, ThreadId, ThreadStatus, ToolAuthorizationDecision,
    ToolAuthorizationMode, ToolAuthorizationOutcome, ToolCall, ToolCallId, ToolFailureKind,
    ToolSpec, TranscriptEntryKind, jcs_sha256_value_hex,
};
use serde_json::{Value, json};

fn read_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn write_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn assistant_tool_call_response(calls: Vec<ToolCall>) -> ModelResponse {
    let content = calls
        .iter()
        .map(|c| ContentBlock::ToolUse {
            call_id: c.call_id.clone(),
            name: c.name.clone(),
            arguments: c.arguments.clone(),
            extra: BTreeMap::new(),
        })
        .collect();
    ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
        tool_calls: calls,
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

#[test]
fn authorize_tool_allow_with_rewrite_passes_canonical_args_to_run_tool_and_settles() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-auth-allow"));
    assert_eq!(
        config.tool_authorization_mode,
        ToolAuthorizationMode::Always
    );
    config.tools = vec![write_tool_spec("write_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("cmd-1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "write greeting",
    )))
    .expect("ingest prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let model_op1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert_eq!(model_op1.run_id, RunId(1));
    assert_eq!(model_op1.step_id, StepId(1));

    // Model calls write_file with raw unnormalized arguments.
    let call_id = ToolCallId::new("call_write_1");
    let raw_args = json!({"path": "./hello.txt", "content": "hi"});
    rt.ingest_result(OperationResult::model_ok(
        model_op1.runtime_incarnation,
        model_op1.operation_id,
        root.clone(),
        model_op1.run_id,
        model_op1.step_id,
        model_op1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: call_id.clone(),
            name: "write_file".to_string(),
            arguments: raw_args.clone(),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("ingest model tool call");

    // Runtime MUST emit Operation::AuthorizeTool first and MUST NOT emit RunTool yet!
    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth_op = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool before RunTool, got {other:?}"),
    };
    assert_eq!(auth_op.thread_id, root);
    assert_eq!(auth_op.run_id, RunId(1));
    assert_eq!(auth_op.step_id, StepId(1));
    assert_eq!(auth_op.call_id, call_id);
    assert_eq!(auth_op.tool_name, "write_file");
    assert_eq!(auth_op.raw_arguments, raw_args);

    // Host policy rewrites path to canonical sandbox path and signs with JCS SHA-256 args_hash.
    let rewritten = json!({"z_mode": "0644", "path": "/workspace/hello.txt", "content": "hi"});
    let expected_hash = jcs_sha256_value_hex(&rewritten).expect("jcs hash");
    let decision = ToolAuthorizationDecision::allow(rewritten.clone())
        .expect("build allow decision")
        .with_target_scope("workspace:/workspace/hello.txt")
        .with_policy_version("pol-v1");
    match &decision {
        ToolAuthorizationDecision::Allow { args_hash, .. } => {
            assert_eq!(args_hash, &expected_hash);
        }
        other => panic!("expected Allow, got {other:?}"),
    }

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        decision,
    ))
    .expect("ingest authorize allow");

    let s3 = rt.step(LogicalTime::from_millis(120)).expect("s3");
    assert!(s3.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolAuthorizationResolved {
                call_index: 0,
                call_id: cid,
                tool_name,
                decision: ToolAuthorizationOutcome::Allowed,
                args_hash: Some(h),
                ..
            } if cid == &call_id && tool_name == "write_file" && h == &expected_hash
        )
    }));

    // Runtime MUST forward the rewritten canonical arguments into Operation::RunTool.
    assert_eq!(s3.operations.len(), 1);
    let run_tool_op = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool after AuthorizeTool Allow, got {other:?}"),
    };
    assert_eq!(run_tool_op.call_id, call_id);
    assert_eq!(run_tool_op.tool_name, "write_file");
    assert_eq!(run_tool_op.canonical_arguments, rewritten);
    assert!(!run_tool_op.read_only);

    // Complete RunTool -> transcript gets paired ToolResult -> next RunModel emitted on StepId(2).
    rt.ingest_result(OperationResult::tool_ok(
        run_tool_op.runtime_incarnation,
        run_tool_op.operation_id,
        root.clone(),
        run_tool_op.run_id,
        run_tool_op.step_id,
        run_tool_op.call_id.clone(),
        json!({"bytes_written": 2}),
    ))
    .expect("ingest tool ok");

    let s4 = rt.step(LogicalTime::from_millis(130)).expect("s4");
    assert!(s4.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                call_id: cid,
                tool_name,
                is_error: false,
                side_effect_status: SideEffectStatus::Committed,
                error_code: None,
            } if cid == &call_id && tool_name == "write_file"
        )
    }));
    assert_eq!(s4.operations.len(), 1);
    let model_op2 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel, got {other:?}"),
    };
    assert_eq!(model_op2.run_id, RunId(1));
    assert_eq!(model_op2.step_id, StepId(2));
    assert_eq!(model_op2.attempt, 1);
    assert_eq!(model_op2.messages.len(), 3); // User, Assistant(ToolUse), Tool(ToolResult)
    assert_eq!(model_op2.messages[2].role, MessageRole::Tool);
    match &model_op2.messages[2].content[0] {
        ContentBlock::ToolResult {
            call_id: cid,
            content,
            is_error,
            ..
        } => {
            assert_eq!(cid, &call_id);
            assert_eq!(content, &json!({"bytes_written": 2}));
            assert!(!is_error);
        }
        other => panic!("expected ToolResult block, got {other:?}"),
    }

    // Final model response settles the Run cleanly.
    rt.ingest_result(OperationResult::model_ok(
        model_op2.runtime_incarnation,
        model_op2.operation_id,
        root.clone(),
        model_op2.run_id,
        model_op2.step_id,
        model_op2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "file written!",
        )),
    ))
    .expect("ingest final model");

    let s5 = rt.step(LogicalTime::from_millis(140)).expect("s5");
    assert!(s5.operations.is_empty());
    assert!(s5.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&prompt_cmd)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.entry_count, 4);
}

#[test]
fn authorize_tool_deny_and_tampered_args_hash_never_emit_run_tool_and_pair_none_side_effect_result()
{
    let mut config = RuntimeConfig::new(SessionId::new("sess-auth-deny"));
    config.tools = vec![write_tool_spec("shell"), read_tool_spec("read_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    // Case 1: Policy/Hook Deny never emits RunTool and returns 1 paired side_effect_status=None result.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run rm -rf",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    let call1 = ToolCallId::new("call_deny");
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: call1.clone(),
            name: "shell".to_string(),
            arguments: json!({"cmd": "rm -rf /"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth1 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::deny("blocked by before_tool hook").with_code("hook_denied"),
    ))
    .expect("ingest deny");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert!(
        !s3.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "Deny MUST NEVER emit RunTool"
    );
    assert!(s3.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                call_id,
                is_error: true,
                side_effect_status: SideEffectStatus::None,
                error_code: Some(code),
                ..
            } if call_id == &call1 && code == "hook_denied"
        )
    }));

    let m2 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel after deny, got {other:?}"),
    };
    let tool_msg = m2.messages.last().expect("tool result message");
    assert_eq!(tool_msg.role, MessageRole::Tool);
    match &tool_msg.content[0] {
        ContentBlock::ToolResult {
            call_id,
            content,
            is_error,
            extra,
        } => {
            assert_eq!(call_id, &call1);
            assert!(*is_error);
            assert_eq!(content["code"], "hook_denied");
            assert_eq!(content["side_effect_status"], "none");
            assert_eq!(extra.get("side_effect_status"), Some(&json!("none")));
        }
        other => panic!("expected ToolResult, got {other:?}"),
    }

    // Case 2: Tampered/mismatched JCS args_hash fails closed (never emits RunTool).
    let call2 = ToolCallId::new("call_bad_hash");
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: call2.clone(),
            name: "read_file".to_string(),
            arguments: json!({"path": "a.rs"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model 2 ok");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let auth2 = match &s4.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id.clone(),
        ToolAuthorizationDecision::Allow {
            canonical_arguments: json!({"path": "a.rs"}),
            args_hash: "0000000000000000000000000000000000000000000000000000000000000000"
                .to_string(),
            target_scope: None,
            policy_version: None,
            metadata: BTreeMap::new(),
        },
    ))
    .expect("ingest tampered allow");

    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(
        !s5.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "mismatched JCS args_hash MUST fail closed and never emit RunTool"
    );
    assert!(s5.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                call_id,
                is_error: true,
                side_effect_status: SideEffectStatus::None,
                error_code: Some(code),
                ..
            } if call_id == &call2 && code == "args_hash_mismatch"
        )
    }));
}

#[test]
fn skip_in_tests_mode_bypasses_authorize_tool_and_emits_run_tool_with_canonical_args() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-skip-auth"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![read_tool_spec("read_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read Cargo.toml",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("call_skip"),
            name: "read_file".to_string(),
            arguments: json!({"path": "Cargo.toml"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    match &s2.operations[0] {
        Operation::RunTool(op) => {
            assert_eq!(op.call_id, ToolCallId::new("call_skip"));
            assert_eq!(op.tool_name, "read_file");
            assert_eq!(op.canonical_arguments, json!({"path": "Cargo.toml"}));
            assert!(op.read_only);
        }
        other => panic!("expected direct RunTool in SkipInTests mode, got {other:?}"),
    }

    // Verify transcript has User + Assistant so far (ToolResult added only after RunTool finishes).
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.entry_count, 2);
    assert!(matches!(
        &view.transcript[1].kind,
        TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant
    ));
    let _ = Value::Null;
}

fn interrupting_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        // Deliberately `sequential: false` to prove `interrupts_run: true` implicitly forces sequential!
        sequential: false,
        interrupts_run: true,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn extract_tool_results_from_messages(
    messages: &[CanonicalMessage],
) -> Vec<(ToolCallId, Value, bool, String)> {
    messages
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .map(|m| match &m.content[0] {
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => (
                call_id.clone(),
                content.clone(),
                *is_error,
                extra
                    .get("side_effect_status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            ),
            other => panic!("expected ToolResult block, got {other:?}"),
        })
        .collect()
}

#[test]
fn sequential_batch_runs_strictly_in_call_order_even_when_mixed_with_shared_tools() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-seq-batch"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("write_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read, write, read",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Mixed batch: [shared, sequential, shared] => ENTIRE batch MUST run strictly sequentially!
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("c0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b.rs", "content": "x"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2: ONLY call 0 (c0) may be authorized!
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c0), got {other:?}"),
    };
    assert_eq!(auth0.call_id, ToolCallId::new("c0"));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitAuthorize)
    );

    // Authorize c0 -> ONLY RunTool(c0) emitted (still not touching c1 or c2).
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::allow(auth0.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth0");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 1);
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(c0), got {other:?}"),
    };
    assert_eq!(run0.call_id, ToolCallId::new("c0"));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitTools)
    );

    // Complete c0 -> NOW ONLY AuthorizeTool(c1) is emitted!
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"text": "alpha"}),
    ))
    .expect("tool0");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert_eq!(s4.operations.len(), 1);
    let auth1 = match &s4.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c1), got {other:?}"),
    };
    assert_eq!(auth1.call_id, ToolCallId::new("c1"));

    // Authorize + execute c1 -> NOW ONLY AuthorizeTool(c2) is emitted!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::allow(auth1.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth1");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert_eq!(s5.operations.len(), 1);
    let run1 = match &s5.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(c1), got {other:?}"),
    };
    assert_eq!(run1.call_id, ToolCallId::new("c1"));

    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        json!({"written": true}),
    ))
    .expect("tool1");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert_eq!(s6.operations.len(), 1);
    let auth2 = match &s6.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c2), got {other:?}"),
    };
    assert_eq!(auth2.call_id, ToolCallId::new("c2"));

    // Authorize + execute c2 -> commits all 3 in strict call order + dispatches StepId(2) RunModel!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id.clone(),
        ToolAuthorizationDecision::allow(auth2.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth2");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    let run2 = match &s7.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(c2), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run2.runtime_incarnation,
        run2.operation_id,
        root.clone(),
        run2.run_id,
        run2.step_id,
        run2.call_id.clone(),
        json!({"text": "x"}),
    ))
    .expect("tool2");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    let m2 = match &s8.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel, got {other:?}"),
    };
    let results = extract_tool_results_from_messages(&m2.messages);
    assert_eq!(
        results,
        vec![
            (
                ToolCallId::new("c0"),
                json!({"text": "alpha"}),
                false,
                "none".to_string()
            ),
            (
                ToolCallId::new("c1"),
                json!({"written": true}),
                false,
                "committed".to_string()
            ),
            (
                ToolCallId::new("c2"),
                json!({"text": "x"}),
                false,
                "none".to_string()
            ),
        ]
    );
}

#[test]
fn shared_batch_authorizes_and_completes_concurrently_out_of_order_with_call_index_and_commits_in_call_order()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-shared-batch"));
    config.tools = vec![read_tool_spec("read_file"), read_tool_spec("grep")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "inspect three files",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // All three calls are shared tools (`sequential: false, interrupts_run: false`).
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("s0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "secret.env"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s1"),
                name: "grep".to_string(),
                arguments: json!({"pattern": "TODO"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "README.md"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2: ALL THREE AuthorizeTool operations are emitted concurrently in one step!
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 3);
    let auth_ops: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();
    assert_eq!(auth_ops[0].call_id, ToolCallId::new("s0"));
    assert_eq!(auth_ops[1].call_id, ToolCallId::new("s1"));
    assert_eq!(auth_ops[2].call_id, ToolCallId::new("s2"));

    // Authorize s2 FIRST (Allow with rewritten path) -> immediately launches RunTool(s2)!
    let s2_rewritten = json!({"path": "/repo/README.md"});
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[2].runtime_incarnation,
        auth_ops[2].operation_id,
        root.clone(),
        auth_ops[2].run_id,
        auth_ops[2].step_id,
        auth_ops[2].call_id.clone(),
        ToolAuthorizationDecision::allow(s2_rewritten.clone()).unwrap(),
    ))
    .expect("auth s2");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 1);
    let run2 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(s2), got {other:?}"),
    };
    assert_eq!(run2.call_id, ToolCallId::new("s2"));
    assert_eq!(run2.canonical_arguments, s2_rewritten);

    // Next: s0 is DENIED (zero RunTool for s0) AND s1 is ALLOWED (launches RunTool(s1))!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[0].runtime_incarnation,
        auth_ops[0].operation_id,
        root.clone(),
        auth_ops[0].run_id,
        auth_ops[0].step_id,
        auth_ops[0].call_id.clone(),
        ToolAuthorizationDecision::deny("secret files blocked").with_code("policy_denied"),
    ))
    .expect("auth s0 deny");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[1].runtime_incarnation,
        auth_ops[1].operation_id,
        root.clone(),
        auth_ops[1].run_id,
        auth_ops[1].step_id,
        auth_ops[1].call_id.clone(),
        ToolAuthorizationDecision::allow(auth_ops[1].raw_arguments.clone()).unwrap(),
    ))
    .expect("auth s1 allow");

    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert_eq!(s4.operations.len(), 1);
    let run1 = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(s1) only, got {other:?}"),
    };
    assert_eq!(run1.call_id, ToolCallId::new("s1"));
    assert!(s4.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                call_id,
                is_error: true,
                side_effect_status: SideEffectStatus::None,
                error_code: Some(code),
                ..
            } if call_id == &ToolCallId::new("s0") && code == "policy_denied"
        )
    }));

    // Complete s2 OUT OF ORDER before s1!
    rt.ingest_result(OperationResult::tool_ok(
        run2.runtime_incarnation,
        run2.operation_id,
        root.clone(),
        run2.run_id,
        run2.step_id,
        run2.call_id.clone(),
        json!({"readme": "docs"}),
    ))
    .expect("tool s2 ok");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(s5.operations.is_empty());
    assert!(s5.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 2,
                call_id,
                is_error: false,
                side_effect_status: SideEffectStatus::None,
                error_code: None,
                ..
            } if call_id == &ToolCallId::new("s2")
        )
    }));
    // Transcript MUST NOT prematurely commit out-of-order tool results before batch completes!
    assert_eq!(rt.inspect_thread(&root).unwrap().entry_count, 2);

    // Complete s1 last -> completion event carries call_index = 1, and transcript commits [s0, s1, s2]!
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        json!({"matches": 3}),
    ))
    .expect("tool s1 ok");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert!(s6.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 1,
                call_id,
                is_error: false,
                side_effect_status: SideEffectStatus::None,
                error_code: None,
                ..
            } if call_id == &ToolCallId::new("s1")
        )
    }));

    // Transcript entries 3, 4, 5 MUST strictly match assistant call order [s0, s1, s2]!
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.entry_count, 5);
    let m2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel, got {other:?}"),
    };
    let committed_ids: Vec<ToolCallId> = extract_tool_results_from_messages(&m2.messages)
        .into_iter()
        .map(|(cid, _, _, _)| cid)
        .collect();
    assert_eq!(
        committed_ids,
        vec![
            ToolCallId::new("s0"),
            ToolCallId::new("s1"),
            ToolCallId::new("s2"),
        ]
    );
}

#[test]
fn unknown_tool_malformed_args_duplicate_call_id_auth_error_and_tool_panic_never_deadlock_batch() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-defensive-errors"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("shell")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "trigger all failure modes",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Single batch mixing ALL edge cases in one turn:
    // 0: unknown tool -> zero ops, error(unknown_tool, None)
    // 1: malformed args (string instead of JSON object) -> zero ops, error(malformed_arguments, None)
    // 2: valid read_file (call_id = "dup_id") -> AuthorizeTool returns worker_panic -> zero RunTool, error(worker_panic, None)
    // 3: duplicate call_id = "dup_id" -> zero ops, error(duplicate_tool_call_id, None)
    // 4: valid shell (call_id = "call_panic") -> Allow -> RunTool panics -> error(worker_panic, Unknown)
    // 5: valid read_file (call_id = "call_bad_rewrite") -> Allow rewrites args to non-object -> fail closed, error(malformed_arguments, None)
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("call_unknown"),
                name: "does_not_exist".to_string(),
                arguments: json!({"a": 1}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call_malformed"),
                name: "read_file".to_string(),
                arguments: json!("{not valid json object"),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("dup_id"),
                name: "read_file".to_string(),
                arguments: json!({"path": "ok.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("dup_id"),
                name: "read_file".to_string(),
                arguments: json!({"path": "second.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call_panic"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "boom"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call_bad_rewrite"),
                name: "read_file".to_string(),
                arguments: json!({"path": "good.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2: items 0 & 1 settle immediately with zero ops; item 2 emits AuthorizeTool("dup_id")!
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth2 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool for index 2, got {other:?}"),
    };
    assert_eq!(auth2.call_id, ToolCallId::new("dup_id"));

    // Item 2 authorizer panics -> zero RunTool; item 3 (duplicate) settles immediately; item 4 emits AuthorizeTool("call_panic")!
    rt.ingest_result(OperationResult::authorize_tool_err(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id.clone(),
        OperationError::worker_panic(
            OperationKind::AuthorizeTool,
            "authorizer panicked",
            SideEffectStatus::None,
        ),
    ))
    .expect("auth2 panic");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 1);
    let auth4 = match &s3.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool for index 4, got {other:?}"),
    };
    assert_eq!(auth4.call_id, ToolCallId::new("call_panic"));

    // Allow item 4 -> RunTool("call_panic") -> tool worker panics!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth4.runtime_incarnation,
        auth4.operation_id,
        root.clone(),
        auth4.run_id,
        auth4.step_id,
        auth4.call_id.clone(),
        ToolAuthorizationDecision::allow(auth4.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth4 allow");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let run4 = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool for call_panic, got {other:?}"),
    };

    rt.ingest_result(OperationResult::tool_err(
        run4.runtime_incarnation,
        run4.operation_id,
        root.clone(),
        run4.run_id,
        run4.step_id,
        run4.call_id.clone(),
        OperationError::worker_panic(
            OperationKind::RunTool,
            "tool worker panicked",
            SideEffectStatus::Unknown,
        ),
    ))
    .expect("tool4 panic");

    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert_eq!(s5.operations.len(), 1);
    let auth5 = match &s5.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool for index 5, got {other:?}"),
    };
    assert_eq!(auth5.call_id, ToolCallId::new("call_bad_rewrite"));

    // Item 5 authorizer rewrites args to a JSON array (invalid non-object) with matching JCS hash -> fail closed!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth5.runtime_incarnation,
        auth5.operation_id,
        root.clone(),
        auth5.run_id,
        auth5.step_id,
        auth5.call_id.clone(),
        ToolAuthorizationDecision::allow(json!(["not", "an", "object"])).unwrap(),
    ))
    .expect("auth5 bad rewrite");

    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    // Batch MUST finish without deadlock and emit next RunModel with all 6 paired error tool results!
    assert_eq!(s6.operations.len(), 1);
    let m2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel after all 6 failed calls, got {other:?}"),
    };

    let tool_results = extract_tool_results_from_messages(&m2.messages);
    assert_eq!(tool_results.len(), 6);

    let summary: Vec<(String, String, bool, String)> = tool_results
        .into_iter()
        .map(|(cid, content, is_err, se)| {
            (
                cid.0,
                content["code"].as_str().unwrap_or("").to_string(),
                is_err,
                se,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (
                "call_unknown".to_string(),
                "unknown_tool".to_string(),
                true,
                "none".to_string()
            ),
            (
                "call_malformed".to_string(),
                "malformed_arguments".to_string(),
                true,
                "none".to_string()
            ),
            (
                "dup_id".to_string(),
                "worker_panic".to_string(),
                true,
                "none".to_string()
            ),
            (
                "dup_id".to_string(),
                "duplicate_tool_call_id".to_string(),
                true,
                "none".to_string()
            ),
            (
                "call_panic".to_string(),
                "worker_panic".to_string(),
                true,
                "unknown".to_string()
            ),
            (
                "call_bad_rewrite".to_string(),
                "malformed_arguments".to_string(),
                true,
                "none".to_string()
            ),
        ]
    );
}

#[test]
fn run_interrupting_tool_is_implicitly_sequential_settles_waiting_input_and_resumes_on_new_prompt()
{
    let mut config = RuntimeConfig::new(SessionId::new("sess-interrupting"));
    config.tools = vec![
        read_tool_spec("read_file"),
        interrupting_tool_spec("ask_user"),
    ];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let cmd1 = CommandId::new("prompt-1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "deploy the release",
    )))
    .expect("prompt 1");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Batch mixes shared read_file + ask_user (interrupts_run=true, sequential=false) + trailing read_file.
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("t0_read"),
                name: "read_file".to_string(),
                arguments: json!({"path": "Cargo.toml"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1_ask"),
                name: "ask_user".to_string(),
                arguments: json!({"question": "Deploy to prod?"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t2_trailing"),
                name: "read_file".to_string(),
                arguments: json!({"path": "CHANGELOG.md"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Because ask_user has interrupts_run=true, batch is IMPLICITLY sequential -> ONLY t0_read authorized first!
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0_read), got {other:?}"),
    };
    assert_eq!(auth0.call_id, ToolCallId::new("t0_read"));

    // Allow + run t0_read.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::allow(auth0.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth0");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t0_read), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"version": "1.0.0"}),
    ))
    .expect("tool0");

    // Now ONLY ask_user (t1_ask) is authorized!
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert_eq!(s4.operations.len(), 1);
    let auth1 = match &s4.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t1_ask), got {other:?}"),
    };
    assert_eq!(auth1.call_id, ToolCallId::new("t1_ask"));

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::allow(auth1.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth1");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let run1 = match &s5.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t1_ask), got {other:?}"),
    };

    // ask_user completes CLEANLY -> NO next RunModel, t2_trailing skipped with paired None result,
    // Run settles with InputRequired and Thread enters WaitingInput!
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        json!({"status": "prompted_user", "question": "Deploy to prod?"}),
    ))
    .expect("ask_user ok");

    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert!(
        s6.operations.is_empty(),
        "clean RunInterruptingTool completion MUST NOT emit RunModel or run trailing tools, got {:?}",
        s6.operations
    );
    assert!(s6.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&cmd1)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::InputRequired {
                        final_entry_id: Some(_)
                    }
                }
            )
    }));

    let waiting_view = rt.inspect_thread(&root).unwrap();
    assert_eq!(waiting_view.status, ThreadStatus::WaitingInput);
    assert_eq!(waiting_view.active_run_id, None);
    assert_eq!(waiting_view.run_phase, None);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    // Transcript has User + Assistant + 3 paired ToolResults (t0, t1, t2 skipped).
    assert_eq!(waiting_view.entry_count, 5);

    // Non-Prompt mid-run commands must be rejected while WaitingInput.
    assert!(
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand {
            command_id: CommandId::new("bad-steer"),
            thread_id: root.clone(),
            content: vec![ContentBlock::text("nope")],
        }))
        .is_err()
    );
    assert!(
        rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand {
            command_id: CommandId::new("bad-fu"),
            thread_id: root.clone(),
            content: vec![ContentBlock::text("nope")],
        }))
        .is_err()
    );

    // User answers via a fresh Prompt -> starts RunId(2) with complete paired transcript!
    let cmd2 = CommandId::new("prompt-2");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd2.clone(),
        root.clone(),
        "Yes, deploy to prod",
    )))
    .expect("prompt admitted from WaitingInput");

    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    let m2 = match &s7.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel for resumed prompt, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(2));
    assert_eq!(m2.messages.len(), 6); // User1, Assistant1, Tool(t0), Tool(t1), Tool(t2 skipped), User2
    let tool_results = extract_tool_results_from_messages(&m2.messages);
    assert_eq!(tool_results.len(), 3);
    assert!(!tool_results[0].2);
    assert!(!tool_results[1].2);
    assert!(tool_results[2].2);
    assert_eq!(
        tool_results[2].1["code"],
        "skipped_by_run_interrupting_tool"
    );
    assert_eq!(tool_results[2].3, "none");

    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "Deployed to prod!",
        )),
    ))
    .expect("final model ok");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    assert!(s8.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&cmd2)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
}

#[test]
fn run_interrupting_tool_error_or_deny_flows_back_to_model_instead_of_waiting_input() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-interrupting-err"));
    config.tools = vec![interrupting_tool_spec("ask_user")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "clarify requirements",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Step 1: ask_user returns a Tool Execution Error -> MUST flow back to model (not WaitingInput!).
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("ask_err"),
            name: "ask_user".to_string(),
            arguments: json!({"question": ""}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model 1");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth1 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::allow(auth1.raw_arguments.clone()).unwrap(),
    ))
    .expect("auth 1");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run1 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };

    rt.ingest_result(OperationResult::tool_err(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        OperationError::tool(
            ToolFailureKind::MalformedArguments,
            "question must not be empty",
            SideEffectStatus::None,
        ),
    ))
    .expect("tool err");

    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running,
        "RunInterruptingTool error must NOT settle into WaitingInput"
    );
    assert_eq!(s4.operations.len(), 1);
    let m2 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel so model can self-correct, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));

    // Step 2: ask_user is DENIED by AuthorizeTool -> also flows back to model instead of WaitingInput!
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("ask_denied"),
            name: "ask_user".to_string(),
            arguments: json!({"question": "secret?"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model 2");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let auth2 = match &s5.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool 2, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id.clone(),
        ToolAuthorizationDecision::deny("headless mode denies ask_user"),
    ))
    .expect("auth 2 deny");

    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    assert!(matches!(s6.operations[0], Operation::RunModel(_)));
}

#[test]
fn same_tick_tool_result_and_abort_preserves_known_result_and_honestly_classifies_remaining_tools()
{
    let mut config = RuntimeConfig::new(SessionId::new("sess-same-tick-race"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("write_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    // Part A: Shared batch with 3 calls:
    //   c0: RunTool in flight -> completes on SAME tick as Abort!
    //   c1: RunTool in flight -> NOT completed -> Cancel(RunTool) + side_effect_status = Unknown!
    //   c2: AuthorizeTool in flight -> NOT completed -> Cancel(AuthorizeTool) + side_effect_status = None!
    let p1 = CommandId::new("p-race-shared");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        p1.clone(),
        root.clone(),
        "run 3 shared tools",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("c0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "0.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "read_file".to_string(),
                arguments: json!({"path": "1.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "2.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 3);
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|o| match o {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();

    // Allow c0 and c1 so they start RunTool; leave c2 still in AuthorizeTool!
    for idx in [0, 1] {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auths[idx].runtime_incarnation,
            auths[idx].operation_id,
            root.clone(),
            auths[idx].run_id,
            auths[idx].step_id,
            auths[idx].call_id.clone(),
            ToolAuthorizationDecision::allow(auths[idx].raw_arguments.clone()).unwrap(),
        ))
        .expect("allow");
    }
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 2);
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool 0, got {other:?}"),
    };
    let run1 = match &s3.operations[1] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool 1, got {other:?}"),
    };

    // SAME TICK RACE: ingest Abort FIRST and ToolResult(c0) SECOND before stepping,
    // verifying Phase 3 (ToolResult) STILL strictly precedes Phase 4 (Abort)!
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-same-tick"),
        thread_id: root.clone(),
        reason: Some("user cancelled mid-batch".to_string()),
    }))
    .expect("ingest abort");
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"exact_known_content": "preserved!"}),
    ))
    .expect("ingest c0 result in same tick");

    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4 race step");

    // Cancel MUST be emitted for run1 (RunTool) and auths[2] (AuthorizeTool), NEVER for run0!
    let cancelled_targets: Vec<_> = s4
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::Cancel(c) => Some((c.target_operation_id, c.target_operation_kind)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cancelled_targets,
        vec![
            (run1.operation_id, OperationKind::RunTool),
            (auths[2].operation_id, OperationKind::AuthorizeTool),
        ]
    );
    assert!(
        !s4.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(_)))
    );

    // RunSettled MUST be Aborted with SideEffectStatus::Unknown (because run1 was started & unreturned).
    assert!(s4.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&p1)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        reason,
                        side_effect_status: SideEffectStatus::Unknown,
                    }
                } if reason.as_deref() == Some("user cancelled mid-batch")
            )
    }));

    // Verify ALL 3 paired tool results are committed in strict call order [c0, c1, c2]:
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.entry_count, 5); // User + Assistant + 3 ToolResults
    let committed_messages: Vec<CanonicalMessage> = view
        .transcript
        .iter()
        .filter_map(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => Some(message.clone()),
            _ => None,
        })
        .collect();
    let results = extract_tool_results_from_messages(&committed_messages);
    assert_eq!(results.len(), 3);
    // c0: exact known result preserved!
    assert_eq!(results[0].0, ToolCallId::new("c0"));
    assert_eq!(results[0].1, json!({"exact_known_content": "preserved!"}));
    assert!(!results[0].2);
    assert_eq!(results[0].3, "none");
    // c1: started RunTool -> Unknown!
    assert_eq!(results[1].0, ToolCallId::new("c1"));
    assert!(results[1].2);
    assert_eq!(results[1].1["code"], "aborted");
    assert_eq!(results[1].3, "unknown");
    // c2: in-flight AuthorizeTool -> None!
    assert_eq!(results[2].0, ToolCallId::new("c2"));
    assert!(results[2].2);
    assert_eq!(results[2].1["code"], "aborted");
    assert_eq!(results[2].3, "none");

    // Late receipts for cancelled c1 (RunTool) and c2 (AuthorizeTool) are idempotently ignored.
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        json!({"late": true}),
    ))
    .expect("late tool1");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[2].runtime_incarnation,
        auths[2].operation_id,
        root.clone(),
        auths[2].run_id,
        auths[2].step_id,
        auths[2].call_id.clone(),
        ToolAuthorizationDecision::allow(auths[2].raw_arguments.clone()).unwrap(),
    ))
    .expect("late auth2");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5 late");
    assert!(s5.operations.is_empty());
    let late_count = s5
        .events
        .iter()
        .filter(|ev| {
            ev.durability == DurabilityClass::Diagnostic
                && matches!(
                    ev.payload,
                    RuntimeEventPayload::IgnoredOperationResult {
                        reason: IgnoredResultReason::Late,
                        ..
                    }
                )
        })
        .count();
    assert_eq!(late_count, 2);
    assert_eq!(rt.inspect_thread(&root).unwrap().entry_count, 5);

    // Part B: Sequential batch where c0 finishes in Phase 3 on the SAME tick as Abort
    // while c1 is still Pending (never started) => zero Cancel ops, c1 side_effect_status = None!
    let p2 = CommandId::new("p-race-seq");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        p2.clone(),
        root.clone(),
        "sequential race",
    )))
    .expect("prompt 2");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let m2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 2, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("seq0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("seq1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b.rs", "content": "never"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model 2 ok");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    let seq_auth0 = match &s7.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(seq0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        seq_auth0.runtime_incarnation,
        seq_auth0.operation_id,
        root.clone(),
        seq_auth0.run_id,
        seq_auth0.step_id,
        seq_auth0.call_id.clone(),
        ToolAuthorizationDecision::allow(seq_auth0.raw_arguments.clone()).unwrap(),
    ))
    .expect("seq auth0");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    let seq_run0 = match &s8.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(seq0), got {other:?}"),
    };

    // Same tick: seq0 completes AND Abort arrives while seq1 is unstarted (Pending).
    rt.ingest_result(OperationResult::tool_ok(
        seq_run0.runtime_incarnation,
        seq_run0.operation_id,
        root.clone(),
        seq_run0.run_id,
        seq_run0.step_id,
        seq_run0.call_id.clone(),
        json!({"ok": "seq0-done"}),
    ))
    .expect("seq0 ok");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-seq"),
        thread_id: root.clone(),
        reason: Some("stop before write".to_string()),
    }))
    .expect("abort seq");

    let s9 = rt.step(LogicalTime::from_millis(90)).expect("s9");
    assert!(
        s9.operations.is_empty(),
        "zero Cancel ops needed when seq0 finished in Phase 3 and seq1 never started"
    );
    assert!(s9.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&p2)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            )
    }));
}

#[test]
fn run_timeout_mid_tool_batch_cancels_active_ops_and_commits_honest_paired_results() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-tool-timeout"));
    config.run_timeout_ms = Some(100);
    config.tools = vec![read_tool_spec("read_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(1_000)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-to"),
        root.clone(),
        "slow tools",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(1_000)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("to_0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("to_1"),
                name: "read_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(1_020)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool 0, got {other:?}"),
    };
    let auth1 = match &s2.operations[1] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool 1, got {other:?}"),
    };
    // Allow only to_0 so to_0 is in RunTool while to_1 stays in AuthorizeTool.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::allow(auth0.raw_arguments.clone()).unwrap(),
    ))
    .expect("allow to_0");
    let s3 = rt.step(LogicalTime::from_millis(1_030)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool 0, got {other:?}"),
    };
    assert_eq!(s3.next_wakeup, Some(LogicalTime::from_millis(1_100)));

    // At exact run_deadline (1100 == 1100): both ops cancelled, paired results committed, Thread Errored!
    let s4 = rt
        .step(LogicalTime::from_millis(1_100))
        .expect("s4 timeout");
    let cancelled: Vec<_> = s4
        .operations
        .iter()
        .filter_map(|o| match o {
            Operation::Cancel(c) => Some((c.target_operation_id, c.target_operation_kind)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cancelled,
        vec![
            (run0.operation_id, OperationKind::RunTool),
            (auth1.operation_id, OperationKind::AuthorizeTool),
        ]
    );
    assert!(s4.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Failed { error }
            } if error.code == "timeout" && error.side_effect_status == SideEffectStatus::Unknown
        )
    }));
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Errored);
    assert_eq!(view.entry_count, 4); // User + Assistant + 2 paired timeout ToolResults
}

#[test]
fn shared_batch_duplicate_call_id_and_all_invalid_batch_and_tool_protocol_errors() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-shared-dup-proto"));
    config.tools = vec![read_tool_spec("read_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    // 1. All-invalid batch ([unknown, malformed]) settles immediately in 1 step and dispatches next RunModel!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "bad calls only",
    )))
    .expect("prompt 1");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 1, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("u1"),
                name: "ghost_tool".to_string(),
                arguments: json!({}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("m1"),
                name: "read_file".to_string(),
                arguments: Value::Null,
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model 1 ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let m2 = match &s2.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected immediate next RunModel, got {other:?}"),
    };
    assert_eq!(extract_tool_results_from_messages(&m2.messages).len(), 2);

    // 2. Shared batch with duplicate ToolCallId: first executes, second immediately errors, protocol checks enforced.
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("dup_shared"),
                name: "read_file".to_string(),
                arguments: json!({"path": "first.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("dup_shared"),
                name: "read_file".to_string(),
                arguments: json!({"path": "second.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model 2 ok");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    // Only ONE AuthorizeTool emitted for index 0; index 1 already completed as duplicate_tool_call_id!
    assert_eq!(s3.operations.len(), 1);
    let auth0 = match &s3.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected single AuthorizeTool, got {other:?}"),
    };
    assert!(s3.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 1,
                call_id,
                is_error: true,
                side_effect_status: SideEffectStatus::None,
                error_code: Some(code),
                ..
            } if call_id == &ToolCallId::new("dup_shared") && code == "duplicate_tool_call_id"
        )
    }));

    // Protocol error: wrong_kind (RunTool payload for AuthorizeTool op) -> CoreError!
    let wrong_kind = rt
        .ingest_result(OperationResult::tool_ok(
            auth0.runtime_incarnation,
            auth0.operation_id,
            root.clone(),
            auth0.run_id,
            auth0.step_id,
            auth0.call_id.clone(),
            json!({}),
        ))
        .expect_err("wrong_kind must fail");
    assert_eq!(wrong_kind.code(), "wrong_kind");

    // Protocol error: mismatched_call_id -> CoreError!
    let bad_call_id = rt
        .ingest_result(OperationResult::authorize_tool_ok(
            auth0.runtime_incarnation,
            auth0.operation_id,
            root.clone(),
            auth0.run_id,
            auth0.step_id,
            ToolCallId::new("wrong_call_id"),
            ToolAuthorizationDecision::allow(auth0.raw_arguments.clone()).unwrap(),
        ))
        .expect_err("mismatched_call_id must fail");
    assert_eq!(bad_call_id.code(), "mismatched_call_id");

    // Valid allow + RunTool -> both results committed in order [0: ok, 1: duplicate].
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::allow(auth0.raw_arguments.clone()).unwrap(),
    ))
    .expect("valid allow");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let run0 = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };
    let ok_tool_res = OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"ok": "first"}),
    );
    rt.ingest_result(ok_tool_res.clone()).expect("tool0 ok");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let m3 = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 3, got {other:?}"),
    };
    let all_tool_results = extract_tool_results_from_messages(&m3.messages);
    assert_eq!(all_tool_results.len(), 4); // 2 from batch 1 + 2 from batch 2
    assert!(!all_tool_results[2].2);
    assert_eq!(all_tool_results[2].1, json!({"ok": "first"}));
    assert!(all_tool_results[3].2);
    assert_eq!(all_tool_results[3].1["code"], "duplicate_tool_call_id");

    // Duplicate ToolResult receipt is idempotently ignored as Duplicate async race.
    rt.ingest_result(ok_tool_res)
        .expect("duplicate accepted as race");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6 dup");
    assert!(s6.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: IgnoredResultReason::Duplicate,
                    ..
                }
            )
    }));
}
