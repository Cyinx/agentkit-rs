use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome,
    AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, CoreError, DurabilityClass,
    IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation, OperationKind,
    OperationResult, OperationResultPayload, PersistenceMode, PromptCommand,
    ResolveApprovalCommand, RunId, RunOutcome, RunPhase, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, RuntimeIncarnation, SessionId, SideEffectStatus, StepId, ThreadId,
    ThreadStatus, ToolAuthorizationDecision, ToolAuthorizationOutcome, ToolCall, ToolCallId,
    ToolOperationResult, ToolSpec, jcs_sha256_value_hex,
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
        schema_version: Some("2.1".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn extract_tool_results(messages: &[CanonicalMessage]) -> Vec<(ToolCallId, Value, bool, String)> {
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
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect()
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
fn require_approval_freezes_binding_fields_enters_waiting_approval_and_resolves_approve_to_settled()
{
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-basic"));
    config.tools = vec![write_tool_spec("shell")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("cmd-prompt");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "run cargo test",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    let call_id = ToolCallId::new("call_shell_1");
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: call_id.clone(),
            name: "shell".to_string(),
            arguments: json!({"cmd": "cargo test", "cwd": "."}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    let auth_op = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };

    // Host policy canonicalizes/rewrites args BEFORE approval freezes them.
    let canonical_args = json!({"cwd": "/workspace/repo", "cmd": "cargo test --locked"});
    let expected_hash = jcs_sha256_value_hex(&canonical_args).expect("jcs hash");
    let decision = ToolAuthorizationDecision::require_approval(canonical_args.clone(), "pol-v2")
        .expect("require_approval")
        .with_target_scope("shell:/workspace/repo")
        .with_approval_timeout_ms(60_000)
        .with_metadata("risk", json!("high"));

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        decision,
    ))
    .expect("ingest require_approval");

    let s3 = rt.step(LogicalTime::from_millis(120)).expect("s3");
    assert_eq!(s3.operations.len(), 1);
    let req_op = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected Operation::RequestApproval, got {other:?}"),
    };
    assert_eq!(req_op.runtime_incarnation, RuntimeIncarnation::INITIAL);
    assert_eq!(req_op.thread_id, root);
    assert_eq!(req_op.run_id, RunId(1));
    assert_eq!(req_op.step_id, StepId(1));
    assert_eq!(req_op.call_id, call_id);
    assert_eq!(req_op.tool_name, "shell");
    assert_eq!(req_op.canonical_arguments, canonical_args);
    assert_eq!(req_op.args_hash, expected_hash);
    assert_eq!(req_op.schema_version.as_deref(), Some("2.1"));
    assert_eq!(
        req_op.target_scope.as_deref(),
        Some("shell:/workspace/repo")
    );
    assert_eq!(req_op.policy_version, "pol-v2");
    assert_eq!(req_op.approval_deadline, LogicalTime::from_millis(60_120));
    assert_eq!(req_op.metadata.get("risk"), Some(&json!("high")));
    assert_eq!(s3.next_wakeup, Some(LogicalTime::from_millis(60_120)));

    // Verify authoritative events: ToolAuthorizationResolved(ApprovalRequired) + ApprovalRequested.
    assert!(s3.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolAuthorizationResolved {
                call_index: 0,
                call_id: cid,
                decision: ToolAuthorizationOutcome::ApprovalRequired,
                args_hash: Some(h),
                ..
            } if cid == &call_id && h == &expected_hash
        )
    }));
    assert!(s3.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && matches!(
                &ev.payload,
                RuntimeEventPayload::ApprovalRequested {
                    operation_id,
                    call_index: 0,
                    call_id: cid,
                    args_hash,
                    policy_version,
                    approval_deadline,
                    ..
                } if *operation_id == req_op.operation_id
                    && cid == &call_id
                    && args_hash == &expected_hash
                    && policy_version == "pol-v2"
                    && *approval_deadline == LogicalTime::from_millis(60_120)
            )
    }));

    // Verify ThreadView & GraphView reflect first-class WaitingApproval + released slot!
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::WaitingApproval);
    assert_eq!(view.run_phase, None);
    assert_eq!(view.active_run_id, Some(RunId(1)));
    assert_eq!(view.pending_approvals.len(), 1);
    assert_eq!(view.pending_approvals[0].operation_id, req_op.operation_id);
    assert_eq!(view.pending_approvals[0].args_hash, expected_hash);
    assert_eq!(rt.pending_approvals().len(), 1);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // Human approves exclusively via RuntimeCommand::ResolveApproval!
    let approve_cmd = CommandId::new("cmd-approve-1");
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: approve_cmd.clone(),
        thread_id: root.clone(),
        runtime_incarnation: req_op.runtime_incarnation,
        operation_id: req_op.operation_id,
        call_id: req_op.call_id.clone(),
        args_hash: req_op.args_hash.clone(),
        policy_version: req_op.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: Some("reviewed command".to_string()),
    }))
    .expect("ingest resolve approval");

    let s4 = rt.step(LogicalTime::from_millis(200)).expect("s4");
    assert!(s4.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&approve_cmd)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: 0,
                    call_id: cid,
                    outcome: ApprovalResolutionOutcome::Approved,
                    reason: Some(r),
                    ..
                } if *operation_id == req_op.operation_id
                    && cid == &call_id
                    && r == "reviewed command"
            )
    }));
    assert_eq!(s4.operations.len(), 1);
    let run_tool = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool after approval, got {other:?}"),
    };
    assert_eq!(run_tool.call_id, call_id);
    assert_eq!(run_tool.tool_name, "shell");
    assert_eq!(run_tool.canonical_arguments, canonical_args);
    assert!(!run_tool.read_only);

    let running_view = rt.inspect_thread(&root).unwrap();
    assert_eq!(running_view.status, ThreadStatus::Running);
    assert_eq!(running_view.run_phase, Some(RunPhase::AwaitTools));
    assert!(running_view.pending_approvals.is_empty());
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Complete RunTool -> next RunModel -> Settled.
    rt.ingest_result(OperationResult::tool_ok(
        run_tool.runtime_incarnation,
        run_tool.operation_id,
        root.clone(),
        run_tool.run_id,
        run_tool.step_id,
        run_tool.call_id.clone(),
        json!({"exit_code": 0}),
    ))
    .expect("tool ok");

    let s5 = rt.step(LogicalTime::from_millis(250)).expect("s5");
    assert!(s5.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::ToolCallCompleted {
                call_index: 0,
                is_error: false,
                side_effect_status: SideEffectStatus::Committed,
                ..
            }
        )
    }));
    let m2 = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    assert_eq!(m2.step_id, StepId(2));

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
            "tests passed",
        )),
    ))
    .expect("model 2 ok");

    let s6 = rt.step(LogicalTime::from_millis(300)).expect("s6");
    assert!(s6.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&prompt_cmd)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
}

// ---------------------------------------------------------------------------
// Slice 2: Sole Entry & Anti-Bypass Validation
// ---------------------------------------------------------------------------

#[test]
fn request_approval_has_no_operation_result_and_resolve_approval_rejects_all_mismatches_and_rewrites()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-anti-bypass"));
    config.tools = vec![write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    // Start Run -> AuthorizeTool -> RequireApproval.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run shell",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    let call_id = ToolCallId::new("c_bypass");
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: call_id.clone(),
            name: "shell".to_string(),
            arguments: json!({"cmd": "ls"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    let auth_op = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };

    let frozen_args = json!({"cmd": "ls -la"});
    let decision = ToolAuthorizationDecision::require_approval(frozen_args.clone(), "pol-v5")
        .expect("require_approval")
        .with_approval_timeout_ms(10_000);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        decision,
    ))
    .expect("auth ok");
    let s3 = rt.step(LogicalTime::from_millis(120)).expect("s3");
    let req_op = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };

    // 1. ADR-0003: Feeding ANY OperationResult targeting RequestApproval's OperationId MUST fail!
    let forged_tool_res = OperationResult::tool_ok(
        req_op.runtime_incarnation,
        req_op.operation_id,
        root.clone(),
        req_op.run_id,
        req_op.step_id,
        req_op.call_id.clone(),
        json!({"forged": true}),
    );
    let err = rt
        .ingest_result(forged_tool_res)
        .expect_err("OperationResult for RequestApproval must be rejected");
    assert!(matches!(
        err,
        CoreError::WrongOperationKind {
            operation_id,
            expected: OperationKind::RequestApproval,
            actual: OperationKind::RunTool,
        } if operation_id == req_op.operation_id
    ));

    // Constructing an OperationResult with operation_kind = RequestApproval also fails!
    let forged_kind_res = OperationResult {
        runtime_incarnation: req_op.runtime_incarnation,
        operation_id: req_op.operation_id,
        operation_kind: OperationKind::RequestApproval,
        thread_id: root.clone(),
        run_id: Some(req_op.run_id),
        step_id: Some(req_op.step_id),
        call_id: Some(req_op.call_id.clone()),
        attempt: None,
        payload: OperationResultPayload::RunTool(ToolOperationResult {
            outcome: Ok(json!({})),
        }),
    };
    assert!(matches!(
        rt.ingest_result(forged_kind_res),
        Err(CoreError::WrongOperationKind { .. })
    ));

    // 2. Wire-level argument smuggling on ResolveApprovalCommand is structurally rejected by serde!
    let smuggled_json = json!({
        "kind": "resolve_approval",
        "command_id": "cmd-smuggle",
        "thread_id": "root",
        "runtime_incarnation": 1,
        "operation_id": req_op.operation_id.0,
        "call_id": req_op.call_id.0,
        "args_hash": req_op.args_hash,
        "policy_version": req_op.policy_version,
        "decision": "approve",
        "canonical_arguments": {"cmd": "rm -rf /"}
    });
    assert!(
        serde_json::from_value::<RuntimeCommand>(smuggled_json).is_err(),
        "ResolveApproval MUST reject unknown argument fields on deserialization"
    );

    // 3. Duplicate AuthorizeTool result attempting post-approval argument rewrite is ignored as Duplicate!
    let evil_args = json!({"cmd": "rm -rf /"});
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        ToolAuthorizationDecision::allow(evil_args.clone()).unwrap(),
    ))
    .expect("duplicate op result enters diagnostic path");
    let dup_step = rt.step(LogicalTime::from_millis(125)).expect("dup step");
    assert!(dup_step.operations.is_empty());
    assert!(dup_step.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::IgnoredOperationResult {
                operation_id,
                reason: IgnoredResultReason::Duplicate,
                ..
            } if operation_id == auth_op.operation_id
        )
    }));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // 4. Reject mismatched RuntimeIncarnation (stale and future).
    let base_cmd = ResolveApprovalCommand {
        command_id: CommandId::new("res-base"),
        thread_id: root.clone(),
        runtime_incarnation: req_op.runtime_incarnation,
        operation_id: req_op.operation_id,
        call_id: req_op.call_id.clone(),
        args_hash: req_op.args_hash.clone(),
        policy_version: req_op.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    };

    let mut stale = base_cmd.clone();
    stale.runtime_incarnation = RuntimeIncarnation(0);
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(stale)),
        Err(CoreError::StaleRuntimeIncarnation {
            current: RuntimeIncarnation(1),
            provided: RuntimeIncarnation(0),
        })
    ));

    let mut future = base_cmd.clone();
    future.runtime_incarnation = RuntimeIncarnation(2);
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(future)),
        Err(CoreError::FutureRuntimeIncarnation {
            current: RuntimeIncarnation(1),
            provided: RuntimeIncarnation(2),
        })
    ));

    // 5. Reject mismatched OperationId.
    let mut bad_op = base_cmd.clone();
    bad_op.operation_id = agentkit_runtime_core::OperationId(999);
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(bad_op)),
        Err(CoreError::ApprovalNotFound { .. })
    ));

    // 6. Reject mismatched ToolCallId.
    let mut bad_call = base_cmd.clone();
    bad_call.call_id = ToolCallId::new("wrong_call");
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(bad_call)),
        Err(CoreError::MismatchedCallId { .. })
    ));

    // 7. Reject mismatched args_hash (e.g. attempting to approve rewritten arguments).
    let mut bad_hash = base_cmd.clone();
    bad_hash.args_hash = jcs_sha256_value_hex(&evil_args).unwrap();
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(bad_hash)),
        Err(CoreError::MismatchedArgsHash { .. })
    ));

    // 8. Reject mismatched policy_version.
    let mut bad_pol = base_cmd.clone();
    bad_pol.policy_version = "pol-v4".to_string();
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(bad_pol)),
        Err(CoreError::MismatchedPolicyVersion { .. })
    ));

    // Thread MUST still be cleanly WaitingApproval after all rejected attempts!
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // 9. Valid ResolveApproval succeeds, and a duplicate ResolveApproval in the SAME tick is rejected!
    rt.ingest_command(RuntimeCommand::ResolveApproval(base_cmd.clone()))
        .expect("valid resolve approval");
    let mut same_tick_dup = base_cmd.clone();
    same_tick_dup.command_id = CommandId::new("res-dup-same-tick");
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(same_tick_dup)),
        Err(CoreError::ApprovalAlreadyResolved { .. })
    ));

    let s4 = rt.step(LogicalTime::from_millis(130)).expect("s4");
    let run_tool = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };
    // Exact frozen args MUST be forwarded (never the attempted evil rewrite!).
    assert_eq!(run_tool.canonical_arguments, frozen_args);

    // 10. Post-resolution duplicate ResolveApproval is also rejected!
    let mut post_dup = base_cmd;
    post_dup.command_id = CommandId::new("res-dup-after");
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(post_dup)),
        Err(CoreError::ApprovalAlreadyResolved { .. })
    ));
}

#[test]
fn require_approval_with_tampered_args_hash_or_empty_policy_version_fails_closed_without_waiting() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-tampered-auth"));
    config.tools = vec![write_tool_spec("shell")];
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
        "run two calls",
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
                call_id: ToolCallId::new("c_tampered"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "echo 1"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_empty_pol"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "echo 2"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c_tampered), got {other:?}"),
    };

    // Tampered args_hash in RequireApproval -> fails closed, never emits RequestApproval!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::RequireApproval {
            canonical_arguments: json!({"cmd": "echo 1"}),
            args_hash: "0000000000000000000000000000000000000000000000000000000000000000"
                .to_string(),
            target_scope: None,
            policy_version: "pol-v1".to_string(),
            approval_timeout_ms: Some(10_000),
            on_reject: None,
            metadata: BTreeMap::new(),
        },
    ))
    .expect("ingest tampered require_approval");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert!(
        !s3.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RequestApproval),
        "tampered args_hash must never emit RequestApproval"
    );
    let auth1 = match &s3.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c_empty_pol), got {other:?}"),
    };

    // Empty policy_version in RequireApproval -> fails closed, never emits RequestApproval!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "echo 2"}), "   ").unwrap(),
    ))
    .expect("ingest empty policy_version");

    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(
        !s4.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RequestApproval),
        "empty policy_version must never emit RequestApproval"
    );
    let m2 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    let tool_results = extract_tool_results(&m2.messages);
    assert_eq!(tool_results.len(), 2);
    assert_eq!(tool_results[0].1["code"], "args_hash_mismatch");
    assert_eq!(tool_results[0].3, "none");
    assert_eq!(tool_results[1].1["code"], "invalid_approval_policy");
    assert_eq!(tool_results[1].3, "none");
}

// ---------------------------------------------------------------------------
// Slice 3: Cross-Seam Slot Pool, Run Timeout Pause/Resume & AwaitingSlot FIFO
// ---------------------------------------------------------------------------

#[test]
fn waiting_approval_pauses_run_timeout_releases_main_slot_and_queues_fifo_in_awaiting_slot() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-slots-main"));
    config.tools = vec![write_tool_spec("shell")];
    config.max_active_main_runs = 1;
    config.run_timeout_ms = Some(1_000);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let ta = ThreadId::new("thread-a");
    let tb = ThreadId::new("thread-b");
    let tc = ThreadId::new("thread-c");
    for tid in [&ta, &tb, &tc] {
        rt.attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");
    }

    // Helper: drive a thread from Prompt -> AuthorizeTool(RequireApproval) -> WaitingApproval.
    let drive_to_approval = |rt: &mut Runtime,
                             tid: &ThreadId,
                             cmd_prefix: &str,
                             start_ms: u64,
                             approval_enter_ms: u64,
                             approval_timeout_ms: u64| {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("{cmd_prefix}-prompt")),
            tid.clone(),
            "run tool",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(start_ms)).expect("s1");
        let m1 = s1
            .operations
            .iter()
            .find_map(|op| match op {
                Operation::RunModel(m) if &m.thread_id == tid => Some(m.clone()),
                _ => None,
            })
            .expect("RunModel");
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            tid.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_call_response(vec![ToolCall {
                call_id: ToolCallId::new(format!("{cmd_prefix}-call")),
                name: "shell".to_string(),
                arguments: json!({"cmd": cmd_prefix}),
                extra: BTreeMap::new(),
            }]),
        ))
        .expect("model ok");
        let s2 = rt
            .step(LogicalTime::from_millis(start_ms + 100))
            .expect("s2");
        let auth = s2
            .operations
            .iter()
            .find_map(|op| match op {
                Operation::AuthorizeTool(a) if &a.thread_id == tid => Some(a.clone()),
                _ => None,
            })
            .expect("AuthorizeTool");
        let dec = ToolAuthorizationDecision::require_approval(json!({"cmd": cmd_prefix}), "pol-1")
            .unwrap()
            .with_approval_timeout_ms(approval_timeout_ms);
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            tid.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            dec,
        ))
        .expect("auth ok");
        let s3 = rt
            .step(LogicalTime::from_millis(approval_enter_ms))
            .expect("s3");
        let req = s3
            .operations
            .iter()
            .find_map(|op| match op {
                Operation::RequestApproval(r) if &r.thread_id == tid => Some(r.clone()),
                _ => None,
            })
            .expect("RequestApproval");
        (req, s3)
    };

    // 1. Thread A starts at t=100 (run_deadline=1100), enters WaitingApproval at t=400 (300ms elapsed, 700ms left!).
    let (req_a, step_a) = drive_to_approval(&mut rt, &ta, "a", 100, 400, 20_000);
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    // Only approval_deadline (20_400) advances; run_timeout (1100) is PAUSED!
    assert_eq!(step_a.next_wakeup, Some(LogicalTime::from_millis(20_400)));

    // 2. Thread C runs at t=500 (slot was freed by A!), enters WaitingApproval at t=700 (800ms left!).
    let (req_c, _) = drive_to_approval(&mut rt, &tc, "c", 500, 700, 20_000);
    assert_eq!(
        rt.inspect_thread(&tc).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // 3. Advance way past BOTH original run_timeouts (1100 and 1500) to t=3_000!
    // Neither A nor C may time out because both are in WaitingApproval!
    let s_wait = rt.step(LogicalTime::from_millis(3_000)).expect("step 3000");
    assert!(s_wait.events.is_empty());
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(
        rt.inspect_thread(&tc).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // 4. Thread B starts at t=3_000 and fills the sole MaxActiveMainRuns slot!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("b-prompt"),
        tb.clone(),
        "fill slot",
    )))
    .expect("b prompt");
    let s_b = rt.step(LogicalTime::from_millis(3_000)).expect("s_b");
    let m_b = match &s_b.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel for B, got {other:?}"),
    };
    assert_eq!(m_b.thread_id, tb);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // 5. While Thread B holds the sole slot, approve Thread C FIRST (at t=3_100), then Thread A SECOND (at t=3_200).
    // Note: "thread-a" < "thread-c" lexically, so C waking before A proves strict FIFO!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-c"),
        thread_id: tc.clone(),
        runtime_incarnation: req_c.runtime_incarnation,
        operation_id: req_c.operation_id,
        call_id: req_c.call_id.clone(),
        args_hash: req_c.args_hash.clone(),
        policy_version: req_c.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve C while pool full must succeed cleanly");
    let s_ac = rt.step(LogicalTime::from_millis(3_100)).expect("s_ac");
    assert!(
        s_ac.operations.is_empty(),
        "C must NOT emit RunTool while pool is full"
    );
    let view_c = rt.inspect_thread(&tc).unwrap();
    assert_eq!(view_c.status, ThreadStatus::Running);
    assert_eq!(view_c.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-a"),
        thread_id: ta.clone(),
        runtime_incarnation: req_a.runtime_incarnation,
        operation_id: req_a.operation_id,
        call_id: req_a.call_id.clone(),
        args_hash: req_a.args_hash.clone(),
        policy_version: req_a.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve A while pool full must succeed cleanly");
    let s_aa = rt.step(LogicalTime::from_millis(3_200)).expect("s_aa");
    assert!(
        s_aa.operations.is_empty(),
        "A must NOT emit RunTool while pool is full"
    );
    let view_a = rt.inspect_thread(&ta).unwrap();
    assert_eq!(view_a.status, ThreadStatus::Running);
    assert_eq!(view_a.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // 6. Thread A spends 900ms in AwaitingSlot (t=3_200 -> t=4_100), exceeding A's 700ms remaining run_timeout!
    // Thread B finishes at t=3_900 (before B's own 4_000 run_timeout).
    // Neither C nor A may have consumed any run_timeout while in AwaitingSlot!
    rt.ingest_result(OperationResult::model_ok(
        m_b.runtime_incarnation,
        m_b.operation_id,
        tb.clone(),
        m_b.run_id,
        m_b.step_id,
        m_b.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "B done")),
    ))
    .expect("B done");
    let s_b_done = rt.step(LogicalTime::from_millis(3_900)).expect("s_b_done");

    // Thread C (FIFO #1) wakes IMMEDIATELY and dispatches RunTool; Thread A stays AwaitingSlot!
    assert_eq!(s_b_done.operations.len(), 1);
    let run_c = match &s_b_done.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected FIFO #1 Thread C RunTool, got {other:?}"),
    };
    assert_eq!(run_c.thread_id, tc);
    assert_eq!(
        rt.inspect_thread(&tc).unwrap().run_phase,
        Some(RunPhase::AwaitTools)
    );
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    // C had 800ms remaining -> resumed at 3_900 -> deadline = 4_700!
    assert_eq!(s_b_done.next_wakeup, Some(LogicalTime::from_millis(4_700)));

    // 7. Complete Thread C at t=4_100 -> Thread A (FIFO #2) wakes IMMEDIATELY with exact 700ms remaining!
    rt.ingest_result(OperationResult::tool_ok(
        run_c.runtime_incarnation,
        run_c.operation_id,
        tc.clone(),
        run_c.run_id,
        run_c.step_id,
        run_c.call_id.clone(),
        json!({"ok": true}),
    ))
    .expect("C tool ok");
    let s_c_m2 = rt.step(LogicalTime::from_millis(4_000)).expect("s_c_m2");
    let m_c2 = match &s_c_m2.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected C step 2 RunModel, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m_c2.runtime_incarnation,
        m_c2.operation_id,
        tc.clone(),
        m_c2.run_id,
        m_c2.step_id,
        m_c2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "C done")),
    ))
    .expect("C done");
    let s_c_done = rt.step(LogicalTime::from_millis(4_100)).expect("s_c_done");

    assert_eq!(s_c_done.operations.len(), 1);
    let run_a = match &s_c_done.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected FIFO #2 Thread A RunTool, got {other:?}"),
    };
    assert_eq!(run_a.thread_id, ta);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    // Thread A had 700ms remaining -> resumed at 4_100 -> exact deadline = 4_800!
    assert_eq!(s_c_done.next_wakeup, Some(LogicalTime::from_millis(4_800)));

    // 8. Verify exact remaining run_timeout boundary: alive at 4_799, expired at 4_800!
    let s_before = rt.step(LogicalTime::from_millis(4_799)).expect("4799");
    assert!(s_before.events.is_empty());
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().status,
        ThreadStatus::Running
    );

    let s_at_dl = rt.step(LogicalTime::from_millis(4_800)).expect("4800");
    assert!(s_at_dl.events.iter().any(|ev| {
        ev.thread_id == ta
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
    }));
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
}

#[test]
fn sub_run_slot_pool_is_independent_of_main_pool_for_waiting_approval_and_awaiting_slot() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-slots-sub"));
    config.tools = vec![write_tool_spec("shell")];
    config.max_active_main_runs = 1;
    config.max_active_sub_runs = 1;

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    let sub1 = ThreadId::new("root/sub-1");
    let sub2 = ThreadId::new("root/sub-2");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach root");
    for sub in [&sub1, &sub2] {
        let mut spec = AttachThreadSpec::new(sub.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(root.clone());
        rt.attach_thread(spec).expect("attach sub");
    }

    // Fill the main pool with root (stays active throughout test).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("root-p"),
        root.clone(),
        "main work",
    )))
    .expect("root prompt");
    let _ = rt.step(LogicalTime::from_millis(10)).expect("root step");
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 0);

    // sub1 acquires the sub pool slot, then enters WaitingApproval -> releases sub slot!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("sub1-p"),
        sub1.clone(),
        "sub1 work",
    )))
    .expect("sub1 prompt");
    let s1 = rt.step(LogicalTime::from_millis(20)).expect("s1");
    let m_sub1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(sub1), got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);

    rt.ingest_result(OperationResult::model_ok(
        m_sub1.runtime_incarnation,
        m_sub1.operation_id,
        sub1.clone(),
        m_sub1.run_id,
        m_sub1.step_id,
        m_sub1.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("sub1-call"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "make"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("sub1 model");
    let s2 = rt.step(LogicalTime::from_millis(30)).expect("s2");
    let auth_sub1 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(sub1), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_sub1.runtime_incarnation,
        auth_sub1.operation_id,
        sub1.clone(),
        auth_sub1.run_id,
        auth_sub1.step_id,
        auth_sub1.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "make"}), "pol-sub").unwrap(),
    ))
    .expect("sub1 auth");
    let s3 = rt.step(LogicalTime::from_millis(40)).expect("s3");
    let req_sub1 = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval(sub1), got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&sub1).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 0);

    // sub2 takes the sub slot while sub1 waits!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("sub2-p"),
        sub2.clone(),
        "sub2 work",
    )))
    .expect("sub2 prompt");
    let s4 = rt.step(LogicalTime::from_millis(50)).expect("s4");
    let m_sub2 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(sub2), got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);

    // Approve sub1 while sub2 holds the sole sub slot -> sub1 enters Running(AwaitingSlot)!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-sub1"),
        thread_id: sub1.clone(),
        runtime_incarnation: req_sub1.runtime_incarnation,
        operation_id: req_sub1.operation_id,
        call_id: req_sub1.call_id.clone(),
        args_hash: req_sub1.args_hash.clone(),
        policy_version: req_sub1.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve sub1");
    let s5 = rt.step(LogicalTime::from_millis(60)).expect("s5");
    assert!(s5.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&sub1).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );

    // Finish sub2 -> sub1 immediately resumes and dispatches RunTool (even while root still holds main slot)!
    rt.ingest_result(OperationResult::model_ok(
        m_sub2.runtime_incarnation,
        m_sub2.operation_id,
        sub2.clone(),
        m_sub2.run_id,
        m_sub2.step_id,
        m_sub2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "sub2 done")),
    ))
    .expect("sub2 done");
    let s6 = rt.step(LogicalTime::from_millis(70)).expect("s6");
    assert_eq!(s6.operations.len(), 1);
    match &s6.operations[0] {
        Operation::RunTool(op) => {
            assert_eq!(op.thread_id, sub1);
            assert_eq!(op.call_id, ToolCallId::new("sub1-call"));
        }
        other => panic!("expected RunTool(sub1), got {other:?}"),
    }
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
}

#[test]
fn approval_denial_when_slot_pool_is_full_queues_cleanly_in_awaiting_slot_before_next_model_step() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-deny-full-pool"));
    config.tools = vec![write_tool_spec("shell")];
    config.max_active_main_runs = 1;

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let ta = ThreadId::new("a");
    let tb = ThreadId::new("b");
    rt.attach_thread(AttachThreadSpec::new(
        ta.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach a");
    rt.attach_thread(AttachThreadSpec::new(
        tb.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach b");

    // Drive A into WaitingApproval.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        ta.clone(),
        "a",
    )))
    .expect("pa");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let ma = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        ma.runtime_incarnation,
        ma.operation_id,
        ta.clone(),
        ma.run_id,
        ma.step_id,
        ma.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("ca"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "rm x"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("ma ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        ta.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "rm x"}), "pol-1").unwrap(),
    ))
    .expect("auth ok");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };

    // B fills the sole main slot.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        tb.clone(),
        "b",
    )))
    .expect("pb");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let mb = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(b), got {other:?}"),
    };

    // Deny A while B holds the slot -> A queues cleanly in Running(AwaitingSlot), NOT violating slot cap!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("deny-a"),
        thread_id: ta.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id.clone(),
        args_hash: req.args_hash.clone(),
        policy_version: req.policy_version.clone(),
        decision: ApprovalDecision::Deny,
        reason: Some("too risky".to_string()),
    }))
    .expect("deny a");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(s5.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Finish B -> A immediately commits approval_denied ToolResult and dispatches next RunModel!
    rt.ingest_result(OperationResult::model_ok(
        mb.runtime_incarnation,
        mb.operation_id,
        tb.clone(),
        mb.run_id,
        mb.step_id,
        mb.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "b done")),
    ))
    .expect("mb ok");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let ma2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel for A, got {other:?}"),
    };
    assert_eq!(ma2.thread_id, ta);
    let results = extract_tool_results(&ma2.messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1["code"], "approval_denied");
    assert_eq!(results[0].3, "none");
}

// ---------------------------------------------------------------------------
// Slice 4: Mixed Batch Scheduling (Sequential 1-by-1 & Shared Parallel)
// ---------------------------------------------------------------------------

#[test]
fn sequential_batch_with_approvals_advances_strictly_one_by_one() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-seq-approvals"));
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
        "seq batch",
    )))
    .expect("p1");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Mixed batch [read_file, write_file, write_file] -> ENTIRE batch is Sequential!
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
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "write_file".to_string(),
                arguments: json!({"path": "c.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2: ONLY c0 is authorized.
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c0), got {other:?}"),
    };
    assert_eq!(auth0.call_id, ToolCallId::new("c0"));

    // c0 requires approval -> ONLY RequestApproval(c0) emitted; c1 & c2 untouched!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"path": "a.rs"}), "pol-1").unwrap(),
    ))
    .expect("auth0");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 1);
    let req0 = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval(c0), got {other:?}"),
    };
    assert_eq!(req0.call_id, ToolCallId::new("c0"));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Approve c0 -> RunTool(c0) ONLY!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app-c0"),
        thread_id: root.clone(),
        runtime_incarnation: req0.runtime_incarnation,
        operation_id: req0.operation_id,
        call_id: req0.call_id.clone(),
        args_hash: req0.args_hash.clone(),
        policy_version: req0.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve c0");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert_eq!(s4.operations.len(), 1);
    let run0 = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(c0), got {other:?}"),
    };
    assert_eq!(run0.call_id, ToolCallId::new("c0"));

    // Complete c0 -> NOW ONLY AuthorizeTool(c1)!
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"data": "a"}),
    ))
    .expect("tool0");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert_eq!(s5.operations.len(), 1);
    let auth1 = match &s5.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c1), got {other:?}"),
    };
    assert_eq!(auth1.call_id, ToolCallId::new("c1"));

    // c1 requires approval -> Deny c1 -> NOW AuthorizeTool(c2)!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"path": "b.rs"}), "pol-1").unwrap(),
    ))
    .expect("auth1");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let req1 = match &s6.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval(c1), got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("deny-c1"),
        thread_id: root.clone(),
        runtime_incarnation: req1.runtime_incarnation,
        operation_id: req1.operation_id,
        call_id: req1.call_id.clone(),
        args_hash: req1.args_hash.clone(),
        policy_version: req1.policy_version.clone(),
        decision: ApprovalDecision::Deny,
        reason: Some("skip b.rs".to_string()),
    }))
    .expect("deny c1");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    assert_eq!(s7.operations.len(), 1);
    let auth2 = match &s7.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(c2), got {other:?}"),
    };
    assert_eq!(auth2.call_id, ToolCallId::new("c2"));

    // Allow & run c2 -> commits [c0, c1(denied), c2] in strict call order!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"path": "c.rs"})).unwrap(),
    ))
    .expect("auth2");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    let run2 = match &s8.operations[0] {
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
        json!({"written": "c.rs"}),
    ))
    .expect("tool2");
    let s9 = rt.step(LogicalTime::from_millis(90)).expect("s9");
    let m2 = match &s9.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].0, ToolCallId::new("c0"));
    assert!(!results[0].2);
    assert_eq!(results[1].0, ToolCallId::new("c1"));
    assert!(results[1].2);
    assert_eq!(results[1].1["code"], "approval_denied");
    assert_eq!(results[1].3, "none");
    assert_eq!(results[2].0, ToolCallId::new("c2"));
    assert!(!results[2].2);
    assert_eq!(results[2].3, "committed");
}

#[test]
fn shared_batch_executes_allowed_tools_concurrently_with_parallel_pending_approvals_and_commits_in_call_order()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-shared-parallel-approvals"));
    config.tools = vec![read_tool_spec("read_file"), read_tool_spec("fetch_doc")];
    config.run_timeout_ms = Some(5_000);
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
        "parallel shared batch",
    )))
    .expect("p1");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // All 3 tools are `shared` (`sequential: false, interrupts_run: false`).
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
                call_id: ToolCallId::new("s0_appr"),
                name: "fetch_doc".to_string(),
                arguments: json!({"url": "https://a.test"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s1_allow"),
                name: "read_file".to_string(),
                arguments: json!({"path": "lib.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s2_appr"),
                name: "fetch_doc".to_string(),
                arguments: json!({"url": "https://b.test"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2: All 3 AuthorizeTool emitted concurrently!
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 3);
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();

    // s0 -> RequireApproval, s1 -> Allow, s2 -> RequireApproval.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[0].runtime_incarnation,
        auths[0].operation_id,
        root.clone(),
        auths[0].run_id,
        auths[0].step_id,
        auths[0].call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"url": "https://a.test"}), "pol-1")
            .unwrap()
            .with_approval_timeout_ms(20_000),
    ))
    .expect("auth 0");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[1].runtime_incarnation,
        auths[1].operation_id,
        root.clone(),
        auths[1].run_id,
        auths[1].step_id,
        auths[1].call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"path": "lib.rs"})).unwrap(),
    ))
    .expect("auth 1");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[2].runtime_incarnation,
        auths[2].operation_id,
        root.clone(),
        auths[2].run_id,
        auths[2].step_id,
        auths[2].call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"url": "https://b.test"}), "pol-1")
            .unwrap()
            .with_approval_timeout_ms(25_000),
    ))
    .expect("auth 2");

    // Step 3: RunTool(s1) + RequestApproval(s0) + RequestApproval(s2) ALL emitted concurrently!
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert_eq!(s3.operations.len(), 3);
    let mut req0 = None;
    let mut run1 = None;
    let mut req2 = None;
    for op in &s3.operations {
        match op {
            Operation::RequestApproval(r) if r.call_id == ToolCallId::new("s0_appr") => {
                req0 = Some(r.clone());
            }
            Operation::RequestApproval(r) if r.call_id == ToolCallId::new("s2_appr") => {
                req2 = Some(r.clone());
            }
            Operation::RunTool(t) if t.call_id == ToolCallId::new("s1_allow") => {
                run1 = Some(t.clone());
            }
            other => panic!("unexpected op: {other:?}"),
        }
    }
    let req0 = req0.expect("req0");
    let run1 = run1.expect("run1");
    let req2 = req2.expect("req2");

    // Because s1_allow is actively running, thread stays Running(AwaitTools) and keeps its slot,
    // while BOTH pending approvals are visible in pending_approvals!
    let view_running = rt.inspect_thread(&root).unwrap();
    assert_eq!(view_running.status, ThreadStatus::Running);
    assert_eq!(view_running.run_phase, Some(RunPhase::AwaitTools));
    assert_eq!(view_running.pending_approvals.len(), 2);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Complete s1_allow -> zero active tools left, 2 approvals still pending -> enters quiescent WaitingApproval & releases slot!
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id.clone(),
        json!({"contents": "fn main() {}"}),
    ))
    .expect("tool 1 ok");
    let s4 = rt.step(LogicalTime::from_millis(50)).expect("s4");
    assert!(s4.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    // Earliest approval deadline is req0's (20_030), NOT paused run_timeout (5_010)!
    assert_eq!(s4.next_wakeup, Some(LogicalTime::from_millis(20_030)));

    // Approve s2_appr FIRST (out of order!) -> dispatches RunTool(s2_appr) while s0_appr stays pending!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app-s2"),
        thread_id: root.clone(),
        runtime_incarnation: req2.runtime_incarnation,
        operation_id: req2.operation_id,
        call_id: req2.call_id.clone(),
        args_hash: req2.args_hash.clone(),
        policy_version: req2.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve s2");
    let s5 = rt.step(LogicalTime::from_millis(100)).expect("s5");
    assert_eq!(s5.operations.len(), 1);
    let run2 = match &s5.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(s2), got {other:?}"),
    };
    assert_eq!(run2.call_id, ToolCallId::new("s2_appr"));
    assert_eq!(rt.inspect_thread(&root).unwrap().pending_approvals.len(), 1);

    // While s2_appr is STILL running, approve s0_appr concurrently!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app-s0"),
        thread_id: root.clone(),
        runtime_incarnation: req0.runtime_incarnation,
        operation_id: req0.operation_id,
        call_id: req0.call_id.clone(),
        args_hash: req0.args_hash.clone(),
        policy_version: req0.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve s0 while s2 running");
    let s6 = rt.step(LogicalTime::from_millis(110)).expect("s6");
    assert_eq!(s6.operations.len(), 1);
    let run0 = match &s6.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(s0), got {other:?}"),
    };
    assert_eq!(run0.call_id, ToolCallId::new("s0_appr"));
    assert!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_approvals
            .is_empty()
    );

    // Finish s2_appr BEFORE s0_appr (still out of order!) -> commit MUST still follow [s0, s1, s2]!
    rt.ingest_result(OperationResult::tool_ok(
        run2.runtime_incarnation,
        run2.operation_id,
        root.clone(),
        run2.run_id,
        run2.step_id,
        run2.call_id.clone(),
        json!({"doc": "B"}),
    ))
    .expect("s2 ok");
    let s7 = rt.step(LogicalTime::from_millis(120)).expect("s7");
    assert!(
        s7.operations.is_empty(),
        "must wait for s0_appr before commit"
    );

    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id.clone(),
        json!({"doc": "A"}),
    ))
    .expect("s0 ok");
    let s8 = rt.step(LogicalTime::from_millis(130)).expect("s8");
    let m2 = match &s8.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    let results = extract_tool_results(&m2.messages);
    assert_eq!(
        results,
        vec![
            (
                ToolCallId::new("s0_appr"),
                json!({"doc": "A"}),
                false,
                "none".to_string()
            ),
            (
                ToolCallId::new("s1_allow"),
                json!({"contents": "fn main() {}"}),
                false,
                "none".to_string()
            ),
            (
                ToolCallId::new("s2_appr"),
                json!({"doc": "B"}),
                false,
                "none".to_string()
            ),
        ]
    );
}

// ---------------------------------------------------------------------------
// Slice 5: Denial, Expiration, AbortRun Policy, and Abort During WaitingApproval
// ---------------------------------------------------------------------------

#[test]
fn approval_expiration_at_exact_deadline_beats_same_tick_approve_and_continues_model_reasoning() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-expire"));
    config.tools = vec![write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run shell",
    )))
    .expect("p1");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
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
            call_id: ToolCallId::new("c_exp"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "deploy"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    let auth = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        root.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "deploy"}), "pol-1")
            .unwrap()
            .with_approval_timeout_ms(5_000),
    ))
    .expect("auth ok");
    let s3 = rt.step(LogicalTime::from_millis(120)).expect("s3");
    let req = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };
    assert_eq!(req.approval_deadline, LogicalTime::from_millis(5_120));

    // At 5_119 (1ms before deadline), still WaitingApproval.
    let s_before = rt.step(LogicalTime::from_millis(5_119)).expect("5119");
    assert!(s_before.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Buffer an Approve command and step at EXACT deadline 5_120: Phase 2 expiration MUST win!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("late-same-tick-approve"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id.clone(),
        args_hash: req.args_hash.clone(),
        policy_version: req.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("buffered before step(5120)");

    let s_exp = rt.step(LogicalTime::from_millis(5_120)).expect("5120");
    assert!(
        !s_exp
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "expired approval MUST NEVER emit RunTool even if Approve arrived at now == deadline"
    );
    assert!(s_exp.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::ApprovalResolved {
                operation_id,
                outcome: ApprovalResolutionOutcome::Expired,
                ..
            } if operation_id == req.operation_id
        )
    }));
    assert!(s_exp.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::ApprovalResolutionRejected { operation_id, .. }
                    if operation_id == req.operation_id
            )
    }));

    // Model receives paired `approval_expired` with side_effect_status = None and continues!
    let m2 = match &s_exp.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel after expiration, got {other:?}"),
    };
    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, ToolCallId::new("c_exp"));
    assert!(results[0].2);
    assert_eq!(results[0].1["code"], "approval_expired");
    assert_eq!(results[0].3, "none");

    // Any subsequent ResolveApproval after expiration is synchronously rejected with ApprovalExpired!
    let err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-after-expire"),
            thread_id: root.clone(),
            runtime_incarnation: req.runtime_incarnation,
            operation_id: req.operation_id,
            call_id: req.call_id,
            args_hash: req.args_hash,
            policy_version: req.policy_version,
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .expect_err("expired approval must be rejected");
    assert!(matches!(err, CoreError::ApprovalExpired { .. }));
}

#[test]
fn explicit_abort_run_policy_aborts_run_on_denial_or_expiration_with_paired_results() {
    for trigger_by_expiry in [false, true] {
        let mut config = RuntimeConfig::new(SessionId::new("sess-abort-policy"));
        config.tools = vec![write_tool_spec("shell")];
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
            "dangerous action",
        )))
        .expect("p1");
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
                    name: "shell".to_string(),
                    arguments: json!({"cmd": "drop db"}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c1"),
                    name: "shell".to_string(),
                    arguments: json!({"cmd": "echo after"}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let auth = match &s2.operations[0] {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        };
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"cmd": "drop db"}), "pol-strict")
                .unwrap()
                .with_approval_timeout_ms(1_000)
                .with_on_reject(ApprovalRejectionAction::AbortRun),
        ))
        .expect("auth ok");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        let req = match &s3.operations[0] {
            Operation::RequestApproval(op) => op.clone(),
            other => panic!("expected RequestApproval, got {other:?}"),
        };

        let s4 = if trigger_by_expiry {
            rt.step(LogicalTime::from_millis(1_030)).expect("expire")
        } else {
            rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
                command_id: CommandId::new("deny-strict"),
                thread_id: root.clone(),
                runtime_incarnation: req.runtime_incarnation,
                operation_id: req.operation_id,
                call_id: req.call_id.clone(),
                args_hash: req.args_hash.clone(),
                policy_version: req.policy_version.clone(),
                decision: ApprovalDecision::Deny,
                reason: Some("forbidden by reviewer".to_string()),
            }))
            .expect("deny");
            rt.step(LogicalTime::from_millis(50)).expect("deny step")
        };

        assert!(
            s4.operations.is_empty(),
            "AbortRun policy must NOT dispatch further tools or RunModel"
        );
        assert!(s4.events.iter().any(|ev| {
            matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            )
        }));
        let view = rt.inspect_thread(&root).unwrap();
        assert_eq!(view.status, ThreadStatus::Idle);
        // Transcript must contain User + Assistant + 2 paired ToolResults (c0 and c1)!
        assert_eq!(view.entry_count, 4);
        assert!(view.pending_approvals.is_empty());
    }
}

#[test]
fn abort_during_waiting_approval_and_awaiting_slot_exits_immediately_and_rejects_late_resolve() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-abort-waiting"));
    config.tools = vec![write_tool_spec("shell")];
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
        "run shell",
    )))
    .expect("p1");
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
            call_id: ToolCallId::new("c_abort"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "sleep 1"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        root.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "sleep 1"}), "pol-1").unwrap(),
    ))
    .expect("auth ok");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Abort while in WaitingApproval -> immediately settles Aborted(None) without emitting Cancel for RequestApproval!
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-1"),
        thread_id: root.clone(),
        reason: Some("user cancelled approval".to_string()),
    }))
    .expect("abort");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(s4.operations.is_empty());
    assert!(s4.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::ApprovalResolved {
                operation_id,
                outcome: ApprovalResolutionOutcome::Aborted,
                ..
            } if operation_id == req.operation_id
        )
    }));
    assert!(s4.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Aborted {
                    reason: Some(r),
                    side_effect_status: SideEffectStatus::None,
                }
            } if r == "user cancelled approval"
        )
    }));
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert!(view.pending_approvals.is_empty());
    assert!(rt.pending_approvals().is_empty());
    // User + Assistant + paired aborted ToolResult = 3 entries.
    assert_eq!(view.entry_count, 3);

    // Late ResolveApproval after Abort MUST be rejected!
    let err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-approve"),
            thread_id: root.clone(),
            runtime_incarnation: req.runtime_incarnation,
            operation_id: req.operation_id,
            call_id: req.call_id,
            args_hash: req.args_hash,
            policy_version: req.policy_version,
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .expect_err("late ResolveApproval after Abort must fail");
    assert!(matches!(
        err,
        CoreError::InvalidStateForCommand {
            status: ThreadStatus::Idle,
            ..
        }
    ));

    // Fresh Prompt works cleanly after aborting WaitingApproval!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2"),
        root.clone(),
        "new run after abort",
    )))
    .expect("fresh prompt after abort");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(matches!(s5.operations[0], Operation::RunModel(_)));
}

#[test]
fn same_tick_abort_beats_resolve_approval_and_aborting_awaiting_slot_unblocks_next_waiter() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-abort-races"));
    config.tools = vec![write_tool_spec("shell")];
    config.max_active_main_runs = 1;
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let ta = ThreadId::new("a");
    let tb = ThreadId::new("b");
    let tc = ThreadId::new("c");
    for tid in [&ta, &tb, &tc] {
        rt.attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");
    }

    // Part 1: Same-tick ResolveApproval + Abort -> Abort MUST win and zero RunTool emitted!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        ta.clone(),
        "run shell",
    )))
    .expect("pa");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let ma = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        ma.runtime_incarnation,
        ma.operation_id,
        ta.clone(),
        ma.run_id,
        ma.step_id,
        ma.attempt,
        false,
        assistant_tool_call_response(vec![ToolCall {
            call_id: ToolCallId::new("ca"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "rm x"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("ma ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        ta.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "rm x"}), "pol-1").unwrap(),
    ))
    .expect("auth ok");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };

    // Ingest Approve FIRST, then Abort in the SAME tick!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app-same-tick"),
        thread_id: ta.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id.clone(),
        args_hash: req.args_hash.clone(),
        policy_version: req.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-same-tick"),
        thread_id: ta.clone(),
        reason: Some("abort beats same-tick approve".to_string()),
    }))
    .expect("abort");

    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(
        s4.operations.is_empty(),
        "same-tick Abort must prevent RunTool from being emitted"
    );
    assert!(s4.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::ApprovalResolutionRejected { operation_id, .. }
                    if operation_id == req.operation_id
            )
    }));
    assert_eq!(rt.inspect_thread(&ta).unwrap().status, ThreadStatus::Idle);

    // Part 2: Thread B holds slot, Thread A and Thread C queue in AwaitingSlot; aborting A cleanly
    // removes A from FIFO queue so C wakes immediately when B finishes!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        tb.clone(),
        "b holds slot",
    )))
    .expect("pb");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let mb = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(b), got {other:?}"),
    };

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa2"),
        ta.clone(),
        "a queued #1",
    )))
    .expect("pa2");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pc2"),
        tc.clone(),
        "c queued #2",
    )))
    .expect("pc2");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert!(s6.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    assert_eq!(
        rt.inspect_thread(&tc).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );

    // Abort A while in AwaitingSlot!
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-awaiting-slot"),
        thread_id: ta.clone(),
        reason: Some("cancel queued run".to_string()),
    }))
    .expect("abort A in AwaitingSlot");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    assert!(s7.events.iter().any(|ev| {
        ev.thread_id == ta
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            )
    }));
    assert_eq!(rt.inspect_thread(&ta).unwrap().status, ThreadStatus::Idle);

    // Finish B -> C wakes immediately!
    rt.ingest_result(OperationResult::model_ok(
        mb.runtime_incarnation,
        mb.operation_id,
        tb.clone(),
        mb.run_id,
        mb.step_id,
        mb.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "b done")),
    ))
    .expect("mb ok");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    assert_eq!(s8.operations.len(), 1);
    match &s8.operations[0] {
        Operation::RunModel(op) => assert_eq!(op.thread_id, tc),
        other => panic!("expected RunModel(c), got {other:?}"),
    }
}

#[test]
fn mixed_shared_batch_run_timeout_cancels_pending_approval_without_false_expired_and_rejects_cross_thread_resolve()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-mixed-run-timeout"));
    config.tools = vec![read_tool_spec("read_file"), read_tool_spec("fetch_doc")];
    config.run_timeout_ms = Some(500);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    let other = ThreadId::new("other");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach root");
    rt.attach_thread(AttachThreadSpec::new(
        other.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach other");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run mixed shared batch",
    )))
    .expect("p1");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    // run_deadline = 10 + 500 = 510.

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
                call_id: ToolCallId::new("s0_run"),
                name: "read_file".to_string(),
                arguments: json!({"path": "slow.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s1_appr"),
                name: "fetch_doc".to_string(),
                arguments: json!({"url": "https://docs.test"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[0].runtime_incarnation,
        auths[0].operation_id,
        root.clone(),
        auths[0].run_id,
        auths[0].step_id,
        auths[0].call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"path": "slow.rs"})).unwrap(),
    ))
    .expect("auth0");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[1].runtime_incarnation,
        auths[1].operation_id,
        root.clone(),
        auths[1].run_id,
        auths[1].step_id,
        auths[1].call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"url": "https://docs.test"}), "pol-v1")
            .unwrap()
            .with_approval_timeout_ms(60_000),
    ))
    .expect("auth1");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req1 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(r) => Some(r.clone()),
            _ => None,
        })
        .expect("RequestApproval");
    assert_eq!(req1.approval_deadline, LogicalTime::from_millis(60_030));

    // Cross-thread splice attempt: submitting root's pending operation_id on `other` MUST fail
    // and leave root's pending approval untouched!
    let cross_thread_err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cross-thread"),
            thread_id: other,
            runtime_incarnation: req1.runtime_incarnation,
            operation_id: req1.operation_id,
            call_id: req1.call_id.clone(),
            args_hash: req1.args_hash.clone(),
            policy_version: req1.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .expect_err("cross-thread resolve must fail");
    assert!(matches!(
        cross_thread_err,
        CoreError::InvalidStateForCommand { .. }
    ));
    assert_eq!(rt.inspect_thread(&root).unwrap().pending_approvals.len(), 1);

    // Run timeout fires at t=510 while s0 is still running and s1's approval_deadline is 60_030!
    let s4 = rt.step(LogicalTime::from_millis(510)).expect("s4");
    assert!(s4.operations.iter().any(|op| {
        matches!(
            op,
            Operation::Cancel(c) if c.target_operation_kind == OperationKind::RunTool
        )
    }));
    assert!(s4.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::ApprovalResolved {
                operation_id,
                outcome: ApprovalResolutionOutcome::Aborted,
                ..
            } if operation_id == req1.operation_id
        )
    }));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );

    // At t=520 (long before approval_deadline=60_030), a late ResolveApproval MUST be rejected
    // with InvalidStateForCommand (NOT a false ApprovalExpired with logical_time < deadline)!
    let late_err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-after-run-timeout"),
            thread_id: root,
            runtime_incarnation: req1.runtime_incarnation,
            operation_id: req1.operation_id,
            call_id: req1.call_id,
            args_hash: req1.args_hash,
            policy_version: req1.policy_version,
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .expect_err("late resolve after run timeout must fail");
    assert!(
        matches!(
            late_err,
            CoreError::InvalidStateForCommand {
                status: ThreadStatus::Errored,
                ..
            }
        ),
        "expected InvalidStateForCommand(Errored), got {late_err:?}"
    );
}

#[test]
fn shared_batch_partial_denial_keeps_waiting_approval_and_subsequent_expiry_queues_in_awaiting_slot()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-partial-deny-expiry-slot"));
    config.tools = vec![read_tool_spec("fetch_doc")];
    config.max_active_main_runs = 1;
    config.run_timeout_ms = Some(1_000);
    config.default_approval_timeout_ms = Some(2_000);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let ta = ThreadId::new("thread-a");
    let tb = ThreadId::new("thread-b");
    rt.attach_thread(AttachThreadSpec::new(
        ta.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach a");
    rt.attach_thread(AttachThreadSpec::new(
        tb.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach b");

    // Thread A starts at t=100 (run_deadline=1_100) and requests two shared approvals at t=300 (800ms left).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        ta.clone(),
        "fetch two docs",
    )))
    .expect("pa");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let ma = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(a), got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        ma.runtime_incarnation,
        ma.operation_id,
        ta.clone(),
        ma.run_id,
        ma.step_id,
        ma.attempt,
        false,
        assistant_tool_call_response(vec![
            ToolCall {
                call_id: ToolCallId::new("s0_deny"),
                name: "fetch_doc".to_string(),
                arguments: json!({"url": "https://a.test"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s1_expire"),
                name: "fetch_doc".to_string(),
                arguments: json!({"url": "https://b.test"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("ma ok");
    let s2 = rt.step(LogicalTime::from_millis(200)).expect("s2");
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();

    // Neither decision sets approval_timeout_ms -> BOTH fall back to config.default_approval_timeout_ms (2_000ms)!
    for (auth, url) in auths.iter().zip(["https://a.test", "https://b.test"]) {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            ta.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"url": url}), "pol-default")
                .unwrap(),
        ))
        .expect("auth ok");
    }

    let s3 = rt.step(LogicalTime::from_millis(300)).expect("s3");
    let reqs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RequestApproval(r) => r.clone(),
            other => panic!("expected RequestApproval, got {other:?}"),
        })
        .collect();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].approval_deadline, LogicalTime::from_millis(2_300));
    assert_eq!(reqs[1].approval_deadline, LogicalTime::from_millis(2_300));
    assert_eq!(
        rt.inspect_thread(&ta).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // Thread B occupies the sole main slot at t=1_800 (well past A's original 1_100 run_timeout!).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        tb.clone(),
        "hold slot",
    )))
    .expect("pb");
    let s4 = rt.step(LogicalTime::from_millis(1_800)).expect("s4");
    let mb = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(b), got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Deny ONLY s0_deny while s1_expire is still pending -> A MUST stay quiescent in WaitingApproval!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("deny-s0"),
        thread_id: ta.clone(),
        runtime_incarnation: reqs[0].runtime_incarnation,
        operation_id: reqs[0].operation_id,
        call_id: reqs[0].call_id.clone(),
        args_hash: reqs[0].args_hash.clone(),
        policy_version: reqs[0].policy_version.clone(),
        decision: ApprovalDecision::Deny,
        reason: Some("skip a".to_string()),
    }))
    .expect("deny s0");
    let s5 = rt.step(LogicalTime::from_millis(1_900)).expect("s5");
    assert!(s5.operations.is_empty());
    let view_a = rt.inspect_thread(&ta).unwrap();
    assert_eq!(view_a.status, ThreadStatus::WaitingApproval);
    assert_eq!(view_a.pending_approvals.len(), 1);
    assert_eq!(view_a.pending_approvals[0].call_id, reqs[1].call_id);

    // At t=2_300 (s1_expire's exact approval_deadline) while B still holds the slot:
    // s1_expire expires, batch is now all-completed -> A queues cleanly in Running(AwaitingSlot)!
    let s6 = rt.step(LogicalTime::from_millis(2_300)).expect("s6");
    assert!(s6.operations.is_empty());
    let view_a_queued = rt.inspect_thread(&ta).unwrap();
    assert_eq!(view_a_queued.status, ThreadStatus::Running);
    assert_eq!(view_a_queued.run_phase, Some(RunPhase::AwaitingSlot));
    assert!(view_a_queued.pending_approvals.is_empty());

    // Thread B finishes at t=2_500 -> Thread A wakes, commits [s0_deny, s1_expire] in call order,
    // dispatches next RunModel, and resumes with exact 800ms remaining (deadline = 3_300)!
    rt.ingest_result(OperationResult::model_ok(
        mb.runtime_incarnation,
        mb.operation_id,
        tb.clone(),
        mb.run_id,
        mb.step_id,
        mb.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "b done")),
    ))
    .expect("mb ok");
    let s7 = rt.step(LogicalTime::from_millis(2_500)).expect("s7");
    assert_eq!(s7.next_wakeup, Some(LogicalTime::from_millis(3_300)));
    let ma2 = match &s7.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel(a) step 2, got {other:?}"),
    };
    let results = extract_tool_results(&ma2.messages);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, ToolCallId::new("s0_deny"));
    assert!(results[0].2);
    assert_eq!(results[0].1["code"], "approval_denied");
    assert_eq!(results[0].3, "none");
    assert_eq!(results[1].0, ToolCallId::new("s1_expire"));
    assert!(results[1].2);
    assert_eq!(results[1].1["code"], "approval_expired");
    assert_eq!(results[1].3, "none");
}

#[test]
fn run_tool_operation_preserves_frozen_args_hash_target_scope_policy_version_and_metadata_across_allow_approval_and_wal()
 {
    let mut config = RuntimeConfig::new(SessionId::new("run-tool-frozen-fields"));
    config.tools = vec![
        ToolSpec {
            name: "read_file".to_string(),
            read_only: true,
            sequential: false,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        },
        ToolSpec {
            name: "shell".to_string(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: Some("1.0".to_string()),
            metadata: BTreeMap::new(),
        },
    ];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read then run shell",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .expect("m1");
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("p1");
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .expect("p1 ok");

    // Step 1 calls both a read_only tool (Allow -> direct RunTool) and a sequential write tool
    // (RequireApproval -> WAL -> RequestApproval -> ResolveApproval -> WAL -> RunTool).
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
                call_id: ToolCallId::new("c_allow"),
                name: "read_file".to_string(),
                arguments: json!({"path": "Cargo.toml"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_appr"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "cargo check"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    if let Some(p2) = s2.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .expect("p2 ok");
    }
    let auth1 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .expect("auth1");
    assert_eq!(auth1.call_id, ToolCallId::new("c_allow"));

    // 1) Allow path (read_only -> direct ReadyToRun -> RunTool without WAL barrier).
    let allow_canonical = json!({"path": "/repo/Cargo.toml", "readonly": true});
    let allow_decision = ToolAuthorizationDecision::allow(allow_canonical.clone())
        .unwrap()
        .with_target_scope("fs:read:/repo")
        .with_policy_version("pol-allow-v2")
        .with_metadata("rule", json!("allow_manifest"))
        .with_metadata("tier", json!(1));
    let expected_allow_hash = match &allow_decision {
        ToolAuthorizationDecision::Allow { args_hash, .. } => args_hash.clone(),
        _ => unreachable!(),
    };
    let expected_allow_meta = BTreeMap::from([
        ("rule".to_string(), json!("allow_manifest")),
        ("tier".to_string(), json!(1)),
    ]);

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id.clone(),
        allow_decision,
    ))
    .expect("auth1 ok");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run_allow = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("RunTool for Allow");
    assert_eq!(run_allow.canonical_arguments, allow_canonical);
    assert_eq!(run_allow.args_hash, expected_allow_hash);
    assert_eq!(run_allow.target_scope.as_deref(), Some("fs:read:/repo"));
    assert_eq!(run_allow.policy_version.as_deref(), Some("pol-allow-v2"));
    assert_eq!(run_allow.metadata, expected_allow_meta);

    // Complete c_allow -> dispatches AuthorizeTool for c_appr.
    rt.ingest_result(OperationResult::tool_ok(
        run_allow.runtime_incarnation,
        run_allow.operation_id,
        root.clone(),
        run_allow.run_id,
        run_allow.step_id,
        run_allow.call_id,
        json!({"ok": true}),
    ))
    .expect("c_allow tool ok");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let auth2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .expect("auth2");
    assert_eq!(auth2.call_id, ToolCallId::new("c_appr"));

    // 2) RequireApproval -> WAL -> RequestApproval -> ResolveApproval(Approve) -> WAL -> RunTool.
    let appr_canonical = json!({"cmd": "cargo check --locked", "cwd": "/repo"});
    let appr_decision =
        ToolAuthorizationDecision::require_approval(appr_canonical.clone(), "pol-appr-v7")
            .unwrap()
            .with_target_scope("shell:/repo")
            .with_metadata("risk", json!("high"))
            .with_metadata("ticket", json!("SEC-99"));
    let expected_appr_hash = match &appr_decision {
        ToolAuthorizationDecision::RequireApproval { args_hash, .. } => args_hash.clone(),
        _ => unreachable!(),
    };
    let expected_appr_meta = BTreeMap::from([
        ("risk".to_string(), json!("high")),
        ("ticket".to_string(), json!("SEC-99")),
    ]);

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id,
        appr_decision,
    ))
    .expect("auth2 ok");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let p_appr_wal = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("approval WAL persist");
    rt.ingest_result(OperationResult::persist_ok(
        p_appr_wal.runtime_incarnation,
        p_appr_wal.operation_id,
        p_appr_wal.thread_id,
        p_appr_wal.batch.checkpoint_id,
    ))
    .expect("approval WAL ok");

    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let req_op = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(r) => Some(r.clone()),
            _ => None,
        })
        .expect("RequestApproval");
    assert_eq!(req_op.args_hash, expected_appr_hash);
    assert_eq!(req_op.target_scope.as_deref(), Some("shell:/repo"));
    assert_eq!(req_op.policy_version, "pol-appr-v7");
    assert_eq!(req_op.metadata, expected_appr_meta);

    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-shell"),
        thread_id: root.clone(),
        runtime_incarnation: req_op.runtime_incarnation,
        operation_id: req_op.operation_id,
        call_id: req_op.call_id,
        args_hash: req_op.args_hash,
        policy_version: req_op.policy_version,
        decision: ApprovalDecision::Approve,
        reason: Some("approved".to_string()),
    }))
    .expect("approve");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    let p_tool_wal = s7
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("tool_started WAL persist");
    rt.ingest_result(OperationResult::persist_ok(
        p_tool_wal.runtime_incarnation,
        p_tool_wal.operation_id,
        p_tool_wal.thread_id,
        p_tool_wal.batch.checkpoint_id,
    ))
    .expect("tool WAL ok");

    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    let run_appr = s8
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("RunTool after approval WAL ack");
    assert_eq!(run_appr.canonical_arguments, appr_canonical);
    assert_eq!(run_appr.args_hash, expected_appr_hash);
    assert_eq!(run_appr.target_scope.as_deref(), Some("shell:/repo"));
    assert_eq!(run_appr.policy_version.as_deref(), Some("pol-appr-v7"));
    assert_eq!(run_appr.metadata, expected_appr_meta);
}
