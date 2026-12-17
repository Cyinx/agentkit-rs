//! Ticket 10: stable CallRef/OpRef identity across history, tool events, fork, and recovery.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CallRef, CanonicalMessage, CommandId, ContentBlock, LogicalTime, MessageRole,
    ModelResponse, OpRef, Operation, OperationId, OperationResult, PromptCommand, RecoveryPolicy,
    ResolveApprovalCommand, RunId, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    RuntimeIncarnation, SessionId, StepId, StepOutput, ThreadId, ToolAuthorizationDecision,
    ToolCall, ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
use serde_json::{Value, json};

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn spec(name: &str, read_only: bool, sequential: bool) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only,
        sequential,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn config(session: &str, tools: Vec<ToolSpec>) -> RuntimeConfig {
    let mut config = RuntimeConfig::new(SessionId::new(session));
    config.tools = tools;
    config
}

fn prompt(runtime: &mut Runtime, command: &str, thread: &ThreadId) {
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(command),
            thread.clone(),
            "go",
        )))
        .expect("prompt");
}

fn call_response(calls: Vec<ToolCall>, fake_ref: Option<Value>) -> ModelResponse {
    let content = calls
        .iter()
        .map(|call| ContentBlock::ToolUse {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            extra: fake_ref
                .clone()
                .map(|value| BTreeMap::from([("call_ref".to_string(), value)]))
                .unwrap_or_default(),
        })
        .collect();
    let message = CanonicalMessage {
        role: MessageRole::Assistant,
        content,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    };
    let mut response = ModelResponse::from_message(message);
    for (call, projected) in calls.iter().zip(response.tool_calls.iter_mut()) {
        if let Some(value) = &fake_ref {
            projected
                .extra
                .insert("call_ref".to_string(), value.clone());
        }
        projected.extra.extend(call.extra.clone());
    }
    response
}

fn model_op(step: &StepOutput) -> agentkit_runtime_core::RunModelOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunModel")
}

fn call_ref(session: &str, thread: &str, run: u64, step: u64, index: usize) -> CallRef {
    CallRef::from_ids(
        &SessionId::new(session),
        &ThreadId::new(thread),
        RunId(run),
        StepId(step),
        index,
    )
}

fn op_ref(session: &str, incarnation: u64, operation: OperationId) -> OpRef {
    OpRef::from_ids(
        &SessionId::new(session),
        RuntimeIncarnation(incarnation),
        operation,
    )
}

fn assert_all_strings(value: &Value) {
    assert!(
        value
            .as_object()
            .expect("ref object")
            .values()
            .all(Value::is_string),
        "all reference fields must be exact strings: {value}"
    );
}

#[test]
fn authorization_approval_and_execution_have_distinct_op_refs_on_one_call_ref() {
    let session = "sess-refs";
    let root = ThreadId::new("root");
    let mut runtime =
        Runtime::new(config(session, vec![spec("shell", false, true)]), ms(100)).expect("runtime");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root);

    let first = runtime.step(ms(100)).unwrap();
    let model = model_op(&first);
    let call_id = ToolCallId::new("reused-label");
    let fake = json!({
        "session_id": "wrong",
        "thread_id": "wrong",
        "run_id": "99",
        "step_id": "99",
        "call_index": "9",
    });
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: call_id.clone(),
                    name: "shell".to_string(),
                    arguments: json!({"cmd": "echo hi"}),
                    extra: BTreeMap::new(),
                }],
                Some(fake),
            ),
        ))
        .unwrap();

    let expected_call = call_ref(session, "root", 1, 1, 0);
    let step2 = runtime.step(ms(110)).unwrap();
    let auth_op = step2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool");
    assert_eq!(
        runtime.call_ref_for_operation(auth_op.operation_id),
        Some(expected_call.clone())
    );

    let decision = ToolAuthorizationDecision::require_approval(json!({"cmd": "echo hi"}), "pol-1")
        .expect("decision");
    let (args_hash, policy_version) = match &decision {
        ToolAuthorizationDecision::RequireApproval {
            args_hash,
            policy_version,
            ..
        } => (args_hash.clone(), policy_version.clone()),
        other => panic!("expected RequireApproval, got {other:?}"),
    };
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth_op.runtime_incarnation,
            auth_op.operation_id,
            root.clone(),
            auth_op.run_id,
            auth_op.step_id,
            auth_op.call_id.clone(),
            decision,
        ))
        .unwrap();

    let step3 = runtime.step(ms(120)).unwrap();
    let expected_auth_op = op_ref(session, 1, auth_op.operation_id);
    let auth_event = step3
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ToolAuthorizationResolved {
                decision: agentkit_runtime_core::ToolAuthorizationOutcome::ApprovalRequired,
                call_ref,
                op_ref,
                ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ToolAuthorizationResolved");
    assert_eq!(
        auth_event,
        (Some(expected_call.clone()), Some(expected_auth_op))
    );

    let approval_op = step3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RequestApproval(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RequestApproval");
    let expected_approval_op = op_ref(session, 1, approval_op.operation_id);
    let requested = step3
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ApprovalRequested {
                operation_id,
                call_ref,
                op_ref,
                ..
            } => Some((*operation_id, call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ApprovalRequested");
    assert_eq!(
        requested,
        (
            approval_op.operation_id,
            Some(expected_call.clone()),
            Some(expected_approval_op.clone())
        )
    );
    assert_ne!(approval_op.operation_id, auth_op.operation_id);

    let pending = runtime.pending_approvals();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].call_ref, Some(expected_call.clone()));
    assert_eq!(pending[0].op_ref, Some(expected_approval_op.clone()));

    runtime
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("resolve-1"),
            thread_id: root.clone(),
            runtime_incarnation: approval_op.runtime_incarnation,
            operation_id: approval_op.operation_id,
            call_id: approval_op.call_id.clone(),
            args_hash,
            policy_version,
            decision: agentkit_runtime_core::ApprovalDecision::Approve,
            reason: None,
        }))
        .unwrap();
    let step4 = runtime.step(ms(130)).unwrap();
    let resolved = step4
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ApprovalResolved {
                call_ref, op_ref, ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ApprovalResolved");
    assert_eq!(
        resolved,
        (
            Some(expected_call.clone()),
            Some(expected_approval_op.clone())
        )
    );
    let run_tool = step4
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool");
    let expected_exec_op = op_ref(session, 1, run_tool.operation_id);
    assert_ne!(run_tool.operation_id, approval_op.operation_id);
    assert_ne!(run_tool.operation_id, auth_op.operation_id);

    runtime
        .ingest_result(OperationResult::tool_ok(
            run_tool.runtime_incarnation,
            run_tool.operation_id,
            root.clone(),
            run_tool.run_id,
            run_tool.step_id,
            run_tool.call_id.clone(),
            json!({"stdout": "hi"}),
        ))
        .unwrap();
    let step5 = runtime.step(ms(140)).unwrap();
    let completed = step5
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_ref, op_ref, ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ToolCallCompleted");
    assert_eq!(
        completed,
        (Some(expected_call.clone()), Some(expected_exec_op))
    );

    let transcript = runtime.inspect_thread(&root).unwrap().transcript;
    let assistant = transcript
        .iter()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant => {
                Some(message.clone())
            }
            _ => None,
        })
        .expect("assistant");
    let ContentBlock::ToolUse { extra, .. } = &assistant.content[0] else {
        panic!("ToolUse");
    };
    assert_eq!(extra.get("call_ref"), Some(&json!(expected_call)));
    assert_all_strings(&extra["call_ref"]);
    let tool = transcript
        .iter()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool => {
                Some(message.clone())
            }
            _ => None,
        })
        .expect("tool");
    let ContentBlock::ToolResult { extra, .. } = &tool.content[0] else {
        panic!("ToolResult");
    };
    assert_eq!(extra.get("call_ref"), Some(&json!(expected_call)));
    assert_eq!(extra.get("call_id"), None);
    assert_all_strings(&extra["call_ref"]);

    // The model-facing projection keeps the original message structure: runtime refs are not
    // mixed into provider-visible tool block extras.
    let next_model = model_op(&step5);
    let projected_assistant = next_model
        .messages
        .iter()
        .find(|message| message.role == MessageRole::Assistant)
        .expect("projected assistant");
    let ContentBlock::ToolUse { extra, .. } = &projected_assistant.content[0] else {
        panic!("projected ToolUse");
    };
    assert!(
        !extra.contains_key("call_ref"),
        "model input must keep its original tool block extra: {extra:?}"
    );
}

#[test]
fn ordered_duplicate_labels_get_distinct_call_refs_and_no_op_ref_without_execution() {
    let session = "sess-seq";
    let root = ThreadId::new("root");
    let mut runtime = Runtime::new(config(session, Vec::new()), ms(100)).expect("runtime");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root);
    let first = runtime.step(ms(100)).unwrap();
    let model = model_op(&first);
    let fake = json!({
        "session_id": "sess-seq",
        "thread_id": "root",
        "run_id": "1",
        "step_id": "1",
        "call_index": "0",
    });
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![
                    ToolCall {
                        call_id: ToolCallId::new("dup"),
                        name: "missing".to_string(),
                        arguments: json!({"n": 0}),
                        extra: BTreeMap::new(),
                    },
                    ToolCall {
                        call_id: ToolCallId::new("dup"),
                        name: "missing".to_string(),
                        arguments: json!({"n": 1}),
                        extra: BTreeMap::new(),
                    },
                ],
                Some(fake),
            ),
        ))
        .unwrap();
    let step = runtime.step(ms(110)).unwrap();
    let completed: Vec<(usize, CallRef, Option<OpRef>)> = step
        .events
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_index,
                call_ref,
                op_ref,
                ..
            } => Some((
                *call_index,
                call_ref.clone().expect("call_ref"),
                op_ref.clone(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        completed,
        vec![
            (0, call_ref(session, "root", 1, 1, 0), None),
            (1, call_ref(session, "root", 1, 1, 1), None),
        ]
    );

    let transcript = runtime.inspect_thread(&root).unwrap().transcript;
    let assistant = transcript
        .iter()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant => {
                Some(message.clone())
            }
            _ => None,
        })
        .expect("assistant");
    let refs: Vec<Value> = assistant
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse { extra, .. } => extra.get("call_ref").cloned(),
            _ => None,
        })
        .collect();
    assert_eq!(
        refs,
        vec![
            json!(call_ref(session, "root", 1, 1, 0)),
            json!(call_ref(session, "root", 1, 1, 1)),
        ]
    );
    let results: Vec<Value> = transcript
        .iter()
        .filter_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool => {
                Some(message.content.clone())
            }
            _ => None,
        })
        .flatten()
        .filter_map(|block| match block {
            ContentBlock::ToolResult { extra, .. } => extra.get("call_ref").cloned(),
            _ => None,
        })
        .collect();
    assert_eq!(
        results,
        vec![
            json!(call_ref(session, "root", 1, 1, 0)),
            json!(call_ref(session, "root", 1, 1, 1)),
        ]
    );
}

#[test]
fn recovery_keeps_call_ref_and_switches_op_ref_to_the_new_generation() {
    let session = "sess-recover";
    let root = ThreadId::new("root");
    let config = config(session, vec![spec("shell", false, true)]);
    let mut runtime = Runtime::new(config.clone(), ms(100)).unwrap();
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root);
    let first = runtime.step(ms(100)).unwrap();
    let model = model_op(&first);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: ToolCallId::new("c1"),
                    name: "shell".to_string(),
                    arguments: json!({"cmd": "echo hi"}),
                    extra: BTreeMap::new(),
                }],
                None,
            ),
        ))
        .unwrap();
    let step2 = runtime.step(ms(110)).unwrap();
    let auth = step2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool");
    let decision =
        ToolAuthorizationDecision::require_approval(json!({"cmd": "echo hi"}), "pol-1").unwrap();
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            decision,
        ))
        .unwrap();
    let step3 = runtime.step(ms(120)).unwrap();
    let old_approval = step3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RequestApproval(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RequestApproval");
    let entries = BTreeMap::from([(
        root.clone(),
        runtime.inspect_thread(&root).unwrap().transcript,
    )]);

    let (mut recovered, recovery) = Runtime::recover(
        config,
        runtime.checkpoint(),
        entries,
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover");
    let new_approval = recovery
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RequestApproval(op) => Some(op.clone()),
            _ => None,
        })
        .expect("re-preserved RequestApproval");
    assert_ne!(new_approval.operation_id, old_approval.operation_id);
    let event = recovery
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ApprovalRequested {
                call_ref, op_ref, ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ApprovalRequested after recover");
    let expected_call = call_ref(session, "root", 1, 1, 0);
    assert_eq!(event.0, Some(expected_call.clone()));
    assert_eq!(event.1, Some(op_ref(session, 2, new_approval.operation_id)));
    let pending = recovered.pending_approvals();
    assert_eq!(pending[0].call_ref, Some(expected_call.clone()));
    assert_eq!(
        pending[0].op_ref,
        Some(op_ref(session, 2, new_approval.operation_id))
    );

    // Approve and execute under the recovered generation.
    let decision_meta = match &new_approval {
        agentkit_runtime_core::RequestApprovalOperation {
            args_hash,
            policy_version,
            ..
        } => (args_hash.clone(), policy_version.clone()),
    };
    recovered
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("resolve-2"),
            thread_id: root.clone(),
            runtime_incarnation: new_approval.runtime_incarnation,
            operation_id: new_approval.operation_id,
            call_id: new_approval.call_id.clone(),
            args_hash: decision_meta.0,
            policy_version: decision_meta.1,
            decision: agentkit_runtime_core::ApprovalDecision::Approve,
            reason: None,
        }))
        .unwrap();
    let step4 = recovered.step(ms(210)).unwrap();
    let run_tool = step4
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool after recover");
    recovered
        .ingest_result(OperationResult::tool_ok(
            run_tool.runtime_incarnation,
            run_tool.operation_id,
            root.clone(),
            run_tool.run_id,
            run_tool.step_id,
            run_tool.call_id.clone(),
            json!({"stdout": "hi"}),
        ))
        .unwrap();
    let step5 = recovered.step(ms(220)).unwrap();
    let completed = step5
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_ref, op_ref, ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("ToolCallCompleted after recover");
    assert_eq!(completed.0, Some(expected_call));
    assert_eq!(completed.1, Some(op_ref(session, 2, run_tool.operation_id)));
}

#[test]
fn recovery_settles_an_old_running_call_with_its_original_op_ref() {
    let session = "sess-recover-old";
    let root = ThreadId::new("root");
    let mut config = config(session, vec![spec("read", true, false)]);
    config.tool_authorization_mode = agentkit_runtime_core::ToolAuthorizationMode::SkipInTests;
    let mut runtime = Runtime::new(config.clone(), ms(100)).unwrap();
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root);
    let first = runtime.step(ms(100)).unwrap();
    let model = model_op(&first);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: ToolCallId::new("c1"),
                    name: "read".to_string(),
                    arguments: json!({"path": "a"}),
                    extra: BTreeMap::new(),
                }],
                None,
            ),
        ))
        .unwrap();
    let step2 = runtime.step(ms(110)).unwrap();
    let run_tool = step2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool");
    let entries = BTreeMap::from([(
        root.clone(),
        runtime.inspect_thread(&root).unwrap().transcript,
    )]);
    let (_recovered, recovery) = Runtime::recover(
        config,
        runtime.checkpoint(),
        entries,
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover");
    let completed = recovery
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_ref, op_ref, ..
            } => Some((call_ref.clone(), op_ref.clone())),
            _ => None,
        })
        .expect("recovered completion");
    assert_eq!(
        completed,
        (
            Some(call_ref(session, "root", 1, 1, 0)),
            Some(op_ref(session, 1, run_tool.operation_id))
        )
    );
}

#[test]
fn fork_copies_source_call_refs_and_child_uses_its_own_identity() {
    let session = "sess-fork";
    let root = ThreadId::new("root");
    let mut config = config(session, vec![spec("read", true, false)]);
    config.tool_authorization_mode = agentkit_runtime_core::ToolAuthorizationMode::SkipInTests;
    config.enable_collab_tools = true;
    let mut runtime = Runtime::new(config, ms(100)).unwrap();
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root);
    let first = runtime.step(ms(100)).unwrap();
    let model = model_op(&first);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: ToolCallId::new("read-1"),
                    name: "read".to_string(),
                    arguments: json!({"path": "a"}),
                    extra: BTreeMap::new(),
                }],
                None,
            ),
        ))
        .unwrap();
    let step2 = runtime.step(ms(110)).unwrap();
    let run_tool = step2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool");
    runtime
        .ingest_result(OperationResult::tool_ok(
            run_tool.runtime_incarnation,
            run_tool.operation_id,
            root.clone(),
            run_tool.run_id,
            run_tool.step_id,
            run_tool.call_id.clone(),
            json!({"text": "value"}),
        ))
        .unwrap();
    let step3 = runtime.step(ms(120)).unwrap();
    let model = model_op(&step3);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: ToolCallId::new("fork-1"),
                    name: "spawn_agent".to_string(),
                    arguments: json!({"mode": "fork", "task": "child task"}),
                    extra: BTreeMap::new(),
                }],
                None,
            ),
        ))
        .unwrap();
    let spawned = runtime.step(ms(130)).unwrap();
    let child = spawned.new_threads[0].thread_id.clone();
    let source_call = call_ref(session, "root", 1, 1, 0);

    let child_seed: Vec<&TranscriptEntry> = spawned
        .new_entries
        .iter()
        .filter(|delta| delta.thread_id == child)
        .map(|delta| &delta.entry)
        .collect();
    let source_refs: Vec<Value> = child_seed
        .iter()
        .filter_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } => Some(&message.content),
            _ => None,
        })
        .flatten()
        .filter_map(|block| match block {
            ContentBlock::ToolUse { extra, .. } | ContentBlock::ToolResult { extra, .. } => {
                extra.get("call_ref").cloned()
            }
            _ => None,
        })
        .collect();
    assert!(
        source_refs.len() >= 2,
        "fork seed must carry the parent's request and result refs: {source_refs:?}"
    );
    assert!(
        source_refs.iter().all(|value| *value == json!(source_call)),
        "inherited history keeps its source call identity: {source_refs:?}"
    );

    // A new tool call in the child gets the child thread/run/step identity.
    let child_model = spawned
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) if op.thread_id == child => Some(op.clone()),
            _ => None,
        })
        .expect("child RunModel");
    assert_ne!(child_model.run_id, model.run_id);
    let child_call = call_ref(
        session,
        child.as_str(),
        child_model.run_id.0,
        child_model.step_id.0,
        0,
    );
    runtime
        .ingest_result(OperationResult::model_ok(
            child_model.runtime_incarnation,
            child_model.operation_id,
            child.clone(),
            child_model.run_id,
            child_model.step_id,
            child_model.attempt,
            false,
            call_response(
                vec![ToolCall {
                    call_id: ToolCallId::new("read-2"),
                    name: "read".to_string(),
                    arguments: json!({"path": "b"}),
                    extra: BTreeMap::new(),
                }],
                None,
            ),
        ))
        .unwrap();
    let child_step = runtime.step(ms(140)).unwrap();
    let child_assistant = child_step
        .new_entries
        .iter()
        .filter(|delta| delta.thread_id == child)
        .find_map(|delta| match &delta.entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant => {
                Some(message.clone())
            }
            _ => None,
        })
        .expect("child assistant");
    let ContentBlock::ToolUse { extra, .. } = &child_assistant.content[0] else {
        panic!("child ToolUse");
    };
    assert_eq!(extra.get("call_ref"), Some(&json!(child_call)));
}

#[test]
fn old_tool_payload_without_refs_decodes_and_new_refs_roundtrip() {
    let old: RuntimeEventPayload = serde_json::from_value(json!({
        "event_type": "tool_call_completed",
        "call_index": 0,
        "call_id": "c1",
        "tool_name": "bash",
        "is_error": false,
        "side_effect_status": "none",
    }))
    .expect("old payload decodes");
    let RuntimeEventPayload::ToolCallCompleted {
        call_ref: old_call_ref,
        op_ref: old_op_ref,
        ..
    } = old
    else {
        panic!("ToolCallCompleted");
    };
    assert_eq!((old_call_ref, old_op_ref), (None, None));

    let new = RuntimeEventPayload::ToolCallCompleted {
        call_index: 0,
        call_id: ToolCallId::new("c1"),
        tool_name: "bash".to_string(),
        is_error: false,
        side_effect_status: agentkit_runtime_core::SideEffectStatus::None,
        error_code: None,
        call_ref: Some(call_ref("s", "t", 1, 2, 0)),
        op_ref: Some(op_ref("s", 3, OperationId(4))),
    };
    let value = serde_json::to_value(&new).expect("serialize");
    assert_all_strings(&value["call_ref"]);
    assert_all_strings(&value["op_ref"]);
    assert_eq!(value["call_ref"]["call_index"], "0");
    assert_eq!(value["op_ref"]["operation_id"], "4");
    assert_eq!(
        serde_json::from_value::<RuntimeEventPayload>(value).expect("roundtrip"),
        new
    );
}
