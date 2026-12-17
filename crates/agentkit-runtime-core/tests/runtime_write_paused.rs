//! Ticket 18 Runtime contract: proven write-pause interceptions block unstarted writes,
//! preserve in-flight receipts and valid approvals, and end the blocked Run without another
//! model round.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CallDisposition, CallRef, CanonicalMessage, CommandId, ContentBlock,
    LogicalTime, MessageRole, ModelResponse, OpRef, Operation, OperationError, OperationResult,
    PromptCommand, RecoveryPolicy, RemainingEffect, ResolveApprovalCommand, RunOutcome,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId,
    SideEffectStatus, StepMode, StepOutput, ThreadId, ThreadStatus, ToolAuthorizationDecision,
    ToolAuthorizationMode, ToolCall, ToolCallId, ToolEvidence, ToolFailureKind, ToolSpec,
    TranscriptEntryKind,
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

fn attach(config: RuntimeConfig, thread: &str) -> Runtime {
    let mut runtime = Runtime::new(config, ms(100)).expect("runtime");
    runtime
        .attach_thread(AttachThreadSpec::new(ThreadId::new(thread)))
        .expect("attach");
    runtime
}

fn prompt(runtime: &mut Runtime, command: &str, thread: &str) {
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(command),
            ThreadId::new(thread),
            "go",
        )))
        .expect("prompt");
}

fn tool_response(calls: Vec<ToolCall>) -> ModelResponse {
    let content = calls
        .iter()
        .map(|call| ContentBlock::ToolUse {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            extra: BTreeMap::new(),
        })
        .collect();
    ModelResponse::from_message(CanonicalMessage {
        role: MessageRole::Assistant,
        content,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    })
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

fn tool_call(id: &str, tool: &str, target: &str) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(id),
        name: tool.to_string(),
        arguments: json!({"path": target}),
        extra: BTreeMap::new(),
    }
}

#[derive(Debug)]
struct CompletedEvent {
    call_id: ToolCallId,
    is_error: bool,
    side_effect_status: SideEffectStatus,
    error_code: Option<String>,
    op_ref: Option<OpRef>,
}

fn completed_events(step: &StepOutput) -> Vec<CompletedEvent> {
    step.events
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_id,
                is_error,
                side_effect_status,
                error_code,
                op_ref,
                ..
            } => Some(CompletedEvent {
                call_id: call_id.clone(),
                is_error: *is_error,
                side_effect_status: *side_effect_status,
                error_code: error_code.clone(),
                op_ref: op_ref.clone(),
            }),
            _ => None,
        })
        .collect()
}

fn run_outcome(step: &StepOutput) -> Option<RunOutcome> {
    step.events.iter().find_map(|event| match &event.payload {
        RuntimeEventPayload::RunSettled { outcome, .. } => Some(outcome.clone()),
        _ => None,
    })
}

#[derive(Debug)]
struct ToolResultView {
    call_id: String,
    content: Value,
    is_error: bool,
    extra: BTreeMap<String, Value>,
}

fn tool_results(runtime: &Runtime, root: &ThreadId) -> Vec<ToolResultView> {
    runtime
        .inspect_thread(root)
        .expect("thread")
        .transcript
        .iter()
        .filter_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Tool => {
                Some(message.content.clone())
            }
            _ => None,
        })
        .flatten()
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => Some(ToolResultView {
                call_id: call_id.as_str().to_string(),
                content,
                is_error,
                extra,
            }),
            _ => None,
        })
        .collect()
}

fn call_ref(
    session: &str,
    root: &ThreadId,
    run_id: agentkit_runtime_core::RunId,
    step_id: agentkit_runtime_core::StepId,
    index: usize,
) -> CallRef {
    CallRef::from_ids(&SessionId::new(session), root, run_id, step_id, index)
}

fn op_ref(session: &str, run: &RunToolOperation) -> OpRef {
    OpRef::from_ids(
        &SessionId::new(session),
        run.runtime_incarnation,
        run.operation_id,
    )
}

struct SingleRunning {
    runtime: Runtime,
    root: ThreadId,
    run_tool: RunToolOperation,
    op_ref: OpRef,
}

fn start_single(session: &str, tool: ToolSpec, auth_mode: ToolAuthorizationMode) -> SingleRunning {
    let root = ThreadId::new("root");
    let tool_name = tool.name.clone();
    let mut cfg = config(session, vec![tool]);
    cfg.tool_authorization_mode = auth_mode;
    let mut runtime = attach(cfg, "root");
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("model");
    let model = model_op(&s1);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_response(vec![tool_call("call-1", &tool_name, "a.txt")]),
        ))
        .expect("model result");
    let mut step = runtime.step(ms(110)).expect("authorize or run");
    if let Some(auth) = step
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
    {
        runtime
            .ingest_result(OperationResult::authorize_tool_ok(
                auth.runtime_incarnation,
                auth.operation_id,
                root.clone(),
                auth.run_id,
                auth.step_id,
                auth.call_id,
                ToolAuthorizationDecision::allow(auth.raw_arguments).expect("allow"),
            ))
            .expect("auth result");
        step = runtime.step(ms(120)).expect("run");
    }
    let run_tool = step
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool");
    let op_ref = op_ref(session, &run_tool);
    SingleRunning {
        runtime,
        root,
        run_tool,
        op_ref,
    }
}

struct SharedRunning {
    config: RuntimeConfig,
    runtime: Runtime,
    root: ThreadId,
    runs: Vec<RunToolOperation>,
    op_refs: Vec<OpRef>,
    call_refs: Vec<CallRef>,
}

fn start_two_shared_writes(session: &str) -> SharedRunning {
    let root = ThreadId::new("root");
    let cfg = config(session, vec![spec("write_shared", false, false)]);
    let mut runtime = attach(cfg.clone(), "root");
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("model");
    let model = model_op(&s1);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_response(vec![
                tool_call("c0", "write_shared", "a.txt"),
                tool_call("c1", "write_shared", "b.txt"),
            ]),
        ))
        .expect("model result");
    let s2 = runtime.step(ms(110)).expect("authorize");
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|operation| match operation {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in auths {
        runtime
            .ingest_result(OperationResult::authorize_tool_ok(
                auth.runtime_incarnation,
                auth.operation_id,
                root.clone(),
                auth.run_id,
                auth.step_id,
                auth.call_id,
                ToolAuthorizationDecision::allow(auth.raw_arguments).expect("allow"),
            ))
            .expect("auth result");
    }
    let s3 = runtime.step(ms(120)).expect("run tools");
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|operation| match operation {
            Operation::RunTool(op) => op.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    let op_refs = runs.iter().map(|run| op_ref(session, run)).collect();
    let call_refs = runs
        .iter()
        .enumerate()
        .map(|(index, run)| call_ref(session, &root, run.run_id, run.step_id, index))
        .collect();
    SharedRunning {
        config: cfg,
        runtime,
        root,
        runs,
        op_refs,
        call_refs,
    }
}

/// Sequential batch whose first write was proven paused while its second write awaits approval.
fn paused_sequential_waiting_approval(
    session: &str,
    approval_timeout_ms: Option<u64>,
) -> (Runtime, ThreadId) {
    let root = ThreadId::new("root");
    let mut cfg = config(session, vec![spec("write_seq", false, true)]);
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    let mut runtime = attach(cfg, "root");
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("model");
    let model = model_op(&s1);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_response(vec![
                tool_call("a", "write_seq", "a.txt"),
                tool_call("b", "write_seq", "b.txt"),
            ]),
        ))
        .expect("model result");
    let s2 = runtime.step(ms(110)).expect("authorize a");
    let auth_a = s2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool a");
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth_a.runtime_incarnation,
            auth_a.operation_id,
            root.clone(),
            auth_a.run_id,
            auth_a.step_id,
            auth_a.call_id,
            ToolAuthorizationDecision::allow(auth_a.raw_arguments).expect("allow"),
        ))
        .expect("auth a");
    let s3 = runtime.step(ms(120)).expect("run a");
    let run_a = s3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool a");
    runtime
        .ingest_result(OperationResult::write_paused(
            run_a.runtime_incarnation,
            run_a.operation_id,
            root.clone(),
            run_a.run_id,
            run_a.step_id,
            run_a.call_id.clone(),
            "task writes paused: unknown write",
        ))
        .expect("write paused a");
    let proof = op_ref(session, &run_a);
    let s4 = runtime
        .step_with_proofs(ms(130), StepMode::Normal, &[proof])
        .expect("pause a");
    let auth_b = s4
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool b");
    let mut decision =
        ToolAuthorizationDecision::require_approval(json!({"path": "b.txt"}), "pol-1")
            .expect("require approval");
    if let Some(timeout) = approval_timeout_ms {
        decision = decision.with_approval_timeout_ms(timeout);
    }
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth_b.runtime_incarnation,
            auth_b.operation_id,
            root.clone(),
            auth_b.run_id,
            auth_b.step_id,
            auth_b.call_id,
            decision,
        ))
        .expect("auth b");
    runtime.step(ms(140)).expect("request approval b");
    (runtime, root)
}

#[test]
fn write_paused_blocks_approved_writes_allows_read_only_and_ends_blocked_run() {
    let session = "wp-blocked";
    let root = ThreadId::new("root");
    let mut cfg = config(
        session,
        vec![spec("write_seq", false, true), spec("read_seq", true, true)],
    );
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let mut runtime = attach(cfg, "root");
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("model");
    let model = model_op(&s1);
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_response(vec![
                tool_call("a", "write_seq", "a.txt"),
                tool_call("b", "write_seq", "b.txt"),
                tool_call("c", "read_seq", "c.txt"),
            ]),
        ))
        .expect("model result");
    let s2 = runtime.step(ms(110)).expect("run a");
    let run_a = s2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool a");
    assert_eq!(s2.operations.len(), 1);
    let op_ref_a = op_ref(session, &run_a);
    let call_refs = (0..3)
        .map(|index| call_ref(session, &root, run_a.run_id, run_a.step_id, index))
        .collect::<Vec<_>>();

    runtime
        .ingest_result(OperationResult::write_paused(
            run_a.runtime_incarnation,
            run_a.operation_id,
            root.clone(),
            run_a.run_id,
            run_a.step_id,
            run_a.call_id,
            "task writes paused: unknown write",
        ))
        .expect("write paused result");
    let s3 = runtime
        .step_with_proofs(ms(120), StepMode::Normal, std::slice::from_ref(&op_ref_a))
        .expect("pause step");

    assert_eq!(s3.call_facts.len(), 2, "{:?}", s3.call_facts);
    let fact_a = s3
        .call_facts
        .iter()
        .find(|fact| fact.call == call_refs[0])
        .expect("A fact");
    assert_eq!(fact_a.disposition, CallDisposition::NotStarted);
    assert_eq!(fact_a.execution.as_ref(), Some(&op_ref_a));
    assert_eq!(fact_a.remaining_effect, RemainingEffect::None);
    assert_eq!(fact_a.uncertainty_reason, None);

    let fact_b = s3
        .call_facts
        .iter()
        .find(|fact| fact.call == call_refs[1])
        .expect("B fact");
    assert_eq!(fact_b.disposition, CallDisposition::NotStarted);
    assert_eq!(fact_b.remaining_effect, RemainingEffect::None);
    assert_eq!(
        fact_b.execution, None,
        "B was approved but never issued a RunTool intent"
    );

    let events = completed_events(&s3);
    assert_eq!(events.len(), 2);
    let event_a = events
        .iter()
        .find(|event| event.call_id == ToolCallId::new("a"))
        .expect("A event");
    assert!(event_a.is_error);
    assert_eq!(event_a.side_effect_status, SideEffectStatus::None);
    assert_eq!(event_a.error_code.as_deref(), Some("tool_write_paused"));
    assert_eq!(event_a.op_ref.as_ref(), Some(&op_ref_a));
    let event_b = events
        .iter()
        .find(|event| event.call_id == ToolCallId::new("b"))
        .expect("B event");
    assert_eq!(event_b.side_effect_status, SideEffectStatus::None);
    assert_eq!(event_b.error_code.as_deref(), Some("tool_write_paused"));
    assert_eq!(event_b.op_ref, None);

    let run_c = s3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("read-only RunTool C");
    assert_eq!(run_c.call_id, ToolCallId::new("c"));
    assert_eq!(
        s3.operations
            .iter()
            .filter(|operation| matches!(operation, Operation::RunTool(_)))
            .count(),
        1,
        "approved writable B must not start while read-only C is allowed"
    );
    assert!(
        s3.operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_)))
    );
    assert!(run_outcome(&s3).is_none());
    assert!(tool_results(&runtime, &root).is_empty());
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );

    let op_ref_c = op_ref(session, &run_c);
    runtime
        .ingest_result(OperationResult::tool_ok(
            run_c.runtime_incarnation,
            run_c.operation_id,
            root.clone(),
            run_c.run_id,
            run_c.step_id,
            run_c.call_id,
            json!({"text": "read ok"}),
        ))
        .expect("read result");
    let s4 = runtime.step(ms(130)).expect("finish batch");

    assert_eq!(s4.call_facts.len(), 1);
    assert_eq!(s4.call_facts[0].call, call_refs[2]);
    assert_eq!(s4.call_facts[0].disposition, CallDisposition::ReturnedOk);
    assert_eq!(s4.call_facts[0].execution.as_ref(), Some(&op_ref_c));
    match run_outcome(&s4).expect("blocked RunSettled") {
        RunOutcome::Failed { error } => {
            assert!(error.is_write_paused());
            assert_eq!(error.code, "tool_write_paused");
            assert_eq!(error.message, "task writes paused: unknown write");
            assert_eq!(error.side_effect_status, SideEffectStatus::None);
        }
        other => panic!("expected Failed(write_paused), got {other:?}"),
    }
    assert!(
        s4.operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_))),
        "blocked Run must not dispatch another model call"
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    let results = tool_results(&runtime, &root);
    assert_eq!(
        results
            .iter()
            .map(|r| r.call_id.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b", "c"]
    );
    for (result, expected_code) in results
        .iter()
        .zip(["tool_write_paused", "tool_write_paused"])
    {
        assert!(result.is_error);
        assert_eq!(result.content["code"], expected_code);
        assert_eq!(result.content["side_effect_status"], "none");
        assert_eq!(result.extra.get("side_effect_status"), Some(&json!("none")));
    }
    assert!(!results[2].is_error);
    assert_eq!(results[2].content, json!({"text": "read ok"}));
    let final_events = completed_events(&s4);
    assert_eq!(final_events.len(), 1);
    assert_eq!(final_events[0].call_id, ToolCallId::new("c"));
}

#[test]
fn in_flight_write_settles_by_real_receipt_then_blocked_run_ends() {
    let session = "wp-inflight";
    let mut shared = start_two_shared_writes(session);
    shared
        .runtime
        .ingest_result(OperationResult::write_paused(
            shared.runs[0].runtime_incarnation,
            shared.runs[0].operation_id,
            shared.root.clone(),
            shared.runs[0].run_id,
            shared.runs[0].step_id,
            shared.runs[0].call_id.clone(),
            "task writes paused: unknown write",
        ))
        .expect("write paused c0");
    let s = shared
        .runtime
        .step_with_proofs(ms(130), StepMode::Normal, &[shared.op_refs[0].clone()])
        .expect("pause one in-flight write");
    assert_eq!(s.call_facts.len(), 1);
    assert_eq!(s.call_facts[0].call, shared.call_refs[0]);
    assert_eq!(s.call_facts[0].disposition, CallDisposition::NotStarted);
    assert_eq!(s.call_facts[0].execution.as_ref(), Some(&shared.op_refs[0]));
    assert!(run_outcome(&s).is_none(), "in-flight c1 must settle first");
    assert!(s.operations.is_empty());
    assert_eq!(
        shared.runtime.inspect_thread(&shared.root).unwrap().status,
        ThreadStatus::Running
    );

    let evidence = ToolEvidence::verified(vec!["workspace:/b.txt@sha256:bbb".to_string()]);
    shared
        .runtime
        .ingest_result(OperationResult::tool_ok_with_evidence(
            shared.runs[1].runtime_incarnation,
            shared.runs[1].operation_id,
            shared.root.clone(),
            shared.runs[1].run_id,
            shared.runs[1].step_id,
            shared.runs[1].call_id.clone(),
            json!({"ok": true}),
            evidence.clone(),
        ))
        .expect("real c1 receipt");
    let s2 = shared.runtime.step(ms(140)).expect("finish batch");
    assert_eq!(s2.call_facts.len(), 1);
    let fact_c1 = &s2.call_facts[0];
    assert_eq!(fact_c1.call, shared.call_refs[1]);
    assert_eq!(fact_c1.disposition, CallDisposition::ReturnedOk);
    assert_eq!(fact_c1.execution.as_ref(), Some(&shared.op_refs[1]));
    assert_eq!(fact_c1.verified_refs, evidence.verified_refs);
    assert_eq!(fact_c1.remaining_effect, RemainingEffect::None);
    match run_outcome(&s2).expect("blocked RunSettled") {
        RunOutcome::Failed { error } => {
            assert!(error.is_write_paused());
            assert_eq!(error.side_effect_status, SideEffectStatus::Committed);
        }
        other => panic!("expected Failed(write_paused), got {other:?}"),
    }
    assert!(
        s2.operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_)))
    );
    let completed = completed_events(&s2);
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].call_id, ToolCallId::new("c1"));
    assert_eq!(completed[0].side_effect_status, SideEffectStatus::Committed);
    let results = tool_results(&shared.runtime, &shared.root);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call_id, "c0");
    assert_eq!(results[0].content["code"], "tool_write_paused");
    assert_eq!(results[0].content["side_effect_status"], "none");
    assert_eq!(results[1].call_id, "c1");
    assert!(!results[1].is_error);
}

#[test]
fn non_pause_errors_and_unproven_or_readonly_interceptions_do_not_block() {
    // Ordinary proven tool_not_started does not pause the batch; next model round runs.
    let mut ordinary = start_single(
        "wp-not-started",
        spec("write_seq", false, true),
        ToolAuthorizationMode::SkipInTests,
    );
    ordinary
        .runtime
        .ingest_result(OperationResult::tool_not_started(
            ordinary.run_tool.runtime_incarnation,
            ordinary.run_tool.operation_id,
            ordinary.root.clone(),
            ordinary.run_tool.run_id,
            ordinary.run_tool.step_id,
            ordinary.run_tool.call_id.clone(),
            "cancelled before start",
        ))
        .expect("not started receipt");
    let s = ordinary
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &[ordinary.op_ref.clone()])
        .expect("not started step");
    assert_eq!(s.call_facts.len(), 1);
    assert_eq!(s.call_facts[0].disposition, CallDisposition::NotStarted);
    assert!(run_outcome(&s).is_none());
    assert!(
        s.operations
            .iter()
            .any(|operation| matches!(operation, Operation::RunModel(_)))
    );

    // write_paused without a matching proof is an ordinary ReturnedError, no pause.
    let mut unproven = start_single(
        "wp-unproven",
        spec("write_seq", false, true),
        ToolAuthorizationMode::SkipInTests,
    );
    unproven
        .runtime
        .ingest_result(OperationResult::write_paused(
            unproven.run_tool.runtime_incarnation,
            unproven.run_tool.operation_id,
            unproven.root.clone(),
            unproven.run_tool.run_id,
            unproven.run_tool.step_id,
            unproven.run_tool.call_id.clone(),
            "task writes paused",
        ))
        .expect("unproven write paused");
    let s = unproven.runtime.step(ms(200)).expect("unproven step");
    assert_eq!(s.call_facts.len(), 1);
    assert_eq!(s.call_facts[0].disposition, CallDisposition::ReturnedError);
    assert!(run_outcome(&s).is_none());
    assert!(
        s.operations
            .iter()
            .any(|operation| matches!(operation, Operation::RunModel(_)))
    );

    // A normal error whose message only mentions pause wording never pauses the batch.
    let mut text_only = start_single(
        "wp-text-only",
        spec("write_seq", false, true),
        ToolAuthorizationMode::SkipInTests,
    );
    text_only
        .runtime
        .ingest_result(OperationResult::tool_err(
            text_only.run_tool.runtime_incarnation,
            text_only.run_tool.operation_id,
            text_only.root.clone(),
            text_only.run_tool.run_id,
            text_only.run_tool.step_id,
            text_only.run_tool.call_id.clone(),
            OperationError::tool(
                ToolFailureKind::ExecutionFailed,
                "tool_write_paused: task writes paused",
                SideEffectStatus::Unknown,
            ),
        ))
        .expect("text error receipt");
    let s = text_only
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &[text_only.op_ref.clone()])
        .expect("text error step");
    assert_eq!(s.call_facts.len(), 1);
    assert_eq!(s.call_facts[0].disposition, CallDisposition::ReturnedError);
    assert_eq!(s.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    assert!(run_outcome(&s).is_none());
    assert!(
        s.operations
            .iter()
            .any(|operation| matches!(operation, Operation::RunModel(_)))
    );

    // A read-only call with an explicit write_paused error does not pause the task.
    let mut readonly = start_single(
        "wp-readonly",
        spec("read_seq", true, true),
        ToolAuthorizationMode::SkipInTests,
    );
    readonly
        .runtime
        .ingest_result(OperationResult::write_paused(
            readonly.run_tool.runtime_incarnation,
            readonly.run_tool.operation_id,
            readonly.root.clone(),
            readonly.run_tool.run_id,
            readonly.run_tool.step_id,
            readonly.run_tool.call_id.clone(),
            "task writes paused",
        ))
        .expect("readonly write paused");
    let s = readonly
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &[readonly.op_ref.clone()])
        .expect("readonly step");
    assert_eq!(s.call_facts.len(), 1);
    assert_eq!(s.call_facts[0].disposition, CallDisposition::NotStarted);
    assert_eq!(s.call_facts[0].remaining_effect, RemainingEffect::None);
    assert!(run_outcome(&s).is_none());
    assert!(
        s.operations
            .iter()
            .any(|operation| matches!(operation, Operation::RunModel(_)))
    );
}

#[test]
fn valid_quiescent_approvals_survive_finalize_and_deny_uses_existing_path() {
    let (mut runtime, root) = paused_sequential_waiting_approval("wp-approval", None);
    let root2 = ThreadId::new("root2");
    runtime
        .attach_thread(AttachThreadSpec::new(root2.clone()))
        .expect("attach root2");
    prompt(&mut runtime, "p2", "root2");
    let m2 = model_op(&runtime.step(ms(150)).expect("root2 model"));
    runtime
        .ingest_result(OperationResult::model_ok(
            m2.runtime_incarnation,
            m2.operation_id,
            root2.clone(),
            m2.run_id,
            m2.step_id,
            m2.attempt,
            false,
            tool_response(vec![tool_call("other", "write_seq", "other.txt")]),
        ))
        .expect("root2 model result");
    let a2 = runtime
        .step(ms(160))
        .expect("root2 auth")
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("root2 AuthorizeTool");
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            a2.runtime_incarnation,
            a2.operation_id,
            root2.clone(),
            a2.run_id,
            a2.step_id,
            a2.call_id,
            ToolAuthorizationDecision::require_approval(json!({"path": "other.txt"}), "pol-1")
                .expect("require approval"),
        ))
        .expect("root2 require approval");
    runtime.step(ms(170)).expect("root2 request approval");

    let pending_before = runtime.pending_approvals();
    assert_eq!(pending_before.len(), 2);
    assert!(pending_before.iter().any(|p| p.thread_id == root));
    assert!(pending_before.iter().any(|p| p.thread_id == root2));

    // Finalize must not auto-abort either quiescent valid approval.
    let finalize = runtime
        .step_with_mode(
            ms(300),
            StepMode::Finalize {
                reason: "shutdown".to_string(),
            },
        )
        .expect("finalize preserves approvals");
    assert!(finalize.call_facts.is_empty());
    assert!(completed_events(&finalize).is_empty());
    assert!(run_outcome(&finalize).is_none());
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(
        runtime.inspect_thread(&root2).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(runtime.pending_approvals().len(), 2);

    // Denying the paused batch's approval keeps the normal approval-denied path and then ends
    // the blocked Run without another model round; root2's approval stays intact.
    let pending = runtime
        .pending_approvals()
        .into_iter()
        .find(|p| p.thread_id == root)
        .expect("root pending approval");
    runtime
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("deny-b"),
            thread_id: root.clone(),
            runtime_incarnation: pending.runtime_incarnation,
            operation_id: pending.operation_id,
            call_id: pending.call_id.clone(),
            args_hash: pending.args_hash.clone(),
            policy_version: pending.policy_version.clone(),
            decision: agentkit_runtime_core::ApprovalDecision::Deny,
            reason: Some("no".to_string()),
        }))
        .expect("deny command");
    let denied = runtime.step(ms(310)).expect("deny step");
    assert!(denied.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ApprovalResolved {
            outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Denied,
            ..
        }
    )));
    match run_outcome(&denied).expect("blocked RunSettled") {
        RunOutcome::Failed { error } => {
            assert!(error.is_write_paused());
            assert_eq!(error.message, "task writes paused: unknown write");
        }
        other => panic!("expected Failed(write_paused), got {other:?}"),
    }
    assert!(
        denied
            .operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_)))
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(
        runtime.inspect_thread(&root2).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(runtime.pending_approvals().len(), 1);
    assert_eq!(runtime.pending_approvals()[0].thread_id, root2);
    let results = tool_results(&runtime, &root);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call_id, "a");
    assert_eq!(results[0].content["code"], "tool_write_paused");
    assert_eq!(results[1].call_id, "b");
    assert_eq!(results[1].content["code"], "approval_denied");
    assert_eq!(results[1].content["side_effect_status"], "none");
}

#[test]
fn approval_expiry_in_paused_batch_uses_existing_path_and_ends_blocked_run() {
    let (mut runtime, root) = paused_sequential_waiting_approval("wp-expiry", Some(50));
    let out = runtime.step(ms(190)).expect("approval expiry step");
    assert!(out.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ApprovalResolved {
            outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Expired,
            ..
        }
    )));
    match run_outcome(&out).expect("blocked RunSettled") {
        RunOutcome::Failed { error } => {
            assert!(error.is_write_paused());
            assert_eq!(error.message, "task writes paused: unknown write");
        }
        other => panic!("expected Failed(write_paused), got {other:?}"),
    }
    assert!(
        out.operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_)))
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    let results = tool_results(&runtime, &root);
    assert_eq!(results.len(), 2);
    assert_eq!(results[1].call_id, "b");
    assert_eq!(results[1].content["code"], "approval_expired");
    assert_eq!(results[1].content["side_effect_status"], "none");
}

#[test]
fn write_paused_batch_state_recovers_without_duplicate_results() {
    let session = "wp-recover";
    let mut shared = start_two_shared_writes(session);
    shared
        .runtime
        .ingest_result(OperationResult::write_paused(
            shared.runs[0].runtime_incarnation,
            shared.runs[0].operation_id,
            shared.root.clone(),
            shared.runs[0].run_id,
            shared.runs[0].step_id,
            shared.runs[0].call_id.clone(),
            "task writes paused: unknown write",
        ))
        .expect("write paused c0");
    shared
        .runtime
        .step_with_proofs(ms(130), StepMode::Normal, &[shared.op_refs[0].clone()])
        .expect("pause step");
    let checkpoint = shared.runtime.checkpoint_v3();
    let entries = BTreeMap::from([(
        shared.root.clone(),
        shared
            .runtime
            .inspect_thread(&shared.root)
            .unwrap()
            .transcript,
    )]);
    let (recovered, out) = Runtime::recover_v3(
        shared.config.clone(),
        checkpoint,
        entries,
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover");
    assert_eq!(out.call_facts.len(), 1, "{:?}", out.call_facts);
    let fact_c1 = &out.call_facts[0];
    assert_eq!(fact_c1.call, shared.call_refs[1]);
    assert_eq!(fact_c1.disposition, CallDisposition::Interrupted);
    assert_eq!(fact_c1.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(fact_c1.execution.as_ref(), Some(&shared.op_refs[1]));
    let completed = completed_events(&out);
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].call_id, ToolCallId::new("c1"));
    assert_eq!(completed[0].side_effect_status, SideEffectStatus::Unknown);
    match run_outcome(&out).expect("recovered blocked RunSettled") {
        RunOutcome::Failed { error } => {
            assert!(error.is_write_paused());
            assert_eq!(error.message, "task writes paused: unknown write");
            assert_eq!(error.side_effect_status, SideEffectStatus::Unknown);
        }
        other => panic!("expected Failed(write_paused), got {other:?}"),
    }
    assert!(
        out.operations
            .iter()
            .all(|operation| !matches!(operation, Operation::RunModel(_)))
    );
    assert_eq!(
        recovered.inspect_thread(&shared.root).unwrap().status,
        ThreadStatus::Errored
    );
    let results = tool_results(&recovered, &shared.root);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call_id, "c0");
    assert_eq!(results[0].content["code"], "tool_write_paused");
    assert_eq!(results[0].content["side_effect_status"], "none");
    assert_eq!(results[1].call_id, "c1");
    assert_eq!(results[1].content["code"], "interrupted");
    assert_eq!(results[1].content["side_effect_status"], "unknown");
}
