//! Ticket 13: bounded RunFacts across steps, batches, checkpoints, recovery, and forks.

use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::{
    CheckpointCoverage, CheckpointMissingField, CheckpointRunFacts, RunFactScope,
    decode_checkpoint_str,
};
use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CallDisposition, CallFact, CallRef, CanonicalMessage,
    CommandId, CompactCommand, CompactionPolicy, ContentBlock, CoreCheckpoint, LogicalTime,
    MessageRole, ModelFailureKind, ModelResponse, Operation, OperationError, OperationResult,
    PromptCommand, RecoveryPolicy, RemainingEffect, RunAbortOrigin, RunFactUpdate, RunFacts,
    RunOutcome, RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    SessionId, StepMode, StepOutput, ThreadId, ThreadView, ToolAuthorizationDecision,
    ToolAuthorizationMode, ToolCall, ToolCallId, ToolEvidence, ToolSpec, TranscriptEntry,
};
use serde_json::json;

const V2_CHECKPOINT_JSON: &str = include_str!("fixtures/v2_0_3_0_checkpoint.json");
const V2_WINDOWS_JSON: &str = include_str!("fixtures/v2_0_3_0_windows.json");

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn spec(name: &str, read_only: bool, sequential: bool, interrupts_run: bool) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only,
        sequential,
        interrupts_run,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn config(session: &str, tools: Vec<ToolSpec>) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new(session));
    cfg.tools = tools;
    cfg
}

fn skip_config(session: &str, tools: Vec<ToolSpec>) -> RuntimeConfig {
    let mut cfg = config(session, tools);
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg
}

fn attach(config: RuntimeConfig, thread: &str) -> Runtime {
    let mut rt = Runtime::new(config, ms(100)).expect("runtime");
    rt.attach_thread(AttachThreadSpec::new(ThreadId::new(thread)))
        .expect("attach");
    rt
}

fn prompt(rt: &mut Runtime, command: &str, thread: &str) {
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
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

fn text_response(text: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text))
}

fn call(id: &str, tool: &str, target: &str) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(id),
        name: tool.to_string(),
        arguments: json!({"target": target}),
        extra: BTreeMap::new(),
    }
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

fn model_op_for(step: &StepOutput, thread: &ThreadId) -> agentkit_runtime_core::RunModelOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .expect("RunModel for thread")
}

fn run_tool(step: &StepOutput) -> RunToolOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool")
}

fn run_tool_for(step: &StepOutput, thread: &ThreadId) -> RunToolOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool for thread")
}

fn authorize_tool(step: &StepOutput) -> agentkit_runtime_core::AuthorizeToolOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool")
}

fn fact(call_ref: CallRef, disposition: CallDisposition) -> CallFact {
    CallFact {
        call: call_ref,
        execution: None,
        disposition,
        source: Some("test".to_string()),
        remote_id: None,
        consumed_background_job_id: None,
        verified_refs: Vec::new(),
        remaining_effect: RemainingEffect::None,
        unknown_scope: None,
        uncertainty_reason: None,
    }
}

fn update_for(step: &StepOutput, run_id: agentkit_runtime_core::RunId) -> &RunFactUpdate {
    step.run_fact_updates
        .iter()
        .find(|update| update.run_id == run_id)
        .unwrap_or_else(|| panic!("missing RunFactUpdate for {run_id:?}"))
}

fn settled_event_facts<'a>(
    step: &'a StepOutput,
    thread: &ThreadId,
    run_id: agentkit_runtime_core::RunId,
) -> Option<&'a RunFacts> {
    step.events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::RunSettled { run_facts, .. }
                if &event.thread_id == thread && event.run_id == Some(run_id) =>
            {
                Some(run_facts.as_ref())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing RunSettled for {thread} run {run_id:?}"))
}

fn checkpoint_facts<'a>(
    cp: &'a agentkit_runtime_core::checkpoint::CoreCheckpointV3,
    thread: &ThreadId,
    scope: RunFactScope,
) -> &'a RunFacts {
    cp.run_facts
        .iter()
        .find(|entry| &entry.thread_id == thread && entry.scope == scope)
        .map(|entry| &entry.facts)
        .unwrap_or_else(|| panic!("missing checkpoint run facts for {thread} {scope:?}"))
}

fn assert_view_matches(view: &ThreadView, expected: &RunFacts) {
    assert_eq!(view.last_run_facts.as_ref(), Some(expected));
    assert_eq!(view.active_run_facts, None);
    assert_eq!(view.suspended_run_facts, None);
}

fn transcripts(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    rt.inspect_graph()
        .threads
        .into_iter()
        .filter_map(|thread| {
            rt.inspect_thread(&thread.thread_id)
                .map(|view| (thread.thread_id, view.transcript))
        })
        .collect()
}

fn sample_v2_config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("checkpoint-v2-0.3.0-sample")).with_tool(spec(
        "write_file",
        false,
        false,
        false,
    ));
    cfg = cfg.with_tool(spec("read_file", true, false, false));
    cfg.max_active_main_runs = 8;
    cfg.max_active_sub_runs = 8;
    cfg.compaction_policy = agentkit_runtime_core::CompactionPolicy::default()
        .with_auto_compact_on_overflow(true)
        .with_keep_recent_messages(2);
    cfg
}

/// Sequential batch: A has completed with verified+unknown evidence while B is still waiting
/// for approval.
fn a_done_b_waiting() -> (
    Runtime,
    RuntimeConfig,
    ThreadId,
    agentkit_runtime_core::RunId,
    RunFacts,
) {
    let cfg = config(
        "run-facts-session",
        vec![spec("write_seq", false, true, false)],
    );
    let mut rt = attach(cfg.clone(), "root");
    let root = ThreadId::new("root");
    prompt(&mut rt, "p1", "root");
    let s1 = rt.step(ms(100)).unwrap();
    let m1 = model_op(&s1);
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![
            call("a", "write_seq", "a.txt"),
            call("b", "write_seq", "b.txt"),
        ]),
    ))
    .unwrap();

    let s2 = rt.step(ms(110)).unwrap();
    let auth_a = authorize_tool(&s2);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_a.runtime_incarnation,
        auth_a.operation_id,
        root.clone(),
        auth_a.run_id,
        auth_a.step_id,
        auth_a.call_id.clone(),
        ToolAuthorizationDecision::allow(auth_a.raw_arguments.clone()).unwrap(),
    ))
    .unwrap();

    let s3 = rt.step(ms(120)).unwrap();
    let run_a = run_tool(&s3);
    let evidence = ToolEvidence {
        source: Some("fs-adapter".to_string()),
        remote_id: None,
        consumed_background_job_id: None,
        verified_refs: vec!["workspace:/a.txt@sha256:aaa".to_string()],
        remaining_effect: RemainingEffect::Unknown,
        unknown_scope: Some("workspace:/a.txt tail".to_string()),
        uncertainty_reason: Some("tail not observed".to_string()),
    };
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        run_a.runtime_incarnation,
        run_a.operation_id,
        root.clone(),
        run_a.run_id,
        run_a.step_id,
        run_a.call_id.clone(),
        json!({"stdout": "a done"}),
        evidence,
    ))
    .unwrap();

    // A's fact is visible immediately while B still has to authorize/approve.
    let s4 = rt.step(ms(130)).unwrap();
    assert_eq!(s4.call_facts.len(), 1);
    let expected_a = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 1,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(
        s4.call_facts[0].verified_refs,
        vec!["workspace:/a.txt@sha256:aaa"]
    );
    assert_eq!(s4.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    let a_update = update_for(&s4, m1.run_id);
    assert_eq!(a_update.thread_id, root);
    assert!(!a_update.terminal);
    assert_eq!(a_update.facts, expected_a);
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.active_run_facts, Some(expected_a));
    assert_eq!(view.last_run_facts, None);
    let graph = rt.inspect_graph();
    let summary = graph
        .threads
        .iter()
        .find(|summary| summary.thread_id == root)
        .expect("thread summary");
    assert_eq!(summary.active_run_facts, Some(expected_a));
    assert_eq!(summary.last_run_facts, None);
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::Active),
        &expected_a
    );

    let auth_b = authorize_tool(&s4);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_b.runtime_incarnation,
        auth_b.operation_id,
        root.clone(),
        auth_b.run_id,
        auth_b.step_id,
        auth_b.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"target": "b.txt"}), "pol-1").unwrap(),
    ))
    .unwrap();
    let waiting = rt.step(ms(140)).unwrap();
    assert!(waiting.call_facts.is_empty());
    assert!(
        waiting
            .operations
            .iter()
            .any(|op| matches!(op, Operation::RequestApproval(_)))
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        agentkit_runtime_core::ThreadStatus::WaitingApproval
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().active_run_facts,
        Some(expected_a)
    );

    (rt, cfg, root, m1.run_id, expected_a)
}

#[test]
fn run_facts_accumulate_before_batch_close_and_match_views_checkpoint_and_events() {
    let (rt, _cfg, root, run_id, expected_a) = a_done_b_waiting();

    // Checkpoint while waiting for approval retains the accumulated active facts.
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::Active),
        &expected_a
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, cp.run_facts);
    assert_eq!(
        decoded
            .readout
            .run_facts
            .iter()
            .find(|entry| entry.thread_id == root && entry.scope == RunFactScope::Active)
            .unwrap()
            .facts,
        expected_a
    );

    let mut rt = rt;
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active run target"),
        reason: Some("user stop".to_string()),
    }))
    .unwrap();
    let out = rt.step(ms(200)).unwrap();

    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].disposition, CallDisposition::NotStarted);
    assert_eq!(out.call_facts[0].remaining_effect, RemainingEffect::None);

    let expected_total = RunFacts {
        terminated: 2,
        verified: 1,
        unknown: 1,
        not_executed: 1,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    let update = update_for(&out, run_id);
    assert_eq!(update.facts, expected_total);
    assert!(update.terminal);
    assert_eq!(
        settled_event_facts(&out, &root, run_id),
        Some(&expected_total)
    );

    let view = rt.inspect_thread(&root).unwrap();
    assert_view_matches(&view, &expected_total);
    let graph = rt.inspect_graph();
    let summary = graph
        .threads
        .iter()
        .find(|summary| summary.thread_id == root)
        .expect("thread summary");
    assert_eq!(summary.last_run_facts, Some(expected_total));
    assert_eq!(summary.active_run_facts, None);
    assert_eq!(summary.suspended_run_facts, None);

    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::LastTerminal),
        &expected_total
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.coverage, CheckpointCoverage::Complete);
    assert_eq!(decoded.readout.run_facts, cp.run_facts);
    assert!(decoded.readout.missing_fields.is_empty());
    assert_eq!(
        decoded
            .readout
            .run_facts
            .iter()
            .find(|entry| entry.thread_id == root)
            .unwrap()
            .facts,
        expected_total
    );
}

#[test]
fn settled_and_input_required_runs_carry_identical_facts_to_output_event_view_and_checkpoint() {
    // --- Settled ---
    let mut rt = attach(
        skip_config(
            "run-facts-terminal-settled",
            vec![spec("write_seq", false, true, false)],
        ),
        "root",
    );
    let root = ThreadId::new("root");
    prompt(&mut rt, "p-settled", "root");
    let m1 = model_op(&rt.step(ms(100)).unwrap());
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![call("a", "write_seq", "a.txt")]),
    ))
    .unwrap();
    let tool_op = run_tool(&rt.step(ms(110)).unwrap());
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        tool_op.runtime_incarnation,
        tool_op.operation_id,
        root.clone(),
        tool_op.run_id,
        tool_op.step_id,
        tool_op.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/a.txt@sha256:aaa".to_string()]),
    ))
    .unwrap();
    let after_tool = rt.step(ms(120)).unwrap();
    let m2 = model_op(&after_tool);
    assert_eq!(after_tool.call_facts.len(), 1);
    assert_eq!(
        update_for(&after_tool, m1.run_id).facts,
        RunFacts {
            terminated: 1,
            verified: 1,
            unknown: 0,
            not_executed: 0,
            overflowed: false,
            coverage: CheckpointCoverage::Complete,
        }
    );
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        text_response("done"),
    ))
    .unwrap();
    let settled = rt.step(ms(130)).unwrap();
    let expected = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    let update = update_for(&settled, m1.run_id);
    assert_eq!(update.facts, expected);
    assert!(update.terminal);
    assert_eq!(
        settled_event_facts(&settled, &root, m1.run_id),
        Some(&expected)
    );
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected);
    let graph = rt.inspect_graph();
    let summary = graph
        .threads
        .iter()
        .find(|summary| summary.thread_id == root)
        .expect("thread summary");
    assert_eq!(summary.last_run_facts, Some(expected));
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::LastTerminal),
        &expected
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, cp.run_facts);

    // Appended evidence after settlement is diagnostic only and cannot rewrite RunFacts.
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        tool_op.runtime_incarnation,
        tool_op.operation_id,
        root.clone(),
        tool_op.run_id,
        tool_op.step_id,
        tool_op.call_id.clone(),
        json!({"late": true}),
        ToolEvidence::verified(vec!["workspace:/late.txt@sha256:late".to_string()]),
    ))
    .unwrap();
    let late = rt.step(ms(140)).unwrap();
    assert!(late.call_facts.is_empty());
    assert!(late.run_fact_updates.is_empty());
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected);
    assert_eq!(
        checkpoint_facts(&rt.checkpoint_v3(), &root, RunFactScope::LastTerminal),
        &expected
    );

    // --- InputRequired ---
    let mut rt = attach(
        skip_config(
            "run-facts-terminal-input-required",
            vec![
                spec("ask", false, false, true),
                spec("write_seq", false, true, false),
            ],
        ),
        "root",
    );
    let root = ThreadId::new("root");
    prompt(&mut rt, "p-input", "root");
    let m1 = model_op(&rt.step(ms(100)).unwrap());
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![
            call("ask", "ask", "question"),
            call("trailing", "write_seq", "b.txt"),
        ]),
    ))
    .unwrap();
    let ask_tool = run_tool(&rt.step(ms(110)).unwrap());
    assert_eq!(ask_tool.call_id, ToolCallId::new("ask"));
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        ask_tool.runtime_incarnation,
        ask_tool.operation_id,
        root.clone(),
        ask_tool.run_id,
        ask_tool.step_id,
        ask_tool.call_id.clone(),
        json!({"status": "prompted"}),
        ToolEvidence::verified(vec!["workspace:/ask@sha256:bbb".to_string()]),
    ))
    .unwrap();
    let input_required = rt.step(ms(120)).unwrap();
    let expected = RunFacts {
        terminated: 2,
        verified: 1,
        unknown: 0,
        not_executed: 1,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert!(input_required.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::InputRequired { .. },
            ..
        }
    )));
    assert_eq!(update_for(&input_required, m1.run_id).facts, expected);
    assert!(update_for(&input_required, m1.run_id).terminal);
    assert_eq!(
        settled_event_facts(&input_required, &root, m1.run_id),
        Some(&expected)
    );
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected);
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::LastTerminal),
        &expected
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, cp.run_facts);
}

fn runtime_with_verified_call_before_next_model(
    session: &str,
) -> (
    Runtime,
    ThreadId,
    agentkit_runtime_core::RunModelOperation,
    RunFacts,
) {
    let mut rt = attach(
        skip_config(session, vec![spec("write_seq", false, true, false)]),
        "root",
    );
    let root = ThreadId::new("root");
    prompt(&mut rt, "p1", "root");
    let m1 = model_op(&rt.step(ms(100)).unwrap());
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![call("a", "write_seq", "a.txt")]),
    ))
    .unwrap();
    let tool_op = run_tool(&rt.step(ms(110)).unwrap());
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        tool_op.runtime_incarnation,
        tool_op.operation_id,
        root.clone(),
        tool_op.run_id,
        tool_op.step_id,
        tool_op.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/a.txt@sha256:aaa".to_string()]),
    ))
    .unwrap();
    let s = rt.step(ms(120)).unwrap();
    let m2 = model_op(&s);
    let facts = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update_for(&s, m1.run_id).facts, facts);
    (rt, root, m2, facts)
}

#[test]
fn aborted_failed_and_interrupted_runs_share_the_same_final_facts() {
    // --- Aborted ---
    let (mut rt, root, _m2, expected) =
        runtime_with_verified_call_before_next_model("run-facts-terminal-aborted");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active run target"),
        reason: Some("stop".to_string()),
    }))
    .unwrap();
    let out = rt.step(ms(200)).unwrap();
    let run_id = agentkit_runtime_core::RunId(1);
    assert!(out.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted { .. },
            abort_origin: Some(RunAbortOrigin::Command),
            ..
        }
    )));
    assert_eq!(update_for(&out, run_id).facts, expected);
    assert!(update_for(&out, run_id).terminal);
    assert_eq!(settled_event_facts(&out, &root, run_id), Some(&expected));
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected);
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::LastTerminal),
        &expected
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, cp.run_facts);

    // --- Failed ---
    let (mut rt, root, m2, expected) =
        runtime_with_verified_call_before_next_model("run-facts-terminal-failed");
    rt.ingest_result(OperationResult::model_err(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        OperationError::model(ModelFailureKind::Authentication, "bad key"),
    ))
    .unwrap();
    let out = rt.step(ms(200)).unwrap();
    let run_id = agentkit_runtime_core::RunId(1);
    assert!(out.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Failed { .. },
            abort_origin: None,
            ..
        }
    )));
    assert_eq!(update_for(&out, run_id).facts, expected);
    assert!(update_for(&out, run_id).terminal);
    assert_eq!(settled_event_facts(&out, &root, run_id), Some(&expected));
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected);
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::LastTerminal),
        &expected
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, cp.run_facts);

    // --- Interrupted (through v3 recovery, repeated without double counting) ---
    let (rt, root, _m2, expected) =
        runtime_with_verified_call_before_next_model("run-facts-terminal-interrupted");
    let run_id = agentkit_runtime_core::RunId(1);
    let cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::Active),
        &expected
    );
    let entries = transcripts(&rt);
    for attempt in 0..2 {
        let (recovered, out) = Runtime::recover_v3(
            skip_config(
                "run-facts-terminal-interrupted",
                vec![spec("write_seq", false, true, false)],
            ),
            cp.clone(),
            entries.clone(),
            ms(200 + attempt),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover v3");
        assert!(out.call_facts.is_empty());
        assert!(out.events.iter().any(|event| matches!(
            &event.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Interrupted { .. },
                abort_origin: None,
                ..
            }
        )));
        let update = update_for(&out, run_id);
        assert_eq!(update.facts, expected);
        assert!(update.terminal);
        assert_eq!(settled_event_facts(&out, &root, run_id), Some(&expected));
        assert_view_matches(&recovered.inspect_thread(&root).unwrap(), &expected);
        let recovered_cp = recovered.checkpoint_v3();
        assert_eq!(
            checkpoint_facts(&recovered_cp, &root, RunFactScope::LastTerminal),
            &expected
        );
        let decoded =
            decode_checkpoint_str(&serde_json::to_string(&recovered_cp).unwrap()).unwrap();
        assert_eq!(decoded.readout.run_facts, recovered_cp.run_facts);
    }
}

#[test]
fn valid_quiescent_approval_stays_pending_through_finalization_and_recovery() {
    let (mut rt, cfg, root, run_id, _) = a_done_b_waiting();
    let before = rt.pending_approvals().remove(0);
    let finalized = rt
        .step_with_mode(
            ms(145),
            StepMode::Finalize {
                reason: "shutdown".into(),
            },
        )
        .unwrap();
    assert!(finalized.operations.is_empty());
    let cp = rt.checkpoint_v3();
    assert!(cp.body.threads[0].has_pending_work());
    let (recovered, recovery) = Runtime::recover_v3(
        cfg,
        cp,
        transcripts(&rt),
        ms(150),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    for (runtime, step) in [(&rt, &finalized), (&recovered, &recovery)] {
        assert!(
            !step
                .events
                .iter()
                .any(|event| matches!(event.payload, RuntimeEventPayload::RunSettled { .. }))
        );
        let summary = runtime.inspect_graph().threads.remove(0);
        assert_eq!(
            summary.status,
            agentkit_runtime_core::ThreadStatus::WaitingApproval
        );
        assert!(summary.has_pending_work);
        assert_eq!(summary.latest_run_id, Some(run_id));
        assert_eq!(runtime.last_run_outcome(&root), None);
    }
    let after = recovered.pending_approvals().remove(0);
    assert_ne!(before.operation_id, after.operation_id);
    assert_ne!(before.runtime_incarnation, after.runtime_incarnation);
}

#[test]
fn active_and_compaction_suspended_runs_keep_facts_across_checkpoint_and_resume() {
    // Active checkpoint roundtrip: recover_v3 restores A's fact while B waits for approval.
    let (base, cfg, root, run_id, expected_a) = a_done_b_waiting();
    let cp = base.checkpoint_v3();
    let (mut recovered, recovery_out) = Runtime::recover_v3(
        cfg.clone(),
        cp.clone(),
        transcripts(&base),
        ms(150),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover active waiting approval");
    assert_eq!(
        checkpoint_facts(&cp, &root, RunFactScope::Active),
        &expected_a
    );
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().active_run_facts,
        Some(expected_a)
    );
    assert_eq!(
        recovered.checkpoint_v3().coverage,
        CheckpointCoverage::Complete
    );
    assert_eq!(
        recovery_out.call_facts.len(),
        0,
        "restored completed A must not be re-counted"
    );
    assert!(
        recovery_out
            .operations
            .iter()
            .any(|operation| matches!(operation, Operation::RequestApproval(_))),
        "recovery re-issues the valid quiescent approval"
    );
    recovered
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-after-recover"),
            thread_id: root.clone(),
            target: recovered.control_target(&root).expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .unwrap();
    let denied = recovered.step(ms(200)).unwrap();
    let expected_total = RunFacts {
        terminated: 2,
        verified: 1,
        unknown: 1,
        not_executed: 1,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update_for(&denied, run_id).facts, expected_total);
    assert!(update_for(&denied, run_id).terminal);
    assert_eq!(
        settled_event_facts(&denied, &root, run_id),
        Some(&expected_total)
    );

    // Suspended Run: A settles, next model overflows into auto-compaction, checkpoint records
    // CompactionSuspended facts, recovery settles the suspended Run without losing them.
    let mut cfg = skip_config(
        "run-facts-compaction",
        vec![spec("write_seq", false, true, false)],
    );
    cfg.compaction_policy = agentkit_runtime_core::CompactionPolicy::default()
        .with_auto_compact_on_overflow(true)
        .with_keep_recent_messages(1);
    let mut rt = attach(cfg.clone(), "root");
    let root = ThreadId::new("root");
    prompt(&mut rt, "p-compact", "root");
    let m1 = model_op(&rt.step(ms(100)).unwrap());
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![call("a", "write_seq", "a.txt")]),
    ))
    .unwrap();
    let run_a = run_tool(&rt.step(ms(110)).unwrap());
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        run_a.runtime_incarnation,
        run_a.operation_id,
        root.clone(),
        run_a.run_id,
        run_a.step_id,
        run_a.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/a.txt@sha256:aaa".to_string()]),
    ))
    .unwrap();
    let after_tool = rt.step(ms(120)).unwrap();
    let m2 = model_op(&after_tool);
    let expected_one = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    rt.ingest_result(OperationResult::model_err(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        OperationError::model(ModelFailureKind::ContextOverflow, "context full"),
    ))
    .unwrap();
    let suspending = rt.step(ms(130)).unwrap();
    let compact_op = suspending
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::CompactContext(op) => Some(op.clone()),
            _ => None,
        })
        .expect("CompactContext");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        agentkit_runtime_core::ThreadStatus::Compacting
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().suspended_run_facts,
        Some(expected_one)
    );
    let suspended_cp = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&suspended_cp, &root, RunFactScope::CompactionSuspended),
        &expected_one
    );
    let decoded = decode_checkpoint_str(&serde_json::to_string(&suspended_cp).unwrap()).unwrap();
    assert_eq!(decoded.readout.run_facts, suspended_cp.run_facts);
    assert!(
        decoded
            .readout
            .run_facts
            .iter()
            .any(|entry| entry.scope == RunFactScope::CompactionSuspended
                && entry.thread_id == root
                && entry.facts == expected_one)
    );

    // Recovering the suspended compaction settles the suspended Run with the same facts.
    let (recovered, recovered_out) = Runtime::recover_v3(
        cfg.clone(),
        suspended_cp.clone(),
        transcripts(&rt),
        ms(140),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover suspended compaction");
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().last_run_facts,
        Some(expected_one)
    );
    let recovered_settled = recovered_out
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::RunSettled {
                run_facts,
                outcome: RunOutcome::Failed { error },
                abort_origin: None,
            } if event.thread_id == root
                && event.run_id == Some(m1.run_id)
                && error.code == "compaction_failed" =>
            {
                *run_facts
            }
            _ => None,
        })
        .expect("suspended RunSettled");
    assert_eq!(recovered_settled, expected_one);
    assert_eq!(
        recovered.checkpoint_v3().run_facts,
        vec![CheckpointRunFacts {
            thread_id: root.clone(),
            run_id: m1.run_id,
            scope: RunFactScope::LastTerminal,
            facts: expected_one,
        }]
    );

    // Online resume: completing the compaction returns the same Run and keeps accumulating.
    rt.ingest_result(OperationResult::compaction_ok(
        compact_op.runtime_incarnation,
        compact_op.operation_id,
        root.clone(),
        compact_op.source_leaf_id,
        compact_op.context_hash,
        agentkit_runtime_core::CompactionSummary::from_text("[summary]"),
    ))
    .unwrap();
    let resumed = rt.step(ms(140)).unwrap();
    let m3 = model_op_for(&resumed, &root);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().active_run_facts,
        Some(expected_one)
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().suspended_run_facts, None);
    rt.ingest_result(OperationResult::model_ok(
        m3.runtime_incarnation,
        m3.operation_id,
        root.clone(),
        m3.run_id,
        m3.step_id,
        m3.attempt,
        false,
        tool_response(vec![call("b", "write_seq", "b.txt")]),
    ))
    .unwrap();
    let run_b = run_tool(&rt.step(ms(150)).unwrap());
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        run_b.runtime_incarnation,
        run_b.operation_id,
        root.clone(),
        run_b.run_id,
        run_b.step_id,
        run_b.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/b.txt@sha256:bbb".to_string()]),
    ))
    .unwrap();
    let after_b = rt.step(ms(160)).unwrap();
    let expected_two = RunFacts {
        terminated: 2,
        verified: 2,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update_for(&after_b, m1.run_id).facts, expected_two);
    rt.ingest_result(OperationResult::model_ok(
        model_op(&after_b).runtime_incarnation,
        model_op(&after_b).operation_id,
        root.clone(),
        m1.run_id,
        model_op(&after_b).step_id,
        model_op(&after_b).attempt,
        false,
        text_response("done"),
    ))
    .unwrap();
    let settled = rt.step(ms(170)).unwrap();
    assert_eq!(update_for(&settled, m1.run_id).facts, expected_two);
    assert!(update_for(&settled, m1.run_id).terminal);
    assert_view_matches(&rt.inspect_thread(&root).unwrap(), &expected_two);
}

#[test]
fn fork_children_do_not_inherit_parent_run_facts() {
    let mut cfg = skip_config(
        "run-facts-fork",
        vec![spec("write_shared", false, false, false)],
    );
    cfg.enable_collab_tools = true;
    let mut rt = attach(cfg, "root");
    let root = ThreadId::new("root");
    prompt(&mut rt, "p1", "root");
    let m1 = model_op(&rt.step(ms(100)).unwrap());
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![call("w1", "write_shared", "parent.txt")]),
    ))
    .unwrap();
    let w1 = run_tool(&rt.step(ms(110)).unwrap());
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        w1.runtime_incarnation,
        w1.operation_id,
        root.clone(),
        w1.run_id,
        w1.step_id,
        w1.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/parent.txt@sha256:ppp".to_string()]),
    ))
    .unwrap();
    let after_parent_tool = rt.step(ms(120)).unwrap();
    let parent_model = model_op(&after_parent_tool);
    let parent_one = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update_for(&after_parent_tool, m1.run_id).facts, parent_one);

    rt.ingest_result(OperationResult::model_ok(
        parent_model.runtime_incarnation,
        parent_model.operation_id,
        root.clone(),
        parent_model.run_id,
        parent_model.step_id,
        parent_model.attempt,
        false,
        tool_response(vec![ToolCall {
            call_id: ToolCallId::new("spawn"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fork", "task": "child task"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let spawned = rt.step(ms(130)).unwrap();
    let child = spawned
        .new_threads
        .iter()
        .find(|header| header.parent_thread_id.as_ref() == Some(&root))
        .expect("fork child")
        .thread_id
        .clone();
    assert!(
        spawned
            .call_facts
            .iter()
            .any(|fact| { fact.call.thread_id == root.as_str() && fact.call.call_index == "0" })
    );

    let parent_two = RunFacts {
        terminated: 2,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    let parent_update = update_for(&spawned, m1.run_id);
    assert_eq!(parent_update.facts, parent_two);
    let child_view = rt.inspect_thread(&child).unwrap();
    assert_eq!(
        child_view.active_run_facts,
        Some(RunFacts::complete()),
        "the Fork child starts with its own zero facts, never inherited parent history"
    );
    let cp_spawned = rt.checkpoint_v3();
    assert_eq!(
        checkpoint_facts(&cp_spawned, &root, RunFactScope::Active),
        &parent_two
    );
    assert_eq!(
        checkpoint_facts(&cp_spawned, &child, RunFactScope::Active),
        &RunFacts::complete()
    );

    let child_model = spawned
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) if op.thread_id == child => Some(op.clone()),
            _ => None,
        })
        .expect("child RunModel");
    let child_run_id = child_model.run_id;
    rt.ingest_result(OperationResult::model_ok(
        child_model.runtime_incarnation,
        child_model.operation_id,
        child.clone(),
        child_model.run_id,
        child_model.step_id,
        child_model.attempt,
        false,
        tool_response(vec![call("cw", "write_shared", "child.txt")]),
    ))
    .unwrap();
    let child_tool = run_tool_for(&rt.step(ms(140)).unwrap(), &child);
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        child_tool.runtime_incarnation,
        child_tool.operation_id,
        child.clone(),
        child_tool.run_id,
        child_tool.step_id,
        child_tool.call_id.clone(),
        json!({"ok": true}),
        ToolEvidence::verified(vec!["workspace:/child.txt@sha256:ccc".to_string()]),
    ))
    .unwrap();
    let after_child_tool = rt.step(ms(150)).unwrap();
    let child_one = RunFacts {
        terminated: 1,
        verified: 1,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(update_for(&after_child_tool, child_run_id).facts, child_one);
    assert_eq!(
        checkpoint_facts(&rt.checkpoint_v3(), &root, RunFactScope::Active),
        &parent_two,
        "child facts never merge into the parent Run"
    );

    let child_final = model_op_for(&after_child_tool, &child);
    rt.ingest_result(OperationResult::model_ok(
        child_final.runtime_incarnation,
        child_final.operation_id,
        child.clone(),
        child_final.run_id,
        child_final.step_id,
        child_final.attempt,
        false,
        text_response("child done"),
    ))
    .unwrap();
    let child_settled = rt.step(ms(160)).unwrap();
    assert_eq!(update_for(&child_settled, child_run_id).facts, child_one);
    assert_eq!(
        settled_event_facts(&child_settled, &child, child_run_id),
        Some(&child_one)
    );
    assert_view_matches(&rt.inspect_thread(&child).unwrap(), &child_one);
}

#[test]
fn fixed_width_overflow_is_marked_legacy_coverage_survives_and_old_events_decode() {
    let mut facts = RunFacts {
        terminated: u32::MAX,
        verified: u32::MAX,
        unknown: u32::MAX,
        not_executed: u32::MAX - 1,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    let mut verified_unknown = fact(
        CallRef::new("s", "t", "1", "1", "0"),
        CallDisposition::ReturnedError,
    );
    verified_unknown.verified_refs = vec!["workspace:/partial@sha256:111".to_string()];
    verified_unknown.remaining_effect = RemainingEffect::Unknown;
    facts.record_call_fact(&verified_unknown);
    facts.record_call_fact(&fact(
        CallRef::new("s", "t", "1", "1", "1"),
        CallDisposition::NotStarted,
    ));

    assert_eq!(facts.terminated, u32::MAX);
    assert_eq!(facts.verified, u32::MAX);
    assert_eq!(facts.unknown, u32::MAX);
    assert_eq!(facts.not_executed, u32::MAX);
    assert!(facts.overflowed, "saturation must be explicit");
    assert_eq!(facts.coverage, CheckpointCoverage::Complete);

    let legacy = RunFacts::legacy_partial();
    assert_eq!(legacy.coverage, CheckpointCoverage::LegacyPartial);
    assert_eq!(legacy.terminated, 0);
    assert_eq!(legacy.verified, 0);
    assert_eq!(legacy.unknown, 0);
    assert_eq!(legacy.not_executed, 0);
    assert!(!legacy.overflowed);

    // Old RunSettled payloads without `run_facts` remain readable; new ones roundtrip.
    let old_wire = json!({
        "event_type": "run_settled",
        "outcome": {"status": "aborted", "side_effect_status": "none"}
    });
    let decoded: RuntimeEventPayload = serde_json::from_value(old_wire).expect("old RunSettled");
    match decoded {
        RuntimeEventPayload::RunSettled {
            outcome,
            run_facts,
            abort_origin,
        } => {
            assert!(matches!(outcome, RunOutcome::Aborted { .. }));
            assert_eq!(run_facts, None);
            assert_eq!(abort_origin, None);
        }
        other => panic!("expected RunSettled, got {other:?}"),
    }
    let payload = RuntimeEventPayload::RunSettled {
        outcome: RunOutcome::Settled {
            final_entry_id: None,
        },
        run_facts: Some(facts),
        abort_origin: None,
    };
    let wire = serde_json::to_value(&payload).unwrap();
    assert!(wire.get("abort_origin").is_none());
    assert_eq!(wire["run_facts"]["terminated"], u32::MAX);
    assert_eq!(wire["run_facts"]["overflowed"], true);
    assert_eq!(
        serde_json::from_value::<RuntimeEventPayload>(wire).unwrap(),
        payload
    );

    // A legacy v2 checkpoint decodes with explicit legacy coverage and missing RunSummary;
    // recovery keeps that coverage instead of pretending facts are complete.
    let v2_decoded = decode_checkpoint_str(V2_CHECKPOINT_JSON).unwrap();
    assert_eq!(
        v2_decoded.readout.coverage,
        CheckpointCoverage::LegacyPartial
    );
    assert!(v2_decoded.checkpoint.run_facts.is_empty());
    assert_eq!(
        v2_decoded.readout.missing_fields,
        vec![CheckpointMissingField::RunSummary]
    );
    let v2_checkpoint = CoreCheckpoint::from_json_str(V2_CHECKPOINT_JSON).unwrap();
    let windows: BTreeMap<ThreadId, Vec<TranscriptEntry>> =
        serde_json::from_str(V2_WINDOWS_JSON).unwrap();
    let (recovered, out) = Runtime::recover(
        sample_v2_config(),
        v2_checkpoint,
        windows,
        ms(1000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("v2 sample recovers");
    assert!(
        out.events
            .iter()
            .filter_map(|event| match &event.payload {
                RuntimeEventPayload::RunSettled { run_facts, .. } => run_facts.as_ref(),
                _ => None,
            })
            .all(|facts| facts.coverage == CheckpointCoverage::LegacyPartial),
        "recovered v2 facts must keep legacy coverage"
    );
    for thread in ["active", "compacting"] {
        let view = recovered.inspect_thread(&ThreadId::new(thread)).unwrap();
        let facts = view.last_run_facts.expect("legacy terminal facts");
        assert_eq!(facts.coverage, CheckpointCoverage::LegacyPartial);
        assert!(!facts.overflowed);
    }
    let approval = recovered
        .inspect_thread(&ThreadId::new("approval"))
        .unwrap();
    let active_facts = approval.active_run_facts.expect("legacy active facts");
    assert_eq!(active_facts.coverage, CheckpointCoverage::LegacyPartial);
    assert_eq!(active_facts, RunFacts::legacy_partial());
    let legacy_v3 = recovered.checkpoint_v3();
    assert_eq!(
        legacy_v3.coverage,
        CheckpointCoverage::LegacyPartial,
        "a checkpoint written after v2 recovery must not upgrade coverage to complete"
    );
    assert!(
        legacy_v3
            .run_facts
            .iter()
            .all(|entry| entry.facts.coverage == CheckpointCoverage::LegacyPartial)
    );
}

fn run_with_tool_rounds(rounds: usize) -> (String, Runtime) {
    let mut rt = attach(
        skip_config(
            &format!("run-facts-size-{rounds}"),
            vec![spec("write_seq", false, true, false)],
        ),
        "root",
    );
    let root = ThreadId::new("root");
    prompt(&mut rt, "p", "root");
    let mut model = model_op(&rt.step(ms(100)).unwrap());
    let mut now = 110;
    for index in 0..rounds {
        rt.ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_response(vec![call(
                &format!("c{index}"),
                "write_seq",
                &format!("marker-{index}.txt"),
            )]),
        ))
        .unwrap();
        let tool = run_tool(&rt.step(ms(now)).unwrap());
        now += 10;
        rt.ingest_result(OperationResult::tool_ok_with_evidence(
            tool.runtime_incarnation,
            tool.operation_id,
            root.clone(),
            tool.run_id,
            tool.step_id,
            tool.call_id.clone(),
            json!({"marker": format!("result-marker-{index}")}),
            ToolEvidence::verified(vec![format!(
                "workspace:/marker-{index}.txt@sha256:{}",
                "a".repeat(64)
            )]),
        ))
        .unwrap();
        let s = rt.step(ms(now)).unwrap();
        now += 10;
        model = model_op(&s);
    }
    rt.ingest_result(OperationResult::model_ok(
        model.runtime_incarnation,
        model.operation_id,
        root.clone(),
        model.run_id,
        model.step_id,
        model.attempt,
        false,
        text_response("finished"),
    ))
    .unwrap();
    let settled = rt.step(ms(now)).unwrap();
    assert!(
        settled
            .run_fact_updates
            .iter()
            .any(|update| update.terminal)
    );
    let serialized = serde_json::to_string(&rt.checkpoint_v3()).unwrap();
    (serialized, rt)
}

#[test]
fn checkpoint_size_is_bounded_and_replay_and_cold_hot_reads_agree() {
    let (one, rt_one) = run_with_tool_rounds(1);
    let (three, rt_three) = run_with_tool_rounds(3);
    assert_eq!(
        one.len(),
        three.len(),
        "finished calls must not permanently grow the checkpoint"
    );
    for marker in [
        "result-marker",
        "marker-0",
        "marker-1",
        "marker-2",
        "\"transcript\"",
    ] {
        assert!(
            !one.contains(marker) && !three.contains(marker),
            "checkpoint must not copy history ({marker})"
        );
    }

    let root = ThreadId::new("root");
    let view = rt_three.inspect_thread(&root).unwrap();
    let expected = RunFacts {
        terminated: 3,
        verified: 3,
        unknown: 0,
        not_executed: 0,
        overflowed: false,
        coverage: CheckpointCoverage::Complete,
    };
    assert_eq!(view.last_run_facts, Some(expected));

    let decoded = decode_checkpoint_str(&three).unwrap();
    assert_eq!(decoded.readout.coverage, CheckpointCoverage::Complete);
    let cold = decoded
        .readout
        .run_facts
        .iter()
        .find(|entry| entry.thread_id == root && entry.scope == RunFactScope::LastTerminal)
        .expect("cold read run facts");
    assert_eq!(cold.facts, expected);
    assert_eq!(decoded.checkpoint.run_facts, vec![cold.clone()]);

    // Same deterministic input sequence yields identical checkpoints (hot read).
    let (three_again, rt_three_again) = run_with_tool_rounds(3);
    assert_eq!(three, three_again);
    assert_eq!(
        rt_three_again.inspect_thread(&root).unwrap().last_run_facts,
        Some(expected)
    );
    assert_eq!(
        rt_one.inspect_thread(&root).unwrap().last_run_facts,
        Some(RunFacts {
            terminated: 1,
            verified: 1,
            unknown: 0,
            not_executed: 0,
            overflowed: false,
            coverage: CheckpointCoverage::Complete,
        })
    );
}

#[test]
fn never_started_queued_prompt_has_no_fabricated_run_summary() {
    let mut cfg = skip_config("run-facts-queued-prompt", vec![]);
    cfg.compaction_policy = CompactionPolicy::default().with_keep_recent_messages(1);
    let mut rt = attach(cfg, "root");
    let root = ThreadId::new("root");

    // Seed two completed turns so manual compaction has a valid plan.
    let mut now = 100;
    for idx in 0..2 {
        prompt(&mut rt, &format!("seed-{idx}"), "root");
        let model = model_op(&rt.step(ms(now)).unwrap());
        now += 10;
        rt.ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            text_response("seed reply"),
        ))
        .unwrap();
        rt.step(ms(now)).unwrap();
        now += 10;
    }

    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("compact"),
        thread_id: root.clone(),
    }))
    .unwrap();
    let compacting = rt.step(ms(now)).unwrap();
    now += 10;
    assert!(
        compacting
            .operations
            .iter()
            .any(|operation| matches!(operation, Operation::CompactContext(_)))
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        agentkit_runtime_core::ThreadStatus::Compacting
    );

    // Admitted while Compacting, but never started: it stays in the compaction queue.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("queued-during-compaction"),
        root.clone(),
        "wait for compaction",
    )))
    .unwrap();
    let queued = rt.step(ms(now)).unwrap();
    now += 10;
    assert!(queued.call_facts.is_empty());
    assert!(
        queued
            .events
            .iter()
            .all(|event| !matches!(&event.payload, RuntimeEventPayload::RunStarted { .. }))
    );

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-compaction"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active compaction target"),
        reason: Some("stop".to_string()),
    }))
    .unwrap();
    let aborted = rt.step(ms(now)).unwrap();
    let queued_settled = aborted
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::RunSettled { run_facts, .. }
                if event.command_id.as_ref()
                    == Some(&CommandId::new("queued-during-compaction")) =>
            {
                Some((event.run_id, *run_facts))
            }
            _ => None,
        })
        .expect("queued prompt gets an explicit terminal outcome");
    assert_eq!(
        queued_settled,
        (None, None),
        "an unstarted queued Prompt has no RunId and no fabricated facts"
    );
    assert!(aborted.events.iter().all(|event| !matches!(
        &event.payload,
        RuntimeEventPayload::RunStarted { .. }
            if event.command_id.as_ref()
                == Some(&CommandId::new("queued-during-compaction"))
    )));
    assert!(
        !aborted
            .run_fact_updates
            .iter()
            .any(|update| update.run_id == agentkit_runtime_core::RunId(3)),
        "no RunFacts update is fabricated for the unstarted queued command"
    );
}
