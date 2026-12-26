//! Ticket 12: unified tool-item settlement, first-settlement `CallFact` output, trusted
//! evidence, cancellation/recovery coverage, and v2/v3 checkpoint roundtrips.

use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::{CheckpointCoverage, decode_checkpoint_str};
use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CallDisposition, CanonicalMessage, CommandId, ContentBlock,
    DEFAULT_APPROVAL_TIMEOUT_MS, DurabilityClass, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationResult, PromptCommand, RecoveryPolicy, RemainingEffect,
    ResolveApprovalCommand, RunId, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    SessionId, SideEffectStatus, SteerCommand, StepId, StepOutput, ThreadId,
    ToolAuthorizationDecision, ToolCall, ToolCallId, ToolEvidence, ToolOperationResult, ToolSpec,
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
    let mut cfg = RuntimeConfig::new(SessionId::new(session));
    cfg.tools = tools;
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

fn model_op(step: &StepOutput) -> agentkit_runtime_core::RunModelOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunModel")
}

fn call_ref(thread: &str, index: usize) -> agentkit_runtime_core::CallRef {
    agentkit_runtime_core::CallRef::from_ids(
        &SessionId::new("settle-session"),
        &ThreadId::new(thread),
        RunId(1),
        StepId(1),
        index,
    )
}

fn tool_call(id: &str, tool: &str, arg: &str) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(id),
        name: tool.to_string(),
        arguments: json!({"target": arg}),
        extra: BTreeMap::new(),
    }
}

fn tool_completions(step: &StepOutput) -> Vec<(usize, String)> {
    step.events
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_index,
                call_id,
                ..
            } => Some((*call_index, call_id.as_str().to_string())),
            _ => None,
        })
        .collect()
}

fn tool_results(rt: &Runtime, thread: &str) -> Vec<(String, Value, bool, String)> {
    rt.inspect_thread(&ThreadId::new(thread))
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
            } => Some((
                call_id.as_str().to_string(),
                content,
                is_error,
                extra
                    .get("side_effect_status")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            )),
            _ => None,
        })
        .collect()
}

/// Sequential batch: A has completed with a verified write while B is still waiting approval.
fn sequential_a_done_b_waiting(
    evidence: Option<ToolEvidence>,
) -> (
    Runtime,
    RuntimeConfig,
    ThreadId,
    agentkit_runtime_core::CallFact,
) {
    let cfg = config("settle-session", vec![spec("write_seq", false, true)]);
    let mut rt = attach(cfg.clone(), "root");
    let root = ThreadId::new("root");
    prompt(&mut rt, "p1", "root");
    let first = rt.step(ms(100)).unwrap();
    let model = model_op(&first);
    rt.ingest_result(OperationResult::model_ok(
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
    .unwrap();
    let s2 = rt.step(ms(110)).unwrap();
    let auth_a = s2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool a");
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
    let run_a = s3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool a");
    let result = match evidence {
        Some(evidence) => OperationResult::tool_ok_with_evidence(
            run_a.runtime_incarnation,
            run_a.operation_id,
            root.clone(),
            run_a.run_id,
            run_a.step_id,
            run_a.call_id.clone(),
            json!({"stdout": "a done"}),
            evidence,
        ),
        None => OperationResult::tool_ok(
            run_a.runtime_incarnation,
            run_a.operation_id,
            root.clone(),
            run_a.run_id,
            run_a.step_id,
            run_a.call_id.clone(),
            json!({"stdout": "a done"}),
        ),
    };
    rt.ingest_result(result).unwrap();
    let s4 = rt.step(ms(130)).unwrap();
    assert!(s4.state_changed);
    assert_eq!(s4.call_facts.len(), 1);
    assert_eq!(s4.call_facts[0].call, call_ref("root", 0));
    assert_eq!(
        s4.call_facts[0]
            .execution
            .as_ref()
            .expect("A has execution intent")
            .operation_id,
        run_a.operation_id.0.to_string()
    );
    let a_fact = s4.call_facts[0].clone();
    let auth_b = s4
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool b");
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
    let s5 = rt.step(ms(140)).unwrap();
    assert!(s5.call_facts.is_empty());
    assert!(
        s5.operations
            .iter()
            .any(|op| matches!(op, Operation::RequestApproval(_)))
    );
    (rt, cfg, root, a_fact)
}

fn entries_of(
    rt: &Runtime,
    root: &ThreadId,
) -> BTreeMap<ThreadId, Vec<agentkit_runtime_core::TranscriptEntry>> {
    BTreeMap::from([(root.clone(), rt.inspect_thread(root).unwrap().transcript)])
}

#[test]
fn a_success_is_visible_while_b_waits_and_cancel_or_recovery_never_duplicates_it() {
    let evidence = ToolEvidence::verified(vec!["workspace:/a.txt@sha256:aaa".to_string()])
        .with_source("fs-adapter")
        .with_remaining_effect(RemainingEffect::None);
    let (mut base, cfg, root, a_fact) = sequential_a_done_b_waiting(Some(evidence.clone()));
    assert_eq!(a_fact.disposition, CallDisposition::ReturnedOk);
    assert_eq!(a_fact.verified_refs, evidence.verified_refs);
    assert_eq!(a_fact.remaining_effect, RemainingEffect::None);
    assert_eq!(a_fact.source.as_deref(), Some("fs-adapter"));
    assert!(a_fact.execution.is_some());

    // v3 checkpoint retains A's executed operation id and complete coverage.
    let cp_v3 = base.checkpoint_v3();
    assert_eq!(cp_v3.coverage, CheckpointCoverage::Complete);
    assert_eq!(cp_v3.execution_facts.len(), 1);
    assert_eq!(cp_v3.execution_facts[0].call_index, 0);
    let serialized = serde_json::to_string(&cp_v3).unwrap();
    let decoded = decode_checkpoint_str(&serialized).expect("v3 decodes");
    assert_eq!(decoded.readout.coverage, CheckpointCoverage::Complete);
    let a_read = decoded
        .readout
        .tool_items
        .iter()
        .find(|item| item.call_id.as_str() == "a")
        .expect("A readout");
    assert_eq!(
        a_read.execution_id,
        Some(cp_v3.execution_facts[0].execution_id)
    );
    assert!(a_read.is_completed());

    // The existing v2 writer stays readable and marks legacy coverage honestly while still
    // retaining the completed item's merged/event-emitted state.
    let cp_v2 = base.checkpoint();
    let v2_decoded =
        decode_checkpoint_str(&serde_json::to_string(&cp_v2).unwrap()).expect("v2 decodes");
    assert_eq!(v2_decoded.readout.source_schema_version, 2);
    assert_eq!(
        v2_decoded.readout.coverage,
        CheckpointCoverage::LegacyPartial
    );
    let a_v2 = v2_decoded
        .readout
        .tool_items
        .iter()
        .find(|item| item.call_id.as_str() == "a")
        .expect("A readout v2");
    assert!(a_v2.is_completed());
    assert_eq!(a_v2.execution_id, None);

    // Directly after A settled, its fact carried trusted evidence and no model inference.
    let s = base.step(ms(150)).unwrap();
    assert!(s.call_facts.is_empty());
    assert!(s.events.is_empty());

    // 1. Online cancel while B awaits approval: only B gets a not_started fact.
    let mut cancelled = base.clone();
    cancelled
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-1"),
            thread_id: root.clone(),
            target: cancelled.control_target(&root).expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .unwrap();
    let out = cancelled.step(ms(200)).unwrap();
    assert_eq!(out.call_facts.len(), 1, "{:?}", out.call_facts);
    let b_fact = &out.call_facts[0];
    assert_eq!(b_fact.call, call_ref("root", 1));
    assert_eq!(b_fact.disposition, CallDisposition::NotStarted);
    assert_eq!(b_fact.execution, None);
    assert_eq!(b_fact.remaining_effect, RemainingEffect::None);
    assert!(
        out.operations
            .iter()
            .all(|op| !matches!(op, Operation::RunTool(_) | Operation::AuthorizeTool(_)))
    );
    assert_eq!(
        tool_completions(&out),
        vec![(1, "b".to_string())],
        "A's completion must not be re-emitted"
    );
    let results = tool_results(&cancelled, "root");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, "a");
    assert!(!results[0].2);
    assert_eq!(results[1].0, "b");
    assert!(results[1].2);
    assert_eq!(results[1].1["code"], "aborted");

    // Once the run is settled, another Abort is not admitted and no item is settled again.
    let len_before = cancelled.inspect_thread(&root).unwrap().entry_count;
    let rejected = cancelled
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-2"),
            thread_id: root.clone(),
            target: base.control_target(&root).expect("original run target"),
            reason: Some("again".to_string()),
        }))
        .expect_err("idle thread rejects abort");
    assert_eq!(rejected.code(), "control_target_changed");
    let again = cancelled.step(ms(210)).unwrap();
    assert!(again.call_facts.is_empty());
    assert!(tool_completions(&again).is_empty());
    assert_eq!(
        cancelled.inspect_thread(&root).unwrap().entry_count,
        len_before
    );

    // 2. Recovery before the approval deadline preserves B with a new op id and does not
    // re-emit A; denying the re-issued approval settles B once as not_started.
    let old_approval_op_id = base.pending_approvals()[0].operation_id;
    let (mut recovered, recovery) = Runtime::recover_v3(
        cfg.clone(),
        cp_v3.clone(),
        entries_of(&base, &root),
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover v3");
    assert!(recovery.call_facts.is_empty());
    assert!(tool_completions(&recovery).is_empty());
    let new_req = recovery
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RequestApproval(op) => Some(op.clone()),
            _ => None,
        })
        .expect("re-issued RequestApproval");
    assert_eq!(new_req.runtime_incarnation.0, 2);
    assert_ne!(new_req.operation_id, old_approval_op_id);
    assert_eq!(new_req.call_id, ToolCallId::new("b"));
    assert_eq!(recovered.pending_approvals().len(), 1);
    assert_eq!(
        recovered.pending_approvals()[0].op_ref,
        Some(agentkit_runtime_core::OpRef::from_ids(
            &SessionId::new("settle-session"),
            agentkit_runtime_core::RuntimeIncarnation(2),
            new_req.operation_id,
        ))
    );
    assert_eq!(
        recovered.pending_approvals()[0].call_ref,
        Some(call_ref("root", 1))
    );
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().status,
        agentkit_runtime_core::ThreadStatus::WaitingApproval
    );

    // The recovered v3 checkpoint still retains A's execution identity.
    let recovered_v3 = recovered.checkpoint_v3();
    assert_eq!(recovered_v3.execution_facts.len(), 1);
    assert_eq!(recovered_v3.execution_facts[0].call_index, 0);

    recovered
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("deny-b"),
            thread_id: root.clone(),
            runtime_incarnation: new_req.runtime_incarnation,
            operation_id: new_req.operation_id,
            call_id: new_req.call_id.clone(),
            args_hash: new_req.args_hash.clone(),
            policy_version: new_req.policy_version.clone(),
            decision: agentkit_runtime_core::ApprovalDecision::Deny,
            reason: Some("no".to_string()),
        }))
        .unwrap();
    let denied = recovered.step(ms(210)).unwrap();
    assert_eq!(denied.call_facts.len(), 1);
    assert_eq!(denied.call_facts[0].call, call_ref("root", 1));
    assert_eq!(
        denied.call_facts[0].disposition,
        CallDisposition::NotStarted
    );
    assert_eq!(denied.call_facts[0].execution, None);
    assert_eq!(tool_completions(&denied), vec![(1, "b".to_string())]);
    assert_eq!(tool_results(&recovered, "root").len(), 2);

    // 3. Recovery at the exact approval deadline expires B exactly once; A stays untouched.
    let (_, deadline_recovery) = Runtime::recover_v3(
        cfg,
        cp_v3,
        entries_of(&base, &root),
        ms(140 + DEFAULT_APPROVAL_TIMEOUT_MS),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover at deadline");
    assert_eq!(deadline_recovery.call_facts.len(), 1);
    assert_eq!(deadline_recovery.call_facts[0].call, call_ref("root", 1));
    assert_eq!(
        deadline_recovery.call_facts[0].disposition,
        CallDisposition::NotStarted
    );
    assert_eq!(deadline_recovery.call_facts[0].execution, None);
    assert_eq!(
        tool_completions(&deadline_recovery),
        vec![(1, "b".to_string())]
    );
    assert!(deadline_recovery.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::ApprovalResolved {
            outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Expired,
            ..
        }
    )));
    assert!(
        deadline_recovery
            .operations
            .iter()
            .all(|op| !matches!(op, Operation::RequestApproval(_)))
    );
}

#[test]
fn parallel_out_of_order_evidence_partial_unknown_and_duplicate_receipts() {
    let cfg = config(
        "settle-session",
        vec![
            spec("write_shared", false, false),
            spec("read_shared", true, false),
        ],
    );
    let mut rt = attach(cfg.clone(), "root");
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
        tool_response(vec![
            tool_call("c0", "write_shared", "partial.txt"),
            tool_call("c1", "read_shared", "input.txt"),
        ]),
    ))
    .unwrap();
    let s2 = rt.step(ms(110)).unwrap();
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(auth) => auth.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in &auths {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).unwrap(),
        ))
        .unwrap();
    }
    let s3 = rt.step(ms(120)).unwrap();
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RunTool(run) => run.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    assert_eq!(runs.len(), 2);

    // Out of order: c1 succeeds first with partial verified + unknown remaining evidence.
    let c1_evidence = ToolEvidence {
        source: Some("executor-a".to_string()),
        remote_id: None,
        consumed_background_job_id: None,
        verified_refs: vec!["workspace:/partial.txt@sha256:111".to_string()],
        remaining_effect: RemainingEffect::Unknown,
        unknown_scope: Some("workspace:/partial.txt tail".to_string()),
        uncertainty_reason: Some("remainder lost".to_string()),
    };
    rt.ingest_result(OperationResult::tool_ok_with_evidence(
        runs[1].runtime_incarnation,
        runs[1].operation_id,
        root.clone(),
        runs[1].run_id,
        runs[1].step_id,
        runs[1].call_id.clone(),
        json!({"text": "read ok"}),
        c1_evidence,
    ))
    .unwrap();
    let s4 = rt.step(ms(130)).unwrap();
    assert_eq!(s4.call_facts.len(), 1);
    let c1_fact = &s4.call_facts[0];
    assert_eq!(c1_fact.call, call_ref("root", 1));
    assert_eq!(c1_fact.disposition, CallDisposition::ReturnedOk);
    assert_eq!(
        c1_fact.execution.as_ref().unwrap().operation_id,
        runs[1].operation_id.0.to_string()
    );
    assert_eq!(
        c1_fact.verified_refs,
        vec!["workspace:/partial.txt@sha256:111".to_string()]
    );
    assert_eq!(c1_fact.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        c1_fact.unknown_scope.as_deref(),
        Some("workspace:/partial.txt tail")
    );
    assert_eq!(
        c1_fact.uncertainty_reason.as_deref(),
        Some("remainder lost")
    );
    assert_eq!(c1_fact.source.as_deref(), Some("executor-a"));
    assert_eq!(tool_completions(&s4), vec![(1, "c1".to_string())]);
    // Batch not closed yet: no tool history entries have been committed.
    assert_eq!(rt.inspect_thread(&root).unwrap().entry_count, 2);

    // c0 returns an error receipt with trusted partial evidence.
    let c0_evidence = ToolEvidence {
        source: Some("executor-a".to_string()),
        remote_id: None,
        consumed_background_job_id: None,
        verified_refs: vec!["workspace:/partial.txt@sha256:222".to_string()],
        remaining_effect: RemainingEffect::Unknown,
        unknown_scope: Some("workspace:/partial.txt rest".to_string()),
        uncertainty_reason: Some("stream broke".to_string()),
    };
    let c0_error = agentkit_runtime_core::OperationError::tool(
        agentkit_runtime_core::ToolFailureKind::ExecutionFailed,
        "partial write then disconnect",
        SideEffectStatus::Unknown,
    );
    rt.ingest_result(OperationResult::tool_err_with_evidence(
        runs[0].runtime_incarnation,
        runs[0].operation_id,
        root.clone(),
        runs[0].run_id,
        runs[0].step_id,
        runs[0].call_id.clone(),
        c0_error,
        c0_evidence,
    ))
    .unwrap();
    let s5 = rt.step(ms(140)).unwrap();
    assert_eq!(s5.call_facts.len(), 1);
    let c0_fact = &s5.call_facts[0];
    assert_eq!(c0_fact.call, call_ref("root", 0));
    assert_eq!(c0_fact.disposition, CallDisposition::ReturnedError);
    assert_eq!(
        c0_fact.verified_refs,
        vec!["workspace:/partial.txt@sha256:222".to_string()]
    );
    assert_eq!(c0_fact.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        c0_fact.unknown_scope.as_deref(),
        Some("workspace:/partial.txt rest")
    );
    assert_eq!(c0_fact.source.as_deref(), Some("executor-a"));
    assert_eq!(tool_completions(&s5), vec![(0, "c0".to_string())]);
    // Batch closed in original call order, each pair written once.
    let results = tool_results(&rt, "root");
    assert_eq!(
        results.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(),
        vec!["c0", "c1"]
    );
    assert!(results[0].2);
    assert!(!results[1].2);
    assert_eq!(results[1].1, json!({"text": "read ok"}));

    // Duplicate receipt for c1 is diagnostic only: no second fact, event, or history entry.
    let before_entries = rt.inspect_thread(&root).unwrap().entry_count;
    let duplicate = OperationResult::tool_ok(
        runs[1].runtime_incarnation,
        runs[1].operation_id,
        root.clone(),
        runs[1].run_id,
        runs[1].step_id,
        runs[1].call_id.clone(),
        json!({"text": "read ok"}),
    );
    rt.ingest_result(duplicate).unwrap();
    let s6 = rt.step(ms(150)).unwrap();
    assert!(s6.call_facts.is_empty());
    assert!(tool_completions(&s6).is_empty());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().entry_count,
        before_entries
    );
    assert!(s6.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: agentkit_runtime_core::IgnoredResultReason::Duplicate,
                    ..
                }
            )
    }));
}

#[test]
fn legacy_receipts_do_not_infer_verified_changes_from_output_text_or_exit_codes() {
    let cfg = config(
        "settle-session",
        vec![
            spec("write_shared", false, false),
            spec("read_shared", true, false),
        ],
    );
    let mut rt = attach(cfg.clone(), "root");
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
        tool_response(vec![
            tool_call("w", "write_shared", "a.txt"),
            tool_call("r", "read_shared", "b.txt"),
        ]),
    ))
    .unwrap();
    let s2 = rt.step(ms(110)).unwrap();
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(auth) => auth.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in &auths {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).unwrap(),
        ))
        .unwrap();
    }
    let s3 = rt.step(ms(120)).unwrap();
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RunTool(run) => run.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();

    // Writable success with self-asserting model/tool text but no ToolEvidence stays unverified.
    rt.ingest_result(OperationResult::tool_ok(
        runs[0].runtime_incarnation,
        runs[0].operation_id,
        root.clone(),
        runs[0].run_id,
        runs[0].step_id,
        runs[0].call_id.clone(),
        json!({
            "stdout": "verified: wrote a.txt",
            "side_effect_status": "committed",
            "verified_refs": ["workspace:/a.txt"],
            "verification": "verified",
        }),
    ))
    .unwrap();
    // Read-only error receipt without evidence has no object effect.
    let read_err = agentkit_runtime_core::OperationError::tool(
        agentkit_runtime_core::ToolFailureKind::ExecutionFailed,
        "read failed",
        SideEffectStatus::Unknown,
    );
    rt.ingest_result(OperationResult::tool_err(
        runs[1].runtime_incarnation,
        runs[1].operation_id,
        root.clone(),
        runs[1].run_id,
        runs[1].step_id,
        runs[1].call_id.clone(),
        read_err,
    ))
    .unwrap();
    let s4 = rt.step(ms(130)).unwrap();
    assert_eq!(s4.call_facts.len(), 2);
    let write_fact = s4
        .call_facts
        .iter()
        .find(|fact| fact.call == call_ref("root", 0))
        .unwrap();
    assert_eq!(write_fact.disposition, CallDisposition::ReturnedOk);
    assert!(write_fact.verified_refs.is_empty());
    assert_eq!(write_fact.remaining_effect, RemainingEffect::Unverified);
    assert_eq!(write_fact.source, None);

    let read_fact = s4
        .call_facts
        .iter()
        .find(|fact| fact.call == call_ref("root", 1))
        .unwrap();
    assert_eq!(read_fact.disposition, CallDisposition::ReturnedError);
    assert!(read_fact.verified_refs.is_empty());
    assert_eq!(read_fact.remaining_effect, RemainingEffect::None);
    assert_eq!(
        read_fact.execution.as_ref().unwrap().operation_id,
        runs[1].operation_id.0.to_string()
    );
}

#[test]
fn invalid_tools_and_duplicate_labels_emit_paired_not_started_facts_and_results() {
    let cfg = config("settle-session", Vec::new());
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
        tool_response(vec![
            tool_call("dup", "ghost_tool", "x"),
            tool_call("dup", "ghost_tool", "y"),
        ]),
    ))
    .unwrap();
    let s2 = rt.step(ms(110)).unwrap();
    assert_eq!(s2.call_facts.len(), 2);
    for (index, fact) in s2.call_facts.iter().enumerate() {
        assert_eq!(fact.call, call_ref("root", index));
        assert_eq!(fact.disposition, CallDisposition::NotStarted);
        assert_eq!(fact.execution, None);
        assert_eq!(fact.remaining_effect, RemainingEffect::None);
    }
    assert_eq!(
        tool_completions(&s2),
        vec![(0, "dup".to_string()), (1, "dup".to_string())]
    );
    let results = tool_results(&rt, "root");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].1["code"], "unknown_tool");
    assert_eq!(results[1].1["code"], "duplicate_tool_call_id");
    // Same structural event pairing means `state_changed` must be true.
    assert!(s2.state_changed);
}

#[test]
fn steer_timeout_and_recovery_only_fill_unsettled_items() {
    // Steer while B awaits approval: A is not re-emitted, B becomes skipped/not_started.
    let (base, _cfg, root, _a_fact) = sequential_a_done_b_waiting(None);
    let mut steered = base.clone();
    steered
        .ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-1"),
            root.clone(),
            steered.control_target(&root).expect("active run target"),
            "change plan",
        )))
        .unwrap();
    let out = steered.step(ms(200)).unwrap();
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].call, call_ref("root", 1));
    assert_eq!(out.call_facts[0].disposition, CallDisposition::NotStarted);
    assert_eq!(out.call_facts[0].execution, None);
    assert_eq!(tool_completions(&out), vec![(1, "b".to_string())]);
    let results = tool_results(&steered, "root");
    assert_eq!(results.len(), 2);
    assert!(!results[0].2);
    assert_eq!(results[1].1["code"], "skipped_by_steer");

    // Non-quiescent recovery: an in-flight writable RunTool becomes interrupted/unknown,
    // while a read-only in-flight RunTool has no remaining object effect; both keep execution.
    let cfg = config(
        "settle-session",
        vec![
            spec("write_shared", false, false),
            spec("read_shared", true, false),
        ],
    );
    let mut rt = attach(cfg.clone(), "root");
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
        tool_response(vec![
            tool_call("w", "write_shared", "a.txt"),
            tool_call("r", "read_shared", "b.txt"),
        ]),
    ))
    .unwrap();
    let s2 = rt.step(ms(110)).unwrap();
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(auth) => auth.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in &auths {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).unwrap(),
        ))
        .unwrap();
    }
    let s3 = rt.step(ms(120)).unwrap();
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RunTool(run) => run.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    let cp = rt.checkpoint_v3();
    let (_, recovered) = Runtime::recover_v3(
        cfg,
        cp,
        entries_of(&rt, &root),
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover");
    assert_eq!(recovered.call_facts.len(), 2);
    let w = recovered
        .call_facts
        .iter()
        .find(|fact| fact.call == call_ref("root", 0))
        .unwrap();
    assert_eq!(w.disposition, CallDisposition::Interrupted);
    assert_eq!(w.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        w.execution.as_ref().unwrap().operation_id,
        runs[0].operation_id.0.to_string()
    );
    assert!(w.uncertainty_reason.is_some());
    let r = recovered
        .call_facts
        .iter()
        .find(|fact| fact.call == call_ref("root", 1))
        .unwrap();
    assert_eq!(r.disposition, CallDisposition::Interrupted);
    assert_eq!(r.remaining_effect, RemainingEffect::None);
    assert_eq!(
        r.execution.as_ref().unwrap().operation_id,
        runs[1].operation_id.0.to_string()
    );
    assert_eq!(tool_completions(&recovered).len(), 2);
}

#[test]
fn close_finalize_and_run_timeout_settle_only_unfinished_items_with_facts() {
    // CloseThread while B awaits approval: A preserved once, B not started once.
    let (base, _cfg, root, _a_fact) = sequential_a_done_b_waiting(None);
    let mut closed = base.clone();
    closed
        .ingest_command(RuntimeCommand::CloseThread(
            agentkit_runtime_core::CloseThreadCommand {
                command_id: CommandId::new("close-1"),
                thread_id: root.clone(),
            },
        ))
        .unwrap();
    let out = closed.step(ms(200)).unwrap();
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].call, call_ref("root", 1));
    assert_eq!(out.call_facts[0].disposition, CallDisposition::NotStarted);
    assert_eq!(out.call_facts[0].execution, None);
    assert_eq!(tool_completions(&out), vec![(1, "b".to_string())]);
    assert_eq!(
        closed.inspect_thread(&root).unwrap().status,
        agentkit_runtime_core::ThreadStatus::Closed
    );
    assert_eq!(tool_results(&closed, "root").len(), 2);

    // Finalize (shutdown) while both shared calls are in flight: only the unfinished
    // items settle, once, with execution refs and honest interrupted effects.
    let cfg = config(
        "settle-session",
        vec![
            spec("write_shared", false, false),
            spec("read_shared", true, false),
        ],
    );
    let mut fin = attach(cfg, "root");
    prompt(&mut fin, "p1", "root");
    let m1 = model_op(&fin.step(ms(100)).unwrap());
    fin.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        tool_response(vec![
            tool_call("w", "write_shared", "a.txt"),
            tool_call("r", "read_shared", "b.txt"),
        ]),
    ))
    .unwrap();
    let s2 = fin.step(ms(110)).unwrap();
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(auth) => auth.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in &auths {
        fin.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).unwrap(),
        ))
        .unwrap();
    }
    let s3 = fin.step(ms(120)).unwrap();
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RunTool(run) => run.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    // Complete the read-only call first; then finalize must keep it and only settle the writer.
    fin.ingest_result(OperationResult::tool_ok(
        runs[1].runtime_incarnation,
        runs[1].operation_id,
        root.clone(),
        runs[1].run_id,
        runs[1].step_id,
        runs[1].call_id.clone(),
        json!({"text": "done"}),
    ))
    .unwrap();
    let s4 = fin.step(ms(130)).unwrap();
    assert_eq!(s4.call_facts.len(), 1);
    assert_eq!(s4.call_facts[0].call, call_ref("root", 1));
    let final_out = fin
        .step_with_mode(
            ms(200),
            agentkit_runtime_core::StepMode::Finalize {
                reason: "shutdown".to_string(),
            },
        )
        .unwrap();
    assert_eq!(final_out.call_facts.len(), 1);
    let w = &final_out.call_facts[0];
    assert_eq!(w.call, call_ref("root", 0));
    assert_eq!(w.disposition, CallDisposition::Interrupted);
    assert_eq!(w.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        w.execution.as_ref().unwrap().operation_id,
        runs[0].operation_id.0.to_string()
    );
    assert_eq!(tool_completions(&final_out), vec![(0, "w".to_string())]);
    let results = tool_results(&fin, "root");
    assert_eq!(results.len(), 2);
    assert!(results[0].2);
    assert_eq!(results[0].3, "unknown");
    assert!(!results[1].2);
    assert_eq!(results[1].0, "r");

    // Run timeout: already-completed call is untouched; the still-running writable call is
    // settled once as interrupted/unknown.
    let mut cfg_timeout = config(
        "settle-session",
        vec![
            spec("write_shared", false, false),
            spec("read_shared", true, false),
        ],
    );
    cfg_timeout.run_timeout_ms = Some(100);
    let mut timed = attach(cfg_timeout, "root");
    prompt(&mut timed, "p1", "root");
    let m1 = model_op(&timed.step(ms(1_000)).unwrap());
    timed
        .ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            tool_response(vec![
                tool_call("w", "write_shared", "c.txt"),
                tool_call("r", "read_shared", "d.txt"),
            ]),
        ))
        .unwrap();
    let s2 = timed.step(ms(1_010)).unwrap();
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(auth) => auth.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    for auth in &auths {
        timed
            .ingest_result(OperationResult::authorize_tool_ok(
                auth.runtime_incarnation,
                auth.operation_id,
                root.clone(),
                auth.run_id,
                auth.step_id,
                auth.call_id.clone(),
                ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).unwrap(),
            ))
            .unwrap();
    }
    let s3 = timed.step(ms(1_020)).unwrap();
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|op| match op {
            Operation::RunTool(run) => run.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    timed
        .ingest_result(OperationResult::tool_ok(
            runs[1].runtime_incarnation,
            runs[1].operation_id,
            root.clone(),
            runs[1].run_id,
            runs[1].step_id,
            runs[1].call_id.clone(),
            json!({"text": "done"}),
        ))
        .unwrap();
    let s4 = timed.step(ms(1_030)).unwrap();
    assert_eq!(s4.call_facts.len(), 1);
    assert_eq!(s4.call_facts[0].call, call_ref("root", 1));
    let timeout_out = timed.step(ms(1_100)).unwrap();
    assert_eq!(timeout_out.call_facts.len(), 1);
    let w = &timeout_out.call_facts[0];
    assert_eq!(w.call, call_ref("root", 0));
    assert_eq!(w.disposition, CallDisposition::Interrupted);
    assert_eq!(w.remaining_effect, RemainingEffect::Unknown);
    assert_eq!(tool_completions(&timeout_out), vec![(0, "w".to_string())]);
    assert_eq!(tool_results(&timed, "root").len(), 2);
}

#[test]
fn old_and_new_protocol_shapes_decode_with_optional_evidence_and_call_facts() {
    // Legacy ToolOperationResult without evidence still decodes.
    let old_tool: ToolOperationResult =
        serde_json::from_value(json!({"outcome": {"ok": {"stdout": "hi"}}})).unwrap();
    assert_eq!(old_tool.evidence, None);
    assert_eq!(old_tool.outcome, Ok(json!({"stdout": "hi"})));

    // New ToolEvidence is pure data and roundtrips without serializing absent fields as null.
    let evidence = ToolEvidence {
        source: Some("fs-adapter".to_string()),
        remote_id: None,
        consumed_background_job_id: None,
        verified_refs: vec!["workspace:/a.txt@sha256:1".to_string()],
        remaining_effect: RemainingEffect::Unknown,
        unknown_scope: Some("workspace:/b.txt".to_string()),
        uncertainty_reason: Some("disconnected".to_string()),
    };
    let json_value = serde_json::to_value(&evidence).unwrap();
    assert_eq!(
        serde_json::from_value::<ToolEvidence>(json_value).unwrap(),
        evidence
    );
    let empty = serde_json::to_value(ToolEvidence::default()).unwrap();
    assert_eq!(
        empty,
        json!({"remaining_effect": "none"}),
        "compatible optional fields are omitted and remaining_effect defaults explicitly"
    );

    // StepOutput without call_facts decodes; call_facts are omitted when empty.
    let old_step: StepOutput = serde_json::from_value(json!({
        "state_changed": false,
        "command_outcomes": [],
        "new_threads": [],
        "new_entries": [],
        "operations": [],
        "events": []
    }))
    .unwrap();
    assert!(old_step.call_facts.is_empty());
    assert_eq!(
        serde_json::to_value(StepOutput::default()).unwrap(),
        json!({
            "state_changed": false,
            "command_outcomes": [],
            "new_threads": [],
            "new_entries": [],
            "operations": [],
            "events": []
        })
    );
}
