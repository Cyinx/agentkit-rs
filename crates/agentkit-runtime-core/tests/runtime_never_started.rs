//! Ticket 15 Runtime contract: exact, per-step `never_started` proofs for in-flight RunTool
//! operations, including explicit pre-start interception errors.
//!
//! This file is an independent public-API test target for the Runtime half of ticket 15. It
//! intentionally uses only public types and methods (no internal queue or checkpoint layout).

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CallDisposition, CallRef, CanonicalMessage, CloseThreadCommand,
    CommandId, ContentBlock, DurabilityClass, IgnoredResultReason, LogicalTime, MessageRole,
    ModelResponse, OpRef, Operation, OperationError, OperationResult, PromptCommand,
    RemainingEffect, RunAbortOrigin, RunOutcome, RunToolOperation, Runtime, RuntimeCommand,
    RuntimeConfig, RuntimeEventPayload, SessionId, SideEffectStatus, StepMode, StepOutput,
    ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolCall, ToolCallId, ToolFailureKind,
    ToolSpec, TranscriptEntryKind,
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

fn config(session: &str, tools: Vec<ToolSpec>, run_timeout_ms: Option<u64>) -> RuntimeConfig {
    let mut config = RuntimeConfig::new(SessionId::new(session));
    config.tools = tools;
    config.run_timeout_ms = run_timeout_ms;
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
    call_index: usize,
    call_id: ToolCallId,
    tool_name: String,
    is_error: bool,
    side_effect_status: SideEffectStatus,
    error_code: Option<String>,
    call_ref: Option<CallRef>,
    op_ref: Option<OpRef>,
}

fn completed_events(step: &StepOutput) -> Vec<CompletedEvent> {
    step.events
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_index,
                call_id,
                tool_name,
                is_error,
                side_effect_status,
                error_code,
                call_ref,
                op_ref,
            } => Some(CompletedEvent {
                call_index: *call_index,
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                is_error: *is_error,
                side_effect_status: *side_effect_status,
                error_code: error_code.clone(),
                call_ref: call_ref.clone(),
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

struct RunningCall {
    session: String,
    runtime: Runtime,
    root: ThreadId,
    run_tool: RunToolOperation,
    op_ref: OpRef,
    call_ref: CallRef,
}

/// Starts a single sequential writable tool call and leaves its `RunTool` in flight.
fn start_running_write(session: &str, run_timeout_ms: Option<u64>) -> RunningCall {
    let root = ThreadId::new("root");
    let mut runtime = attach(
        config(
            session,
            vec![spec("write_seq", false, true)],
            run_timeout_ms,
        ),
        "root",
    );
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("step model");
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
            tool_response(vec![tool_call("call-write", "write_seq", "a.txt")]),
        ))
        .expect("model result");
    let s2 = runtime.step(ms(110)).expect("step authorize");
    let auth = s2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool");
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::allow(auth.raw_arguments.clone()).expect("allow"),
        ))
        .expect("authorize result");
    let s3 = runtime.step(ms(120)).expect("step run tool");
    let run_tool = s3
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool");
    let op_ref = OpRef::from_ids(
        &SessionId::new(session),
        run_tool.runtime_incarnation,
        run_tool.operation_id,
    );
    let call_ref = CallRef::from_ids(
        &SessionId::new(session),
        &root,
        run_tool.run_id,
        run_tool.step_id,
        0,
    );
    RunningCall {
        session: session.to_string(),
        runtime,
        root,
        run_tool,
        op_ref,
        call_ref,
    }
}

struct BatchRunning {
    runtime: Runtime,
    root: ThreadId,
    op_refs: Vec<OpRef>,
    call_refs: Vec<CallRef>,
}

/// Starts two shared writable calls and leaves both `RunTool`s in flight.
fn start_two_running_writes(session: &str) -> BatchRunning {
    let root = ThreadId::new("root");
    let mut runtime = attach(
        config(session, vec![spec("write_shared", false, false)], None),
        "root",
    );
    prompt(&mut runtime, "p1", "root");
    let s1 = runtime.step(ms(100)).expect("step model");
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
    let s2 = runtime.step(ms(110)).expect("step authorize");
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|operation| match operation {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("AuthorizeTool expected, got {other:?}"),
        })
        .collect();
    assert_eq!(auths.len(), 2);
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
            .expect("authorize result");
    }
    let s3 = runtime.step(ms(120)).expect("step run tools");
    let runs: Vec<_> = s3
        .operations
        .iter()
        .map(|operation| match operation {
            Operation::RunTool(op) => op.clone(),
            other => panic!("RunTool expected, got {other:?}"),
        })
        .collect();
    assert_eq!(runs.len(), 2);
    let op_refs = runs
        .iter()
        .map(|run| {
            OpRef::from_ids(
                &SessionId::new(session),
                run.runtime_incarnation,
                run.operation_id,
            )
        })
        .collect();
    let call_refs = runs
        .iter()
        .enumerate()
        .map(|(index, run)| {
            CallRef::from_ids(
                &SessionId::new(session),
                &root,
                run.run_id,
                run.step_id,
                index,
            )
        })
        .collect();
    BatchRunning {
        runtime,
        root,
        op_refs,
        call_refs,
    }
}

fn assert_not_started_call_fact(out: &StepOutput, call_ref: &CallRef, op_ref: &OpRef) {
    assert!(out.state_changed, "new call facts must mark durable change");
    assert_eq!(out.call_facts.len(), 1, "{:?}", out.call_facts);
    let fact = &out.call_facts[0];
    assert_eq!(fact.call, *call_ref);
    assert_eq!(fact.execution.as_ref(), Some(op_ref));
    assert_eq!(fact.disposition, CallDisposition::NotStarted);
    assert_eq!(fact.remaining_effect, RemainingEffect::None);
    assert!(fact.verified_refs.is_empty());
}

fn assert_single_not_started_completion(
    out: &StepOutput,
    call_ref: &CallRef,
    op_ref: &OpRef,
    expected_code: &str,
) {
    let events = completed_events(out);
    assert_eq!(events.len(), 1, "{events:?}");
    let event = &events[0];
    assert_eq!(event.call_index, 0);
    assert_eq!(event.call_id, ToolCallId::new("call-write"));
    assert_eq!(event.tool_name, "write_seq");
    assert!(event.is_error);
    assert_eq!(event.side_effect_status, SideEffectStatus::None);
    assert_eq!(event.error_code.as_deref(), Some(expected_code));
    assert_eq!(event.call_ref.as_ref(), Some(call_ref));
    assert_eq!(event.op_ref.as_ref(), Some(op_ref));
}

fn assert_single_tool_result(
    runtime: &Runtime,
    root: &ThreadId,
    call_ref: &CallRef,
    expected_code: &str,
) {
    let results = tool_results(runtime, root);
    assert_eq!(results.len(), 1, "{results:?}");
    let result = &results[0];
    assert_eq!(result.call_id, "call-write");
    assert!(result.is_error);
    assert_eq!(result.content["code"], expected_code);
    assert_eq!(result.content["side_effect_status"], "none");
    assert_eq!(result.extra.get("side_effect_status"), Some(&json!("none")));
    assert_eq!(result.extra.get("call_ref"), Some(&json!(call_ref)));
    assert_eq!(result.extra.get("error_code"), Some(&json!(expected_code)));
}

#[test]
fn abort_with_proof_settles_run_tool_not_started_and_later_intercept_receipt_is_diagnostic() {
    let mut call = start_running_write("ns-abort", None);
    call.runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-1"),
            thread_id: call.root.clone(),
            target: call
                .runtime
                .control_target(&call.root)
                .expect("active run target"),
            reason: Some("stop now".to_string()),
        }))
        .expect("abort command");
    let proofs = [call.op_ref.clone()];
    let out = call
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("step with proof");

    assert_not_started_call_fact(&out, &call.call_ref, &call.op_ref);
    assert_single_not_started_completion(&out, &call.call_ref, &call.op_ref, "aborted");
    assert_single_tool_result(&call.runtime, &call.root, &call.call_ref, "aborted");
    match run_outcome(&out).expect("RunSettled") {
        RunOutcome::Aborted {
            reason,
            side_effect_status,
        } => {
            assert_eq!(reason.as_deref(), Some("stop now"));
            assert_eq!(side_effect_status, SideEffectStatus::None);
        }
        other => panic!("expected Aborted, got {other:?}"),
    }

    // The worker's interception error arriving after the proof-backed settlement is late:
    // it may only become a diagnostic and must not append a second result or fact.
    let entries_before = call
        .runtime
        .inspect_thread(&call.root)
        .expect("thread")
        .entry_count;
    call.runtime
        .ingest_result(OperationResult::tool_not_started(
            call.run_tool.runtime_incarnation,
            call.run_tool.operation_id,
            call.root.clone(),
            call.run_tool.run_id,
            call.run_tool.step_id,
            call.run_tool.call_id.clone(),
            "start permit revoked",
        ))
        .expect("late intercept receipt");
    let later = call.runtime.step(ms(210)).expect("late step");
    assert!(later.call_facts.is_empty());
    assert!(completed_events(&later).is_empty());
    assert_eq!(
        call.runtime
            .inspect_thread(&call.root)
            .expect("thread")
            .entry_count,
        entries_before
    );
    assert!(later.events.iter().any(|event| {
        event.durability == DurabilityClass::Diagnostic
            && matches!(
                event.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: IgnoredResultReason::Late,
                    ..
                }
            )
    }));
}

#[test]
fn in_flight_write_keeps_unknown_effects_but_only_finalization_has_an_abort_origin() {
    let mut running = start_running_write("write-interrupted", None);
    let cp = running.runtime.checkpoint_v3();
    let entries = running
        .runtime
        .inspect_thread(&running.root)
        .unwrap()
        .transcript;
    let (recovered, recovery) = Runtime::recover_v3(
        config(&running.session, vec![spec("write_seq", false, true)], None),
        cp,
        BTreeMap::from([(running.root.clone(), entries)]),
        ms(200),
        agentkit_runtime_core::RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    assert!(recovery.operations.is_empty());
    let finalized = running
        .runtime
        .step_with_mode(
            ms(200),
            StepMode::Finalize {
                reason: "shutdown".into(),
            },
        )
        .unwrap();
    for (runtime, step, expected) in [
        (&recovered, &recovery, None),
        (
            &running.runtime,
            &finalized,
            Some(RunAbortOrigin::Finalization),
        ),
    ] {
        let mut terminal = step.events.iter().filter_map(|event| match &event.payload {
            RuntimeEventPayload::RunSettled {
                outcome,
                abort_origin,
                ..
            } => {
                assert_eq!(event.run_id, Some(running.run_tool.run_id));
                assert_eq!(*abort_origin, expected);
                Some(outcome)
            }
            _ => None,
        });
        let outcome = terminal.next().unwrap();
        assert!(terminal.next().is_none());
        assert_eq!(runtime.last_run_outcome(&running.root), Some(outcome));
        assert!(matches!(
            (expected, outcome),
            (
                None,
                RunOutcome::Interrupted {
                    side_effect_status: SideEffectStatus::Unknown,
                    ..
                }
            ) | (
                Some(RunAbortOrigin::Finalization),
                RunOutcome::Aborted {
                    side_effect_status: SideEffectStatus::Unknown,
                    ..
                }
            )
        ));
        assert_eq!(step.call_facts.len(), 1);
        assert_eq!(
            step.call_facts[0].remaining_effect,
            RemainingEffect::Unknown
        );
    }
}

#[test]
fn timeout_finalize_and_close_each_settle_a_proven_unstarted_write_once() {
    // Timeout deadline exactly at the step's logical time.
    let mut timed = start_running_write("ns-timeout", Some(100));
    let proofs = [timed.op_ref.clone()];
    let out = timed
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("timeout step");
    assert_not_started_call_fact(&out, &timed.call_ref, &timed.op_ref);
    assert_single_not_started_completion(&out, &timed.call_ref, &timed.op_ref, "timeout");
    assert_single_tool_result(&timed.runtime, &timed.root, &timed.call_ref, "timeout");
    match run_outcome(&out).expect("RunSettled") {
        RunOutcome::Failed { error } => {
            assert_eq!(error.code, "timeout");
            assert_eq!(error.side_effect_status, SideEffectStatus::None);
        }
        other => panic!("expected Failed(timeout), got {other:?}"),
    }

    // Finalize/shutdown.
    let mut finalized = start_running_write("ns-finalize", None);
    let proofs = [finalized.op_ref.clone()];
    let out = finalized
        .runtime
        .step_with_proofs(
            ms(200),
            StepMode::Finalize {
                reason: "shutdown".to_string(),
            },
            &proofs,
        )
        .expect("finalize step");
    assert_not_started_call_fact(&out, &finalized.call_ref, &finalized.op_ref);
    assert_single_not_started_completion(&out, &finalized.call_ref, &finalized.op_ref, "aborted");
    assert_single_tool_result(
        &finalized.runtime,
        &finalized.root,
        &finalized.call_ref,
        "aborted",
    );
    match run_outcome(&out).expect("RunSettled") {
        RunOutcome::Aborted {
            reason,
            side_effect_status,
        } => {
            assert_eq!(reason.as_deref(), Some("shutdown"));
            assert_eq!(side_effect_status, SideEffectStatus::None);
        }
        other => panic!("expected Aborted(shutdown), got {other:?}"),
    }

    // CloseThread.
    let mut closed = start_running_write("ns-close", None);
    closed
        .runtime
        .ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("close-1"),
            thread_id: closed.root.clone(),
        }))
        .expect("close command");
    let proofs = [closed.op_ref.clone()];
    let out = closed
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("close step");
    assert_not_started_call_fact(&out, &closed.call_ref, &closed.op_ref);
    assert_single_not_started_completion(&out, &closed.call_ref, &closed.op_ref, "aborted");
    assert_single_tool_result(&closed.runtime, &closed.root, &closed.call_ref, "aborted");
    assert_eq!(
        closed
            .runtime
            .inspect_thread(&closed.root)
            .expect("thread")
            .status,
        ThreadStatus::Closed
    );
    match run_outcome(&out).expect("RunSettled") {
        RunOutcome::Aborted {
            reason,
            side_effect_status,
        } => {
            assert_eq!(reason.as_deref(), Some("thread closed"));
            assert_eq!(side_effect_status, SideEffectStatus::None);
        }
        other => panic!("expected Aborted(thread closed), got {other:?}"),
    }
}

#[test]
fn proof_only_changes_exact_matching_running_call_in_a_batch() {
    let mut batch = start_two_running_writes("ns-partial-proof");
    batch
        .runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-batch"),
            thread_id: batch.root.clone(),
            target: batch
                .runtime
                .control_target(&batch.root)
                .expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .expect("abort");
    let proofs = [batch.op_refs[0].clone()];
    let out = batch
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("abort batch");

    assert_eq!(out.call_facts.len(), 2, "{:?}", out.call_facts);
    let first = out
        .call_facts
        .iter()
        .find(|fact| fact.call == batch.call_refs[0])
        .expect("c0 fact");
    assert_eq!(first.execution.as_ref(), Some(&batch.op_refs[0]));
    assert_eq!(first.disposition, CallDisposition::NotStarted);
    assert_eq!(first.remaining_effect, RemainingEffect::None);

    let second = out
        .call_facts
        .iter()
        .find(|fact| fact.call == batch.call_refs[1])
        .expect("c1 fact");
    assert_eq!(second.execution.as_ref(), Some(&batch.op_refs[1]));
    assert_eq!(second.disposition, CallDisposition::Interrupted);
    assert_eq!(second.remaining_effect, RemainingEffect::Unknown);

    let events = completed_events(&out);
    assert_eq!(events.len(), 2);
    let c0 = events
        .iter()
        .find(|event| event.call_id == ToolCallId::new("c0"))
        .expect("c0 event");
    assert_eq!(c0.side_effect_status, SideEffectStatus::None);
    assert_eq!(c0.op_ref.as_ref(), Some(&batch.op_refs[0]));
    let c1 = events
        .iter()
        .find(|event| event.call_id == ToolCallId::new("c1"))
        .expect("c1 event");
    assert_eq!(c1.side_effect_status, SideEffectStatus::Unknown);
    assert_eq!(c1.op_ref.as_ref(), Some(&batch.op_refs[1]));

    let results = tool_results(&batch.runtime, &batch.root);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call_id, "c0");
    assert_eq!(results[0].content["side_effect_status"], "none");
    assert_eq!(results[1].call_id, "c1");
    assert_eq!(results[1].content["side_effect_status"], "unknown");

    // One proven-not-started and one unknown call: the Run aggregate stays unknown.
    match run_outcome(&out).expect("RunSettled") {
        RunOutcome::Aborted {
            side_effect_status, ..
        } => assert_eq!(side_effect_status, SideEffectStatus::Unknown),
        other => panic!("expected Aborted, got {other:?}"),
    }
}

#[test]
fn proofs_do_not_leak_across_steps_and_stale_or_foreign_proofs_are_ignored() {
    // A proof supplied in a step that does not settle the call is not retained.
    let mut call = start_running_write("ns-no-leak", None);
    let proofs = [call.op_ref.clone()];
    let quiet = call
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("quiet step");
    assert!(quiet.call_facts.is_empty());
    assert!(completed_events(&quiet).is_empty());
    assert!(tool_results(&call.runtime, &call.root).is_empty());
    assert_eq!(
        call.runtime
            .inspect_thread(&call.root)
            .expect("thread")
            .status,
        ThreadStatus::Running
    );

    // The next step receives an explicit intercept error without any proof: the previous step's
    // proof must not leak into it, so this remains an ordinary error receipt.
    call.runtime
        .ingest_result(OperationResult::tool_not_started(
            call.run_tool.runtime_incarnation,
            call.run_tool.operation_id,
            call.root.clone(),
            call.run_tool.run_id,
            call.run_tool.step_id,
            call.run_tool.call_id.clone(),
            "start permit revoked",
        ))
        .expect("intercept receipt");
    let out = call.runtime.step(ms(210)).expect("step after receipt");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(
        out.call_facts[0].disposition,
        CallDisposition::ReturnedError
    );
    assert_eq!(out.call_facts[0].execution.as_ref(), Some(&call.op_ref));

    // Baseline: Abort without any proof still classifies as interrupted/unknown.
    let mut plain = start_running_write("ns-no-proof", None);
    plain
        .runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-plain"),
            thread_id: plain.root.clone(),
            target: plain
                .runtime
                .control_target(&plain.root)
                .expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .expect("abort");
    let out = plain.runtime.step(ms(200)).expect("plain abort");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].disposition, CallDisposition::Interrupted);
    assert_eq!(out.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    assert_eq!(out.call_facts[0].execution.as_ref(), Some(&plain.op_ref));
    let event = &completed_events(&out)[0];
    assert_eq!(event.side_effect_status, SideEffectStatus::Unknown);
    assert_eq!(event.op_ref.as_ref(), Some(&plain.op_ref));
    assert_eq!(
        tool_results(&plain.runtime, &plain.root)[0].content["side_effect_status"],
        "unknown"
    );

    // Foreign session, old/future incarnation, and a different operation id are all ignored.
    let mut stale = start_running_write("ns-stale-proof", None);
    stale
        .runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-stale"),
            thread_id: stale.root.clone(),
            target: stale
                .runtime
                .control_target(&stale.root)
                .expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .expect("abort");
    let forged_proofs = [
        OpRef::new(
            "other-session",
            stale.op_ref.runtime_incarnation.clone(),
            stale.op_ref.operation_id.clone(),
        ),
        OpRef::new(&stale.session, "2", stale.op_ref.operation_id.clone()),
        OpRef::new(
            &stale.session,
            stale.op_ref.runtime_incarnation.clone(),
            (stale.run_tool.operation_id.0 + 1).to_string(),
        ),
    ];
    let out = stale
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &forged_proofs)
        .expect("stale proof abort");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].disposition, CallDisposition::Interrupted);
    assert_eq!(out.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    assert_eq!(
        completed_events(&out)[0].side_effect_status,
        SideEffectStatus::Unknown
    );
}

#[test]
fn explicit_not_started_error_uses_proof_and_never_rewrites_normal_receipts() {
    // Same-step proof + explicit intercepted-not-started error => NotStarted.
    let mut call = start_running_write("ns-intercept", None);
    call.runtime
        .ingest_result(OperationResult::tool_not_started(
            call.run_tool.runtime_incarnation,
            call.run_tool.operation_id,
            call.root.clone(),
            call.run_tool.run_id,
            call.run_tool.step_id,
            call.run_tool.call_id.clone(),
            "start permit revoked",
        ))
        .expect("intercept receipt");
    let proofs = [call.op_ref.clone()];
    let out = call
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("intercept with proof");
    assert_not_started_call_fact(&out, &call.call_ref, &call.op_ref);
    assert_single_not_started_completion(&out, &call.call_ref, &call.op_ref, "tool_not_started");
    assert_single_tool_result(
        &call.runtime,
        &call.root,
        &call.call_ref,
        "tool_not_started",
    );
    let call_results = tool_results(&call.runtime, &call.root);
    let result = &call_results[0];
    assert_eq!(result.content["message"], "start permit revoked");
    assert_eq!(result.content["side_effect_status"], "none");

    // Without a proof the same error receipt is an ordinary ReturnedError.
    let mut no_proof = start_running_write("ns-intercept-no-proof", None);
    no_proof
        .runtime
        .ingest_result(OperationResult::tool_not_started(
            no_proof.run_tool.runtime_incarnation,
            no_proof.run_tool.operation_id,
            no_proof.root.clone(),
            no_proof.run_tool.run_id,
            no_proof.run_tool.step_id,
            no_proof.run_tool.call_id.clone(),
            "start permit revoked",
        ))
        .expect("intercept receipt");
    let out = no_proof
        .runtime
        .step(ms(200))
        .expect("intercept without proof");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(
        out.call_facts[0].disposition,
        CallDisposition::ReturnedError
    );
    assert_eq!(out.call_facts[0].execution.as_ref(), Some(&no_proof.op_ref));
    let event = &completed_events(&out)[0];
    assert_eq!(event.error_code.as_deref(), Some("tool_not_started"));
    assert_eq!(event.side_effect_status, SideEffectStatus::None);
    assert_eq!(
        tool_results(&no_proof.runtime, &no_proof.root)[0].content["side_effect_status"],
        "none"
    );

    // A proof must not rewrite a normal success receipt arriving before the same-step Abort.
    let mut normal_ok = start_running_write("ns-normal-ok", None);
    normal_ok
        .runtime
        .ingest_result(OperationResult::tool_ok(
            normal_ok.run_tool.runtime_incarnation,
            normal_ok.run_tool.operation_id,
            normal_ok.root.clone(),
            normal_ok.run_tool.run_id,
            normal_ok.run_tool.step_id,
            normal_ok.run_tool.call_id.clone(),
            json!({"stdout": "done"}),
        ))
        .expect("normal result");
    normal_ok
        .runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-after-result"),
            thread_id: normal_ok.root.clone(),
            target: normal_ok
                .runtime
                .control_target(&normal_ok.root)
                .expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .expect("abort");
    let proofs = [normal_ok.op_ref.clone()];
    let out = normal_ok
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("proof with normal result");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].disposition, CallDisposition::ReturnedOk);
    assert_eq!(
        out.call_facts[0].remaining_effect,
        RemainingEffect::Unverified
    );
    assert_eq!(
        out.call_facts[0].execution.as_ref(),
        Some(&normal_ok.op_ref)
    );
    let event = &completed_events(&out)[0];
    assert_eq!(event.side_effect_status, SideEffectStatus::Committed);
    assert_eq!(
        tool_results(&normal_ok.runtime, &normal_ok.root)[0].content["stdout"],
        "done"
    );
    assert_eq!(
        tool_results(&normal_ok.runtime, &normal_ok.root)[0]
            .extra
            .get("side_effect_status"),
        Some(&json!("committed"))
    );

    // A proof must not rewrite a normal error receipt either.
    let mut normal_err = start_running_write("ns-normal-err", None);
    normal_err
        .runtime
        .ingest_result(OperationResult::tool_err(
            normal_err.run_tool.runtime_incarnation,
            normal_err.run_tool.operation_id,
            normal_err.root.clone(),
            normal_err.run_tool.run_id,
            normal_err.run_tool.step_id,
            normal_err.run_tool.call_id.clone(),
            OperationError::tool(
                ToolFailureKind::ExecutionFailed,
                "execution failed",
                SideEffectStatus::Unknown,
            ),
        ))
        .expect("normal error result");
    let proofs = [normal_err.op_ref.clone()];
    let out = normal_err
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &proofs)
        .expect("proof with normal error");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(
        out.call_facts[0].disposition,
        CallDisposition::ReturnedError
    );
    assert_eq!(out.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    let event = &completed_events(&out)[0];
    assert_eq!(event.side_effect_status, SideEffectStatus::Unknown);
    assert_eq!(event.error_code.as_deref(), Some("tool_execution_failed"));

    // Wrong-generation proof does not turn an explicit intercept error into NotStarted.
    let mut stale_error = start_running_write("ns-stale-intercept", None);
    stale_error
        .runtime
        .ingest_result(OperationResult::tool_not_started(
            stale_error.run_tool.runtime_incarnation,
            stale_error.run_tool.operation_id,
            stale_error.root.clone(),
            stale_error.run_tool.run_id,
            stale_error.run_tool.step_id,
            stale_error.run_tool.call_id.clone(),
            "start permit revoked",
        ))
        .expect("intercept receipt");
    let stale_proofs = [OpRef::new(
        &stale_error.session,
        "2",
        stale_error.op_ref.operation_id.clone(),
    )];
    let out = stale_error
        .runtime
        .step_with_proofs(ms(200), StepMode::Normal, &stale_proofs)
        .expect("stale intercept proof");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(
        out.call_facts[0].disposition,
        CallDisposition::ReturnedError
    );
}

#[test]
fn proof_does_not_attach_execution_to_unissued_approval_identity() {
    let session = "ns-approval-only";
    let root = ThreadId::new("root");
    let mut runtime = attach(
        config(session, vec![spec("write_seq", false, true)], None),
        "root",
    );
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
            tool_response(vec![tool_call("call-write", "write_seq", "a.txt")]),
        ))
        .expect("model result");
    let s2 = runtime.step(ms(110)).expect("authorize");
    let auth = s2
        .operations
        .iter()
        .find_map(|operation| match operation {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool");
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"path": "a.txt"}), "pol-1")
                .expect("require approval"),
        ))
        .expect("auth result");
    let s3 = runtime.step(ms(120)).expect("request approval");
    assert!(
        s3.operations
            .iter()
            .any(|operation| matches!(operation, Operation::RequestApproval(_)))
    );
    let pending = runtime.pending_approvals();
    assert_eq!(pending.len(), 1);
    let approval_op_ref = pending[0].op_ref.clone().expect("approval op_ref");
    let approval_call_ref = pending[0].call_ref.clone().expect("approval call_ref");

    runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-approval"),
            thread_id: root.clone(),
            target: runtime.control_target(&root).expect("active run target"),
            reason: Some("stop".to_string()),
        }))
        .expect("abort");
    // The proof uses the exact approval OpRef, but no RunTool execution intent exists.
    let out = runtime
        .step_with_proofs(ms(200), StepMode::Normal, &[approval_op_ref])
        .expect("abort approval");
    assert_eq!(out.call_facts.len(), 1);
    let fact = &out.call_facts[0];
    assert_eq!(fact.call, approval_call_ref);
    assert_eq!(fact.disposition, CallDisposition::NotStarted);
    assert_eq!(fact.remaining_effect, RemainingEffect::None);
    assert_eq!(
        fact.execution, None,
        "an approval OpRef must never be borrowed as execution identity"
    );
    assert_eq!(
        tool_results(&runtime, &root)[0].content["side_effect_status"],
        "none"
    );
}

#[test]
fn forged_rpc_command_fields_cannot_supply_a_never_started_proof() {
    let mut call = start_running_write("ns-forged-rpc", None);
    let command = json!({
        "kind": "abort",
        "command_id": "abort-forged",
        "thread_id": "root",
        "target": call.runtime.control_target(&call.root).unwrap(),
        "reason": "forged stop",
    });
    for field in ["never_started", "proofs"] {
        let mut forged = command.clone();
        forged[field] = json!([call.op_ref]);
        assert!(serde_json::from_value::<RuntimeCommand>(forged).is_err());
    }
    let command: RuntimeCommand = serde_json::from_value(command).unwrap();
    call.runtime
        .ingest_command(command)
        .expect("abort command admitted as ordinary abort");
    let out = call.runtime.step(ms(200)).expect("forged abort step");
    assert_eq!(out.call_facts.len(), 1);
    assert_eq!(out.call_facts[0].disposition, CallDisposition::Interrupted);
    assert_eq!(out.call_facts[0].remaining_effect, RemainingEffect::Unknown);
    let event = &completed_events(&out)[0];
    assert_eq!(event.side_effect_status, SideEffectStatus::Unknown);
    assert_eq!(
        tool_results(&call.runtime, &call.root)[0].content["side_effect_status"],
        "unknown"
    );
}
