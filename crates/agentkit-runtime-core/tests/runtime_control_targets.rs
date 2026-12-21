//! Exact targets across delayed delivery, preemption, and standalone work.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CommandId, CommandOutcome, CompactCommand,
    CompactionSummary, ControlTarget, CoreCheckpoint, CoreError, FollowUpCommand, LogicalTime,
    MessageRole, ModelFailureKind, ModelResponse, Operation, OperationError, OperationId,
    OperationResult, PromptCommand, RecoveryPolicy, RunAbortOrigin, RunId, RunModelOperation,
    RunOutcome, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, RuntimeIncarnation,
    SessionId, SteerCommand, StepMode, ThreadId, ThreadStatus, ThreadSummary, TranscriptEntry,
    WaitCommand, WaitMode, WaitOutcomeStatus,
};
use serde_json::{Value, json};

const SESSION: &str = "session";

fn setup() -> (Runtime, ThreadId) {
    let mut cfg = RuntimeConfig::new(SessionId::new(SESSION));
    cfg.compaction_policy.keep_recent_messages = 1;
    cfg.compaction_policy.auto_compact_on_overflow = true;
    let mut rt = Runtime::new(cfg, LogicalTime(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    (rt, root)
}

fn start(rt: &mut Runtime, thread: &ThreadId, id: &str, at: u64) -> RunModelOperation {
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(id),
        thread.clone(),
        id,
    )))
    .unwrap();
    let step = rt.step(LogicalTime(at)).unwrap();
    let [Operation::RunModel(model)] = step.operations.as_slice() else {
        panic!("expected one model request: {step:?}");
    };
    model.clone()
}

fn finish(rt: &mut Runtime, op: &RunModelOperation, at: u64) {
    rt.ingest_result(OperationResult::model_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.run_id,
        op.step_id,
        op.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done")),
    ))
    .unwrap();
    let out = rt.step(LogicalTime(at)).unwrap();
    assert!(out.operations.is_empty());
    assert_eq!(rt.control_target(&op.thread_id), None);
}

fn observed(rt: &Runtime, thread: &ThreadId) -> ControlTarget {
    let summary = rt
        .inspect_graph()
        .threads
        .into_iter()
        .find(|s| &s.thread_id == thread)
        .unwrap();
    assert!(summary.has_pending_work);
    let checkpoint = rt.checkpoint();
    let cold = checkpoint
        .threads
        .iter()
        .find(|t| &t.thread_id == thread)
        .unwrap();
    assert!(cold.has_pending_work());
    assert_eq!(summary.latest_run_id, cold.last_run_id);
    let target = summary.control_target.unwrap();
    assert_eq!(rt.control_target(thread).as_ref(), Some(&target));
    target
}

fn transcript_windows(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    rt.inspect_graph()
        .threads
        .into_iter()
        .map(|summary| {
            let thread = rt.inspect_thread(&summary.thread_id).unwrap();
            (summary.thread_id, thread.transcript)
        })
        .collect()
}

fn abort(thread: &ThreadId, target: &ControlTarget) -> RuntimeCommand {
    RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("stop"),
        thread_id: thread.clone(),
        target: target.clone(),
        reason: None,
    })
}

fn inputs(thread: &ThreadId, target: &ControlTarget) -> [RuntimeCommand; 2] {
    [
        RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("s"),
            thread.clone(),
            target.clone(),
            "redirect",
        )),
        RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("f"),
            thread.clone(),
            target.clone(),
            "more",
        )),
    ]
}

fn reject_stale(rt: &mut Runtime, thread: &ThreadId, target: &ControlTarget) {
    for command in inputs(thread, target)
        .into_iter()
        .chain([abort(thread, target)])
    {
        assert_eq!(
            rt.ingest_command(command).unwrap_err(),
            CoreError::ControlTargetChanged {
                thread_id: thread.clone()
            },
        );
    }
}

#[test]
fn only_exact_control_objects_and_canonical_u64_strings_decode() {
    let targets: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/control_targets.json")).unwrap();
    let encode_object = |entries: &[(String, Value)]| -> String {
        let fields: Vec<String> = entries
            .iter()
            .map(|(key, value)| {
                format!(
                    "{}:{}",
                    serde_json::to_string(key).unwrap(),
                    serde_json::to_string(value).unwrap()
                )
            })
            .collect();
        format!("{{{}}}", fields.join(","))
    };
    for target in &targets {
        assert_eq!(
            serde_json::to_value(serde_json::from_value::<ControlTarget>(target.clone()).unwrap())
                .unwrap(),
            *target
        );
        for field in target.as_object().unwrap().keys() {
            let mut missing = target.clone();
            missing.as_object_mut().unwrap().remove(field);
            assert!(
                serde_json::from_value::<ControlTarget>(missing).is_err(),
                "missing {field}"
            );
            for bad in [json!(0), json!(null), json!([]), json!({})] {
                let mut changed = target.clone();
                changed[field] = bad;
                assert!(
                    serde_json::from_value::<ControlTarget>(changed.clone()).is_err(),
                    "mistyped {field} in {changed}"
                );
            }
        }
        for field in ["extra", "run_id", "operation_id", "command_id"] {
            if target.get(field).is_none() {
                for value in [json!("1"), json!(null), json!([]), json!({"nested": true})] {
                    let mut extra = target.clone();
                    extra[field] = value;
                    assert!(
                        serde_json::from_value::<ControlTarget>(extra).is_err(),
                        "extra {field}"
                    );
                }
            }
        }
        for blank in ["", " ", "\t\n", "\u{3000}"] {
            for scope in ["session_id", "thread_id"] {
                let mut changed = target.clone();
                changed[scope] = json!(blank);
                assert!(
                    serde_json::from_value::<ControlTarget>(changed).is_err(),
                    "blank {scope}"
                );
            }
            if target["kind"] == "wait" {
                let mut changed = target.clone();
                changed["command_id"] = json!(blank);
                assert!(
                    serde_json::from_value::<ControlTarget>(changed).is_err(),
                    "blank wait command_id"
                );
            }
        }
        for field in ["runtime_incarnation", "run_id", "operation_id"] {
            if target.get(field).is_some() {
                for bad in [
                    "",
                    "00",
                    "01",
                    "+1",
                    "-1",
                    " 1",
                    "1 ",
                    "1.0",
                    "1e3",
                    "18446744073709551616",
                    "999999999999999999999999999999",
                ] {
                    let mut changed = target.clone();
                    changed[field] = json!(bad);
                    let err = serde_json::from_value::<ControlTarget>(changed)
                        .expect_err("non-canonical numeric id must be rejected")
                        .to_string();
                    if !bad.is_empty() {
                        assert!(
                            !err.contains(bad),
                            "error echoed numeric input {bad}: {err}"
                        );
                    }
                }
            }
        }
        let entries: Vec<(String, Value)> = target
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        for duplicate in 0..entries.len() {
            let mut duplicated = entries.clone();
            duplicated.push(entries[duplicate].clone());
            let raw = encode_object(&duplicated);
            let err = serde_json::from_str::<ControlTarget>(&raw)
                .expect_err("duplicate field must be rejected")
                .to_string();
            assert!(
                !err.contains("18446744073709551615"),
                "duplicate error echoed numeric input: {err}"
            );
        }
    }
    for kind in ["thread", "Run", "run ", ""] {
        let mut unknown = targets[0].clone();
        unknown["kind"] = json!(kind);
        assert!(serde_json::from_value::<ControlTarget>(unknown).is_err());
    }
    for wrong in [
        json!(null),
        json!(0),
        json!("run"),
        json!([]),
        json!(["run", "s", "root", "1", "2"]),
        json!(["compaction", "s", "root", "1", "2"]),
        json!(["wait", "s", "root", "1", "wait-1"]),
    ] {
        assert!(
            serde_json::from_value::<ControlTarget>(wrong.clone()).is_err(),
            "wrong shape accepted: {wrong}"
        );
    }
    let duplicate_run = r#"{"kind":"run","session_id":"s","thread_id":"t","runtime_incarnation":"0","run_id":"18446744073709551615","run_id":"18446744073709551615"}"#;
    let err = serde_json::from_str::<ControlTarget>(duplicate_run)
        .expect_err("duplicate run target must be rejected")
        .to_string();
    assert!(!err.contains("18446744073709551615"), "error echoed: {err}");
}

#[test]
fn controls_require_a_target_and_only_abort_accepts_standalone_work() {
    let samples: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/control_targets.json")).unwrap();
    let commands: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/commands.json")).unwrap();
    for mut command in commands.into_iter().filter(|c| c.get("target").is_some()) {
        command.as_object_mut().unwrap().remove("target");
        assert!(serde_json::from_value::<RuntimeCommand>(command.clone()).is_err());
        for sample in &samples {
            command["target"] = sample.clone();
            let decoded = serde_json::from_value::<RuntimeCommand>(command.clone());
            assert_eq!(
                decoded.is_ok(),
                command["kind"] == "abort" || sample["kind"] == "run",
                "{command}"
            );
        }
        command["target"] = samples[0].clone();
        command["unexpected"] = json!(true);
        assert!(serde_json::from_value::<RuntimeCommand>(command).is_err());
    }
    // A legacy summary cannot supply a target, even when it reports an active_run_id.
    let mut legacy = json!({"thread_id":"root", "depth":0, "child_thread_ids":[], "status":"running", "active_run_id":1});
    let parsed: ThreadSummary = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(parsed.control_target, None);
    assert_eq!(parsed.latest_run_id, None);
    assert!(parsed.has_pending_work);
    legacy["has_pending_work"] = json!(true);
    assert_eq!(serde_json::to_value(parsed).unwrap(), legacy);
}

#[test]
fn latest_run_id_uses_the_same_exact_decimal_wire_format_as_a_run_target() {
    let (rt, _) = setup();
    let mut summary = rt.inspect_graph().threads.remove(0);
    let mut wire = serde_json::to_value(&summary).unwrap();
    assert!(wire.get("latest_run_id").is_none());
    assert_eq!(wire["has_pending_work"], false);
    for id in [0, 9_007_199_254_740_993, u64::MAX] {
        summary.latest_run_id = Some(RunId(id));
        wire = serde_json::to_value(&summary).unwrap();
        assert_eq!(wire["latest_run_id"], id.to_string());
        assert_eq!(
            serde_json::from_value::<ThreadSummary>(wire.clone()).unwrap(),
            summary
        );
    }
    for bad in [
        json!(1),
        json!(null),
        json!("01"),
        json!("+1"),
        json!("18446744073709551616"),
    ] {
        wire["latest_run_id"] = bad;
        assert!(serde_json::from_value::<ThreadSummary>(wire.clone()).is_err());
    }
}

#[test]
fn late_commands_for_a_never_stop_or_inject_into_b() {
    let (mut rt, root) = setup();
    let model_a = start(&mut rt, &root, "a", 1);
    let a = observed(&rt, &root);
    finish(&mut rt, &model_a, 2);
    reject_stale(&mut rt, &root, &a);
    let model_b = start(&mut rt, &root, "b", 3);
    let b = observed(&rt, &root);
    assert_eq!(
        b,
        ControlTarget::run(
            SessionId::new(SESSION),
            root.clone(),
            model_b.runtime_incarnation,
            model_b.run_id
        )
    );
    let before = rt.checkpoint_v3();
    reject_stale(&mut rt, &root, &a);
    for (session, thread, generation) in [
        ("other", "root", 1),
        (SESSION, "other", 1),
        (SESSION, "root", 2),
    ] {
        let foreign = ControlTarget::run(
            SessionId::new(session),
            ThreadId::new(thread),
            RuntimeIncarnation(generation),
            model_b.run_id,
        );
        reject_stale(&mut rt, &root, &foreign);
    }
    let out = rt.step(LogicalTime(3)).unwrap();
    assert!(!out.state_changed);
    assert!(out.operations.is_empty() && out.events.is_empty() && out.command_outcomes.is_empty());
    assert_eq!(rt.checkpoint_v3(), before);
    finish(&mut rt, &model_b, 4);
}

#[test]
fn finalization_only_marks_runs_it_actually_stops_even_with_identical_reasons() {
    use agentkit_runtime_core::{CloseThreadCommand, SideEffectStatus};

    let (mut rt, root) = setup();
    let [done, pending, cancelled, closed] =
        ["done", "pending", "cancelled", "closed"].map(ThreadId::new);
    for id in [&done, &pending, &cancelled, &closed] {
        rt.attach_thread(AttachThreadSpec::new(id.clone())).unwrap();
    }
    let stopped = start(&mut rt, &root, "user", 1);
    let completed = start(&mut rt, &done, "complete", 2);
    let unfinished = start(&mut rt, &pending, "unfinished", 3);
    let receipt = start(&mut rt, &cancelled, "worker", 4);
    // All four main slots are occupied. This Run starts, but cannot dispatch yet.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("close-me"),
        closed.clone(),
        "waiting for a slot",
    )))
    .unwrap();
    let waiting = rt.step(LogicalTime(5)).unwrap();
    assert!(waiting.operations.is_empty());
    let waiting_run = rt.inspect_thread(&closed).unwrap().active_run_id.unwrap();
    let reason = "daemon shutdown";
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("stop"),
        thread_id: root.clone(),
        target: observed(&rt, &root),
        reason: Some(reason.into()),
    }))
    .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close"),
        thread_id: closed.clone(),
    }))
    .unwrap();
    rt.ingest_result(OperationResult::model_ok(
        completed.runtime_incarnation,
        completed.operation_id,
        done.clone(),
        completed.run_id,
        completed.step_id,
        completed.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done")),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::model_err(
        receipt.runtime_incarnation,
        receipt.operation_id,
        cancelled.clone(),
        receipt.run_id,
        receipt.step_id,
        receipt.attempt,
        false,
        OperationError::cancelled(reason, SideEffectStatus::None),
    ))
    .unwrap();

    let mode = StepMode::Finalize {
        reason: reason.into(),
    };
    let mut replay = rt.clone();
    let out = rt.step_with_mode(LogicalTime(6), mode.clone()).unwrap();
    assert_eq!(out, replay.step_with_mode(LogicalTime(6), mode).unwrap());
    assert_eq!(rt.checkpoint_v3(), replay.checkpoint_v3());
    assert_eq!(rt.inspect_graph(), replay.inspect_graph());
    assert!(matches!(
        out.operations.as_slice(),
        [Operation::Cancel(user), Operation::Cancel(shutdown)]
            if user.target_operation_id == stopped.operation_id
                && shutdown.target_operation_id == unfinished.operation_id
    ));
    assert!(matches!(
        out.command_outcomes.as_slice(),
        [CommandOutcome::Admitted { thread_id: user, .. }, CommandOutcome::Admitted { thread_id: closing, .. }]
            if user == &root && closing == &closed
    ));
    let terminal: Vec<_> = out
        .events
        .iter()
        .filter_map(|event| match &event.payload {
            RuntimeEventPayload::RunSettled {
                outcome,
                abort_origin,
                ..
            } => {
                assert_eq!(rt.last_run_outcome(&event.thread_id), Some(outcome));
                Some((&event.thread_id, event.run_id, *abort_origin))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        terminal,
        [
            (&root, Some(stopped.run_id), Some(RunAbortOrigin::Command)),
            (&closed, Some(waiting_run), None),
            (&done, Some(completed.run_id), None),
            (&cancelled, Some(receipt.run_id), None),
            (
                &pending,
                Some(unfinished.run_id),
                Some(RunAbortOrigin::Finalization)
            ),
        ]
    );
    for id in [&root, &pending, &cancelled] {
        assert_eq!(
            rt.last_run_outcome(id),
            Some(&RunOutcome::Aborted {
                reason: Some(reason.into()),
                side_effect_status: SideEffectStatus::None,
            })
        );
    }
    assert!(matches!(
        rt.last_run_outcome(&done),
        Some(RunOutcome::Settled { .. })
    ));
    assert_eq!(rt.last_run_outcome(&ThreadId::new("missing")), None);
    assert!(
        rt.inspect_graph()
            .threads
            .iter()
            .all(|thread| !thread.has_pending_work)
    );
    let cp = rt.checkpoint_v3();
    assert!(
        cp.body
            .threads
            .iter()
            .all(|thread| !thread.has_pending_work())
    );
    assert!(!serde_json::to_string(&cp).unwrap().contains("abort_origin"));
    let (mut recovered, recovery) = Runtime::recover_v3(
        RuntimeConfig::new(SessionId::new(SESSION)),
        cp,
        transcript_windows(&rt),
        LogicalTime(7),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    assert!(
        !recovery
            .events
            .iter()
            .any(|event| matches!(event.payload, RuntimeEventPayload::RunSettled { .. }))
    );
    assert_eq!(
        recovered.last_run_outcome(&pending),
        rt.last_run_outcome(&pending)
    );
    let successor = start(&mut recovered, &pending, "next", 8);
    assert_ne!(successor.run_id, unfinished.run_id);
    let next = recovered
        .inspect_graph()
        .threads
        .into_iter()
        .find(|s| s.thread_id == pending)
        .unwrap();
    assert_eq!(next.latest_run_id, Some(successor.run_id));
    assert!(next.has_pending_work);
    assert_eq!(recovered.last_run_outcome(&pending), None);
}

#[test]
fn finalization_rechecks_buffered_targets_after_stop_once_and_deterministically() {
    let (mut rt, root) = setup();
    let model = start(&mut rt, &root, "a", 1);
    let target = observed(&rt, &root);
    for command in inputs(&root, &target)
        .into_iter()
        .chain([abort(&root, &target)])
    {
        rt.ingest_command(command).unwrap();
    }
    let mode = StepMode::Finalize {
        reason: "shutdown".into(),
    };
    let mut replay = rt.clone();
    let out = rt.step_with_mode(LogicalTime(2), mode.clone()).unwrap();
    assert_eq!(replay.step_with_mode(LogicalTime(2), mode).unwrap(), out);
    assert_eq!(replay.checkpoint_v3(), rt.checkpoint_v3());
    let rejected = |id| CommandOutcome::Rejected {
        command_id: CommandId::new(id),
        error: CoreError::ControlTargetChanged {
            thread_id: root.clone(),
        },
    };
    assert_eq!(
        out.command_outcomes,
        [
            CommandOutcome::Admitted {
                command_id: CommandId::new("stop"),
                thread_id: root.clone()
            },
            rejected("s"),
            rejected("f"),
        ]
    );
    assert!(
        matches!(out.operations.as_slice(), [Operation::Cancel(c)] if c.target_operation_id == model.operation_id)
    );
    assert_eq!(
        out.events
            .iter()
            .filter(|event| matches!(event.payload, RuntimeEventPayload::RunSettled { .. }))
            .count(),
        1
    );
    assert!(out.new_entries.is_empty());
    assert_eq!(rt.control_target(&root), None);
}

#[test]
fn standalone_compactions_are_distinct_even_with_identical_history() {
    let (mut rt, root) = setup();
    let model = start(&mut rt, &root, "seed", 1);
    finish(&mut rt, &model, 2);
    let mut previous = None;
    for at in [3, 5] {
        rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new(format!("compact-{at}")),
            thread_id: root.clone(),
        }))
        .unwrap();
        let out = rt.step(LogicalTime(at)).unwrap();
        let [Operation::CompactContext(op)] = out.operations.as_slice() else {
            panic!("missing compaction")
        };
        let target = observed(&rt, &root);
        assert_eq!(
            serde_json::to_value(&target).unwrap(),
            json!({
                "kind": "compaction", "session_id": SESSION, "thread_id": root,
                "runtime_incarnation": op.runtime_incarnation.0.to_string(), "operation_id": op.operation_id.0.to_string()
            })
        );
        if let Some(old) = previous {
            reject_stale(&mut rt, &root, &old);
        }
        rt.ingest_command(abort(&root, &target)).unwrap();
        let aborted = rt.step(LogicalTime(at + 1)).unwrap();
        assert!(
            matches!(aborted.operations.as_slice(), [Operation::Cancel(c)] if c.target_operation_id == op.operation_id)
        );
        assert_eq!(rt.control_target(&root), None);
        previous = Some(target);
    }
}

#[test]
fn standalone_compaction_failure_overwrites_the_legacy_outcome_but_has_no_run() {
    let (mut rt, root) = setup();
    let model = start(&mut rt, &root, "seed", 1);
    finish(&mut rt, &model, 2);
    assert!(matches!(
        rt.last_run_outcome(&root),
        Some(RunOutcome::Settled { .. })
    ));
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("compact"),
        thread_id: root.clone(),
    }))
    .unwrap();
    let step = rt.step(LogicalTime(3)).unwrap();
    let [Operation::CompactContext(op)] = step.operations.as_slice() else {
        panic!("missing compaction");
    };
    rt.ingest_result(OperationResult::compaction_err(
        op.runtime_incarnation,
        op.operation_id,
        root.clone(),
        op.source_leaf_id,
        op.context_hash.clone(),
        OperationError::compaction_failed("error"),
    ))
    .unwrap();
    let failed = rt.step(LogicalTime(4)).unwrap();
    assert!(
        !failed
            .events
            .iter()
            .any(|event| matches!(event.payload, RuntimeEventPayload::RunSettled { .. }))
    );
    let summary = &rt.inspect_graph().threads[0];
    assert!(!summary.has_pending_work);
    assert_eq!(summary.latest_run_id, Some(model.run_id));
    assert!(
        matches!(rt.last_run_outcome(&root), Some(RunOutcome::Failed { error }) if error.code == "compaction_failed")
    );
    assert_eq!(
        rt.last_run_outcome(&root),
        rt.checkpoint().threads[0].last_run_outcome.as_ref()
    );
}

#[test]
fn a_queued_prompt_alone_counts_as_pending_without_inventing_a_run() {
    let (rt, root) = setup();
    let mut checkpoint = rt.checkpoint();
    let thread = &mut checkpoint.threads[0];
    assert!(!thread.has_pending_work());
    // A checkpoint may retain queued work without an active Run or Compaction.
    thread.queued_prompts.push(PromptCommand::text(
        CommandId::new("queued"),
        root.clone(),
        "later",
    ));
    assert!(thread.has_pending_work());
    let (mut recovered, output) = Runtime::recover(
        RuntimeConfig::new(SessionId::new(SESSION)),
        checkpoint,
        transcript_windows(&rt),
        LogicalTime(1),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    assert!(output.operations.is_empty());
    let summary = &recovered.inspect_graph().threads[0];
    assert!(summary.has_pending_work);
    assert_eq!(summary.latest_run_id, None);
    assert_eq!(summary.control_target, None);
    let finalized = recovered
        .step_with_mode(
            LogicalTime(2),
            StepMode::Finalize {
                reason: "shutdown".into(),
            },
        )
        .unwrap();
    assert_eq!(finalized.events.len(), 1);
    let event = &finalized.events[0];
    assert_eq!(event.run_id, None);
    assert_eq!(event.command_id, Some(CommandId::new("queued")));
    assert!(matches!(
        event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted { .. },
            abort_origin: None,
            run_facts: None,
        }
    ));
    assert!(!recovered.inspect_graph().threads[0].has_pending_work);
    assert!(!recovered.checkpoint().threads[0].has_pending_work());
    assert_eq!(recovered.last_run_outcome(&root), None);
}

#[test]
fn overflow_suspends_but_does_not_retarget_the_run() {
    let (mut rt, root) = setup();
    let seed = start(&mut rt, &root, "seed", 1);
    finish(&mut rt, &seed, 2);
    let model = start(&mut rt, &root, "overflow", 3);
    let target = observed(&rt, &root);
    rt.ingest_result(OperationResult::model_err(
        model.runtime_incarnation,
        model.operation_id,
        root.clone(),
        model.run_id,
        model.step_id,
        model.attempt,
        false,
        OperationError::model(ModelFailureKind::ContextOverflow, "full"),
    ))
    .unwrap();
    let out = rt.step(LogicalTime(4)).unwrap();
    let [Operation::CompactContext(op)] = out.operations.as_slice() else {
        panic!("missing compaction")
    };
    assert_eq!(observed(&rt, &root), target);
    let wrong = serde_json::from_value(json!({
        "kind": "compaction", "session_id": SESSION, "thread_id": root,
        "runtime_incarnation": op.runtime_incarnation.0.to_string(), "operation_id": op.operation_id.0.to_string()
    })).unwrap();
    reject_stale(&mut rt, &root, &wrong);
    for input in inputs(&root, &target) {
        assert!(matches!(
            rt.ingest_command(input),
            Err(CoreError::InvalidStateForCommand {
                status: ThreadStatus::Compacting,
                ..
            })
        ));
    }
    let suspended = &rt.inspect_graph().threads[0];
    assert_eq!(suspended.active_run_id, None);
    assert_eq!(suspended.latest_run_id, Some(model.run_id));
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::ContinueRun(
            agentkit_runtime_core::ContinueRunCommand {
                command_id: CommandId::new("continue-suspended"),
                thread_id: root.clone(),
                predecessor_run_id: model.run_id,
                text: "do not queue behind overflow".into(),
            }
        )),
        Err(CoreError::ThreadBusy {
            status: ThreadStatus::Compacting,
            ..
        })
    ));
    for origin in [RunAbortOrigin::Command, RunAbortOrigin::Finalization] {
        let mut stopped = rt.clone();
        let queued = CommandId::new("queued");
        stopped
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                queued.clone(),
                root.clone(),
                "later",
            )))
            .unwrap();
        assert!(stopped.step(LogicalTime(5)).unwrap().operations.is_empty());
        let mode = if origin == RunAbortOrigin::Command {
            stopped.ingest_command(abort(&root, &target)).unwrap();
            StepMode::Normal
        } else {
            StepMode::Finalize {
                reason: "shutdown".into(),
            }
        };
        let out = stopped.step_with_mode(LogicalTime(6), mode).unwrap();
        assert!(
            matches!(out.operations.as_slice(), [Operation::Cancel(c)] if c.target_operation_id == op.operation_id)
        );
        let settlements: Vec<_> = out
            .events
            .iter()
            .filter_map(|event| match &event.payload {
                RuntimeEventPayload::RunSettled {
                    outcome,
                    abort_origin,
                    ..
                } => {
                    assert!(matches!(outcome, RunOutcome::Aborted { .. }));
                    Some((event.command_id.clone(), event.run_id, *abort_origin))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            settlements,
            [
                (
                    Some(CommandId::new("overflow")),
                    Some(model.run_id),
                    Some(origin)
                ),
                (Some(queued), None, None),
            ]
        );
        assert_eq!(stopped.control_target(&root), None);
        let settled = &stopped.inspect_graph().threads[0];
        assert!(!settled.has_pending_work);
        assert_eq!(settled.latest_run_id, Some(model.run_id));
    }

    rt.ingest_result(OperationResult::compaction_ok(
        op.runtime_incarnation,
        op.operation_id,
        root.clone(),
        op.source_leaf_id,
        op.context_hash.clone(),
        CompactionSummary::from_text("summary"),
    ))
    .unwrap();
    let resumed = rt.step(LogicalTime(5)).unwrap();
    assert!(
        matches!(resumed.operations.as_slice(), [Operation::RunModel(m)] if m.run_id == model.run_id)
    );
    assert_eq!(observed(&rt, &root), target);
}

#[test]
fn reused_wait_command_id_cannot_make_an_old_target_abort_a_later_wait() {
    let (mut rt, root) = setup();
    let child = ThreadId::new("child");
    rt.attach_thread(AttachThreadSpec {
        parent_thread_id: Some(root.clone()),
        ..AttachThreadSpec::new(child.clone())
    })
    .unwrap();
    let model = start(&mut rt, &child, "child-work", 1);
    let command_id = CommandId::new("same-wait");
    let mut targets: Vec<(ControlTarget, u64)> = Vec::new();
    for at in [2, 4] {
        rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: command_id.clone(),
            thread_id: root.clone(),
            targets: vec![child.clone()],
            mode: WaitMode::All,
            timeout_ms: Some(100),
        }))
        .unwrap();
        rt.step(LogicalTime(at)).unwrap();
        let target = observed(&rt, &root);
        let operation_id = rt
            .inspect_thread(&root)
            .unwrap()
            .active_wait
            .unwrap()
            .operation_id
            .unwrap();
        assert_eq!(
            target,
            serde_json::from_value(json!({
                "kind": "wait", "session_id": SESSION, "thread_id": root,
                "runtime_incarnation": model.runtime_incarnation.0.to_string(),
                "command_id": command_id, "operation_id": operation_id.0.to_string()
            }))
            .unwrap()
        );
        if let Some((previous, previous_operation_id)) = targets.last() {
            assert!(operation_id.0 > *previous_operation_id);
            assert_ne!(&target, previous);
            assert_eq!(
                rt.ingest_command(abort(&root, previous)).unwrap_err(),
                CoreError::ControlTargetChanged {
                    thread_id: root.clone()
                }
            );
        }
        targets.push((target.clone(), operation_id.0));
        rt.ingest_command(abort(&root, &target)).unwrap();
        let aborted = rt.step(LogicalTime(at + 1)).unwrap();
        assert!(aborted.events.iter().any(|event| matches!(
            &event.payload, RuntimeEventPayload::WaitCompleted { result, .. }
                if result.status == WaitOutcomeStatus::Aborted && event.command_id.as_ref() == Some(&command_id)
        )));
    }
    assert_eq!(targets.len(), 2);
    reject_stale(&mut rt, &root, &targets[0].0);
    // Above ABA proof starts from ingest: the old target was rejected on Abort as soon as the
    // same Wait command id became active again, and remains stale after settlement.
}

#[test]
fn immediately_completed_or_timed_out_wait_does_not_allocate_an_operation_id() {
    let (mut rt, root) = setup();
    let child = ThreadId::new("child");
    rt.attach_thread(AttachThreadSpec {
        parent_thread_id: Some(root.clone()),
        ..AttachThreadSpec::new(child.clone())
    })
    .unwrap();

    let before_completed = rt.checkpoint().counters.next_operation_id;
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("immediate-complete"),
        thread_id: root.clone(),
        targets: vec![child.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(100),
    }))
    .unwrap();
    let completed = rt.step(LogicalTime(1)).unwrap();
    assert!(completed.events.iter().any(|event| matches!(
        &event.payload, RuntimeEventPayload::WaitCompleted { result, .. }
            if result.status == WaitOutcomeStatus::Completed
    )));
    assert_eq!(rt.checkpoint().counters.next_operation_id, before_completed);
    assert_eq!(rt.control_target(&root), None);

    let model = start(&mut rt, &child, "child-work", 2);
    let before_timed_out = rt.checkpoint().counters.next_operation_id;
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("immediate-timeout"),
        thread_id: root.clone(),
        targets: vec![child.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(0),
    }))
    .unwrap();
    let timed_out = rt.step(LogicalTime(3)).unwrap();
    assert!(timed_out.events.iter().any(|event| matches!(
        &event.payload, RuntimeEventPayload::WaitCompleted { result, .. }
            if result.status == WaitOutcomeStatus::TimedOut
    )));
    assert_eq!(rt.checkpoint().counters.next_operation_id, before_timed_out);
    assert_eq!(rt.control_target(&root), None);
    finish(&mut rt, &model, 4);
}

#[test]
fn checkpoint_serde_preserves_active_wait_operation_id_and_accepts_legacy_wait() {
    let (mut rt, root) = setup();
    let child = ThreadId::new("child");
    rt.attach_thread(AttachThreadSpec {
        parent_thread_id: Some(root.clone()),
        ..AttachThreadSpec::new(child.clone())
    })
    .unwrap();
    let model = start(&mut rt, &child, "child-work", 1);
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("wait-legacy-shape"),
        thread_id: root.clone(),
        targets: vec![child.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(100),
    }))
    .unwrap();
    rt.step(LogicalTime(2)).unwrap();
    let operation_id = rt
        .inspect_thread(&root)
        .unwrap()
        .active_wait
        .unwrap()
        .operation_id
        .unwrap();
    let checkpoint = rt.checkpoint();
    let rendered = serde_json::to_value(&checkpoint).unwrap();
    let root_index = checkpoint
        .threads
        .iter()
        .position(|thread| thread.thread_id == root)
        .unwrap();
    assert_eq!(
        rendered["threads"][root_index]["active_wait"]["operation_id"],
        json!(operation_id.0)
    );
    let decoded: CoreCheckpoint = serde_json::from_value(rendered.clone()).unwrap();
    decoded.validate().unwrap();
    assert_eq!(
        decoded.threads[root_index]
            .active_wait
            .as_ref()
            .unwrap()
            .operation_id,
        Some(operation_id)
    );
    assert_eq!(serde_json::to_value(&decoded).unwrap(), rendered);
    let mut beyond_counter = decoded.clone();
    beyond_counter.threads[root_index]
        .active_wait
        .as_mut()
        .unwrap()
        .operation_id = Some(OperationId(decoded.counters.next_operation_id));
    assert_eq!(
        beyond_counter.validate().unwrap_err().code(),
        "corrupted_checkpoint"
    );

    let mut legacy = rendered;
    assert!(
        legacy["threads"][root_index]["active_wait"]
            .as_object_mut()
            .unwrap()
            .remove("operation_id")
            .is_some()
    );
    let legacy: CoreCheckpoint = serde_json::from_value(legacy).unwrap();
    legacy.validate().unwrap();
    assert_eq!(
        legacy.threads[root_index]
            .active_wait
            .as_ref()
            .unwrap()
            .operation_id,
        None
    );
    let windows = transcript_windows(&rt);
    let (recovered, out) = Runtime::recover(
        RuntimeConfig::new(SessionId::new(SESSION)),
        legacy,
        windows,
        LogicalTime(3),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
    assert!(out.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.status == WaitOutcomeStatus::Recovered
                && event.thread_id == root
                && event.command_id.as_ref() == Some(&CommandId::new("wait-legacy-shape"))
    )));
    assert_eq!(recovered.control_target(&root), None);
    assert_eq!(
        recovered.inspect_thread(&child).unwrap().status,
        ThreadStatus::Errored
    );
    finish(&mut rt, &model, 4);
}

#[test]
fn standalone_wait_tracks_the_originating_command_and_leaves_children_running() {
    let (mut rt, root) = setup();
    let child = ThreadId::new("child");
    rt.attach_thread(AttachThreadSpec {
        parent_thread_id: Some(root.clone()),
        ..AttachThreadSpec::new(child.clone())
    })
    .unwrap();
    let model = start(&mut rt, &child, "child-work", 1);
    let child_target = observed(&rt, &child);
    let mut previous = None;
    for at in [2, 4] {
        let command_id = CommandId::new(format!("wait-{at}"));
        rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: command_id.clone(),
            thread_id: root.clone(),
            targets: vec![child.clone()],
            mode: WaitMode::All,
            timeout_ms: Some(100),
        }))
        .unwrap();
        rt.step(LogicalTime(at)).unwrap();
        let operation_id = rt
            .inspect_thread(&root)
            .unwrap()
            .active_wait
            .unwrap()
            .operation_id
            .expect("active standalone Wait exposes its runtime operation_id");
        let target = observed(&rt, &root);
        assert_eq!(
            serde_json::to_value(&target).unwrap(),
            json!({
                "kind": "wait", "session_id": SESSION, "thread_id": root,
                "runtime_incarnation": model.runtime_incarnation.0.to_string(), "command_id": command_id,
                "operation_id": operation_id.0.to_string()
            })
        );
        if let Some(old) = previous {
            reject_stale(&mut rt, &root, &old);
        }
        reject_stale(&mut rt, &root, &child_target);
        for input in inputs(&root, &target) {
            assert!(matches!(
                rt.ingest_command(input),
                Err(CoreError::InvalidStateForCommand {
                    status: ThreadStatus::WaitingAgents,
                    ..
                })
            ));
        }
        rt.ingest_command(abort(&root, &target)).unwrap();
        let aborted = rt.step(LogicalTime(at + 1)).unwrap();
        assert!(aborted.operations.is_empty());
        assert!(aborted.events.iter().any(|event| matches!(
            &event.payload, RuntimeEventPayload::WaitCompleted { result, .. }
                if result.status == WaitOutcomeStatus::Aborted && event.command_id.as_ref() == Some(&command_id)
        )));
        assert_eq!(observed(&rt, &child), child_target);
        assert_eq!(rt.control_target(&root), None);
        previous = Some(target);
    }
    let parent = start(&mut rt, &root, "parent-work", 6);
    reject_stale(&mut rt, &root, &previous.unwrap());
    let parent_target = observed(&rt, &root);
    rt.ingest_command(abort(&root, &parent_target)).unwrap();
    let out = rt.step(LogicalTime(7)).unwrap();
    assert!(
        matches!(out.operations.as_slice(), [Operation::Cancel(c)] if c.target_operation_id == parent.operation_id)
    );
    assert_eq!(observed(&rt, &child), child_target);
}
