//! A continuation must start one linked Run now or be rejected. It is never a queued Prompt.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CloseThreadCommand, CommandId, CommandOutcome,
    CompactCommand, CompactionSummary, ContinueRunCommand, CoreError, DurabilityClass,
    IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation, OperationError,
    OperationResult, PromptCommand, RecoveryPolicy, RunAbortOrigin, RunFacts, RunId,
    RunModelOperation, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    SessionId, SideEffectStatus, StepMode, StepOutput, SystemPrompt, ThreadId, ThreadStatus,
    TranscriptEntryKind, WaitCommand, WaitMode,
};

const TEXT: &str = "  \n先核对已有结果\t ";

fn root() -> ThreadId {
    ThreadId::new("root")
}

fn config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("continuation"))
        .with_default_system_prompt(SystemPrompt::new("read only"));
    cfg.compaction_policy.keep_recent_messages = 0;
    cfg
}

fn setup() -> Runtime {
    let mut rt = Runtime::new(config(), LogicalTime(0)).unwrap();
    rt.attach_thread(AttachThreadSpec::new(root())).unwrap();
    rt
}

fn prompt(id: &str, thread: &ThreadId) -> RuntimeCommand {
    RuntimeCommand::Prompt(PromptCommand::text(CommandId::new(id), thread.clone(), id))
}

fn continuation(id: &str, predecessor: RunId) -> RuntimeCommand {
    RuntimeCommand::ContinueRun(ContinueRunCommand {
        command_id: CommandId::new(id),
        thread_id: root(),
        predecessor_run_id: predecessor,
        text: TEXT.into(),
    })
}

fn compact() -> RuntimeCommand {
    RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("compact"),
        thread_id: root(),
    })
}

fn shutdown() -> StepMode {
    StepMode::Finalize {
        reason: "shutdown".into(),
    }
}

fn model(out: &StepOutput) -> &RunModelOperation {
    let [Operation::RunModel(op)] = out.operations.as_slice() else {
        panic!("expected one model request: {out:?}");
    };
    op
}

fn finish(op: &RunModelOperation) -> OperationResult {
    OperationResult::model_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.run_id,
        op.step_id,
        op.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done")),
    )
}

fn interrupted() -> (Runtime, RunId) {
    let mut rt = setup();
    rt.ingest_command(prompt("original", &root())).unwrap();
    let out = rt.step_with_mode(LogicalTime(1), shutdown()).unwrap();
    let predecessor = out.new_entries[0].entry.run_id.unwrap();
    assert!(matches!(
        rt.last_run_outcome(&root()),
        Some(RunOutcome::Aborted { .. })
    ));
    (rt, predecessor)
}

fn assert_admitted(out: &StepOutput, id: &str) {
    assert_eq!(
        out.command_outcomes,
        [CommandOutcome::Admitted {
            command_id: CommandId::new(id),
            thread_id: root(),
        }]
    );
    assert!(out.state_changed);
}

fn assert_started(out: &StepOutput, id: &str, predecessor: Option<RunId>, text: &str) -> RunId {
    assert_admitted(out, id);
    let [delta] = out.new_entries.as_slice() else {
        panic!("expected a single new input: {out:?}")
    };
    let entry = &delta.entry;
    let run = entry.run_id.unwrap();
    assert_ne!(Some(run), predecessor);
    assert_eq!(delta.thread_id, root());
    assert_eq!(
        entry.kind,
        TranscriptEntryKind::Message {
            message: CanonicalMessage::text(MessageRole::User, text),
        }
    );
    let starts: Vec<_> = out
        .events
        .iter()
        .filter(|ev| matches!(ev.payload, RuntimeEventPayload::RunStarted { .. }))
        .collect();
    let [start] = starts.as_slice() else {
        panic!("expected one RunStarted: {out:?}")
    };
    assert_eq!(start.durability, DurabilityClass::Durable);
    assert_eq!(start.thread_id, root());
    assert_eq!(start.command_id.as_ref(), Some(&CommandId::new(id)));
    assert_eq!(start.run_id, Some(run));
    assert_eq!(start.step_id, entry.step_id);
    assert_eq!(
        start.payload,
        RuntimeEventPayload::RunStarted {
            prompt_entry_id: entry.entry_id,
            continued_from: predecessor,
        }
    );
    assert!(out.events.iter().any(|ev| ev.command_id == start.command_id
        && ev.run_id == start.run_id
        && ev.payload
            == RuntimeEventPayload::MessageAppended {
                entry_id: entry.entry_id,
                role: MessageRole::User
            }));
    run
}

fn reject_stale(rt: &mut Runtime, predecessor: RunId) {
    assert!(
        matches!(rt.ingest_command(continuation("stale", predecessor)),
        Err(CoreError::InvalidStateForCommand { command, .. }) if command == "continue_run")
    );
}

#[test]
fn two_claimants_get_one_linked_run_and_one_verbatim_message_in_normal_context() {
    let (mut rt, predecessor) = interrupted();
    let ack = rt
        .ingest_command(continuation("first", predecessor))
        .unwrap();
    assert_eq!(ack.command_id, CommandId::new("first"));
    assert_eq!(ack.thread_id, root());
    assert!(matches!(
        rt.ingest_command(continuation("second", predecessor)),
        Err(CoreError::ThreadBusy { .. })
    ));
    let mut replay = rt.clone();
    let out = rt.step(LogicalTime(2)).unwrap();
    assert_eq!(replay.step(LogicalTime(2)).unwrap(), out);
    let run = assert_started(&out, "first", Some(predecessor), TEXT);
    let op = model(&out);
    assert_eq!((op.run_id, &op.thread_id), (run, &root()));
    assert_eq!(
        op.messages,
        [
            CanonicalMessage::text(MessageRole::System, "read only"),
            CanonicalMessage::text(MessageRole::User, "original"),
            CanonicalMessage::text(MessageRole::User, TEXT),
        ]
    );
    assert!(matches!(
        rt.ingest_command(continuation("busy", run)),
        Err(CoreError::ThreadBusy { .. })
    ));
    rt.ingest_result(finish(op)).unwrap();
    let done = rt.step(LogicalTime(3)).unwrap();
    assert!(done.operations.is_empty());
    assert_eq!(rt.inspect_graph().threads[0].latest_run_id, Some(run));
    reject_stale(&mut rt, predecessor);
    assert!(!rt.step(LogicalTime(4)).unwrap().state_changed);
}

#[test]
fn missing_foreign_and_blank_claims_neither_mutate_nor_reserve_the_thread() {
    let mut rt = setup();
    reject_stale(&mut rt, RunId(1));
    let other = ThreadId::new("other");
    rt.attach_thread(AttachThreadSpec::new(other.clone()))
        .unwrap();
    rt.ingest_command(prompt("on other", &other)).unwrap();
    rt.ingest_command(prompt("original", &root())).unwrap();
    let out = rt.step_with_mode(LogicalTime(1), shutdown()).unwrap();
    let foreign = out.new_entries[0].entry.run_id.unwrap();
    let local = out.new_entries[1].entry.run_id.unwrap();
    let before = rt.checkpoint();
    reject_stale(&mut rt, foreign);
    for text in ["", "\t\n", " \u{3000}"] {
        let blank = ContinueRunCommand {
            command_id: CommandId::new("blank"),
            thread_id: root(),
            predecessor_run_id: local,
            text: text.into(),
        };
        assert!(matches!(
            rt.ingest_command(RuntimeCommand::ContinueRun(blank)),
            Err(CoreError::InvalidStateForCommand { .. })
        ));
    }
    assert_eq!(rt.checkpoint(), before);
    rt.ingest_command(continuation("valid", local)).unwrap();
    assert_started(
        &rt.step(LogicalTime(2)).unwrap(),
        "valid",
        Some(local),
        TEXT,
    );
}

#[test]
fn prompt_compact_and_wait_exclude_continuation_in_both_orders() {
    let (mut rt, predecessor) = interrupted();
    let child = ThreadId::new("child");
    let mut spec = AttachThreadSpec::new(child.clone());
    spec.parent_thread_id = Some(root());
    rt.attach_thread(spec).unwrap();
    rt.ingest_command(prompt("work", &child)).unwrap();
    let child_step = rt.step(LogicalTime(2)).unwrap();
    let wait = RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("wait"),
        thread_id: root(),
        targets: vec![child],
        mode: WaitMode::All,
        timeout_ms: None,
    });
    for rival in [prompt("ordinary", &root()), compact(), wait] {
        let mut first = rt.clone();
        first
            .ingest_command(continuation("continue", predecessor))
            .unwrap();
        assert!(matches!(
            first.ingest_command(rival.clone()),
            Err(CoreError::ThreadBusy { .. })
        ));
        let out = first.step(LogicalTime(3)).unwrap();
        assert_eq!(
            model(&out).run_id,
            assert_started(&out, "continue", Some(predecessor), TEXT)
        );

        let mut second = rt.clone();
        second.ingest_command(rival.clone()).unwrap();
        assert!(matches!(
            second.ingest_command(continuation("late", predecessor)),
            Err(CoreError::ThreadBusy { .. })
        ));
        let out = second.step(LogicalTime(3)).unwrap();
        assert_admitted(&out, rival.command_id().as_str());
        let receipt = match &rival {
            RuntimeCommand::Prompt(_) => {
                assert_started(&out, "ordinary", None, "ordinary");
                finish(model(&out))
            }
            RuntimeCommand::Compact(_) => {
                let [Operation::CompactContext(op)] = out.operations.as_slice() else {
                    panic!("{out:?}")
                };
                assert!(out.new_entries.is_empty());
                OperationResult::compaction_ok(
                    op.runtime_incarnation,
                    op.operation_id,
                    root(),
                    op.source_leaf_id,
                    op.context_hash.clone(),
                    CompactionSummary::from_text("summary"),
                )
            }
            RuntimeCommand::Wait(_) => {
                assert!(out.operations.is_empty() && out.new_entries.is_empty());
                assert_eq!(
                    second.inspect_thread(&root()).unwrap().status,
                    ThreadStatus::WaitingAgents
                );
                finish(model(&child_step))
            }
            _ => unreachable!(),
        };
        // Even an already buffered receipt must not let a continuation queue behind its work.
        second.ingest_result(receipt).unwrap();
        assert!(matches!(
            second.ingest_command(continuation("busy", predecessor)),
            Err(CoreError::ThreadBusy { .. })
        ));
        let done = second.step(LogicalTime(4)).unwrap();
        assert!(done.operations.is_empty() && done.command_outcomes.is_empty());
        assert!(
            !done
                .events
                .iter()
                .any(|ev| matches!(ev.payload, RuntimeEventPayload::RunStarted { .. }))
        );
        assert!(
            !second
                .inspect_graph()
                .threads
                .iter()
                .find(|t| t.thread_id == root())
                .unwrap()
                .has_pending_work
        );
        if matches!(rival, RuntimeCommand::Prompt(_)) {
            reject_stale(&mut second, predecessor);
        }
    }
}

#[test]
fn standalone_compaction_can_replace_outcome_but_not_predecessor_identity() {
    let (mut rt, predecessor) = interrupted();
    rt.ingest_command(compact()).unwrap();
    let out = rt.step(LogicalTime(2)).unwrap();
    let [Operation::CompactContext(op)] = out.operations.as_slice() else {
        panic!("{out:?}")
    };
    rt.ingest_result(OperationResult::compaction_err(
        op.runtime_incarnation,
        op.operation_id,
        root(),
        op.source_leaf_id,
        op.context_hash.clone(),
        OperationError::compaction_failed("unavailable"),
    ))
    .unwrap();
    rt.step(LogicalTime(3)).unwrap();
    assert!(matches!(
        rt.last_run_outcome(&root()),
        Some(RunOutcome::Failed { .. })
    ));
    assert_eq!(
        rt.inspect_graph().threads[0].latest_run_id,
        Some(predecessor)
    );
    rt.ingest_command(continuation("continue", predecessor))
        .unwrap();
    assert_started(
        &rt.step(LogicalTime(4)).unwrap(),
        "continue",
        Some(predecessor),
        TEXT,
    );
}

#[test]
fn close_preempts_even_an_already_buffered_continuation() {
    for close_first in [false, true] {
        let (mut rt, predecessor) = interrupted();
        let mut commands = [
            continuation("continue", predecessor),
            RuntimeCommand::CloseThread(CloseThreadCommand {
                command_id: CommandId::new("close"),
                thread_id: root(),
            }),
        ];
        if close_first {
            commands.reverse();
        }
        for cmd in commands {
            rt.ingest_command(cmd).unwrap();
        }
        let out = rt.step(LogicalTime(2)).unwrap();
        assert!(matches!(out.command_outcomes.as_slice(), [
            CommandOutcome::Admitted { command_id: close, .. },
            CommandOutcome::Rejected { command_id: rejected, error: CoreError::ThreadClosed { .. } },
        ] if close.as_str() == "close" && rejected.as_str() == "continue"));
        assert!(out.new_entries.is_empty() && out.operations.is_empty());
        assert!(
            !out.events
                .iter()
                .any(|ev| matches!(ev.payload, RuntimeEventPayload::RunStarted { .. }))
        );
        assert_eq!(
            rt.inspect_graph().threads[0].latest_run_id,
            Some(predecessor)
        );
        assert!(matches!(
            rt.ingest_command(continuation("closed", predecessor)),
            Err(CoreError::ThreadClosed { .. })
        ));
    }
}

#[test]
fn finalization_starts_and_aborts_the_successor_without_dispatch() {
    let (mut rt, predecessor) = interrupted();
    rt.ingest_command(continuation("continue", predecessor))
        .unwrap();
    let out = rt.step_with_mode(LogicalTime(2), shutdown()).unwrap();
    let run = assert_started(&out, "continue", Some(predecessor), TEXT);
    assert!(out.operations.is_empty());
    let [_, start, settled] = out.events.as_slice() else {
        panic!("{out:?}")
    };
    assert_eq!(settled.run_id, Some(run));
    assert_eq!(settled.step_id, start.step_id);
    assert_eq!(settled.command_id, start.command_id);
    assert_eq!(
        settled.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some("shutdown".into()),
                side_effect_status: SideEffectStatus::None
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            run_facts: Some(RunFacts::complete()),
        }
    );
    let summary = &rt.inspect_graph().threads[0];
    assert_eq!(summary.latest_run_id, Some(run));
    assert!(!summary.has_pending_work);
    reject_stale(&mut rt, predecessor);
    rt.ingest_command(continuation("next", run)).unwrap();
    assert_started(&rt.step(LogicalTime(3)).unwrap(), "next", Some(run), TEXT);
}

#[test]
fn recovery_settles_only_the_latest_run_and_old_receipts_do_not_finish_its_successor() {
    let mut rt = setup();
    rt.ingest_command(prompt("original", &root())).unwrap();
    let first = rt.step(LogicalTime(1)).unwrap();
    let mut predecessor = model(&first).clone();
    for at in [2, 4] {
        let windows = BTreeMap::from([(root(), rt.inspect_thread(&root()).unwrap().transcript)]);
        let (mut recovered, out) = Runtime::recover_v3(
            config(),
            rt.checkpoint_v3(),
            windows,
            LogicalTime(at),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .unwrap();
        assert!(out.operations.is_empty());
        assert!(out.events.iter().any(|ev| matches!(
            ev.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Interrupted { .. },
                ..
            }
        ) && ev.run_id == Some(predecessor.run_id)));
        if at == 4 {
            reject_stale(&mut recovered, model(&first).run_id);
        }
        let id = format!("continue-{at}");
        recovered
            .ingest_command(continuation(&id, predecessor.run_id))
            .unwrap();
        let next = recovered.step(LogicalTime(at + 1)).unwrap();
        let run = assert_started(&next, &id, Some(predecessor.run_id), TEXT);
        assert!(run > predecessor.run_id);
        recovered.ingest_result(finish(&predecessor)).unwrap();
        let stale = recovered.step(LogicalTime(at + 1)).unwrap();
        assert!(!stale.state_changed && stale.operations.is_empty());
        assert!(stale.events.iter().any(|ev| matches!(
            ev.payload,
            RuntimeEventPayload::IgnoredOperationResult {
                reason: IgnoredResultReason::StaleIncarnation,
                ..
            }
        )));
        assert_eq!(
            recovered.inspect_thread(&root()).unwrap().active_run_id,
            Some(run)
        );
        predecessor = model(&next).clone();
        rt = recovered;
    }
}

#[test]
fn an_idle_recovered_thread_with_queued_work_cannot_be_continued() {
    let (rt, predecessor) = interrupted();
    let mut cp = rt.checkpoint();
    cp.threads[0].queued_prompts.push(PromptCommand::text(
        CommandId::new("queued"),
        root(),
        "later",
    ));
    let windows = BTreeMap::from([(root(), rt.inspect_thread(&root()).unwrap().transcript)]);
    let (mut rt, _) = Runtime::recover(
        config(),
        cp,
        windows,
        LogicalTime(2),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    let summary = &rt.inspect_graph().threads[0];
    assert_eq!(summary.status, ThreadStatus::Idle);
    assert_eq!(summary.latest_run_id, Some(predecessor));
    assert!(summary.has_pending_work);
    let before = rt.checkpoint();
    assert!(matches!(
        rt.ingest_command(continuation("continue", predecessor)),
        Err(CoreError::ThreadBusy { .. })
    ));
    assert_eq!(rt.checkpoint(), before);
}
