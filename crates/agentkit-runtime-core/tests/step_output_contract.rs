//! The `StepOutput` admission contract (spec §2.3): a command accepted by `ingest_command`
//! always gets exactly one `CommandOutcome`, and `state_changed` never under-reports.

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CloseThreadCommand, CommandId,
    CommandOutcome, CompactCommand, CompactionSummary, CoreError, DurabilityClass,
    IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation, OperationResult,
    PromptCommand, RunModelOperation, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, SessionId, SteerCommand, StepOutput, ThreadId, ThreadStatus,
    TranscriptEntryKind,
};

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn config() -> RuntimeConfig {
    RuntimeConfig::new(SessionId::new("sess-step-output-contract"))
}

fn prompt(id: &str, thread: &ThreadId, text: &str) -> RuntimeCommand {
    RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(id),
        thread.clone(),
        text,
    ))
}

fn admitted(id: &str, thread: &ThreadId) -> CommandOutcome {
    CommandOutcome::Admitted {
        command_id: CommandId::new(id),
        thread_id: thread.clone(),
    }
}

fn run_model(out: &StepOutput) -> RunModelOperation {
    let [Operation::RunModel(op)] = out.operations.as_slice() else {
        panic!("expected exactly one RunModel, got {:?}", out.operations);
    };
    op.clone()
}

fn assistant_says(op: &RunModelOperation, text: &str) -> OperationResult {
    OperationResult::model_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.run_id,
        op.step_id,
        op.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text)),
    )
}

/// Prompt -> RunModel -> final assistant text, for one settled turn.
fn settle_run(rt: &mut Runtime, thread: &ThreadId, prompt_id: &str, reply: &str, at: u64) {
    rt.ingest_command(prompt(prompt_id, thread, "turn"))
        .unwrap();
    let out = rt.step(ms(at)).unwrap();
    rt.ingest_result(assistant_says(&run_model(&out), reply))
        .unwrap();
    rt.step(ms(at + 10)).unwrap();
}

#[test]
fn same_tick_abort_rejects_steer_in_command_outcomes() {
    let mut cfg = config();
    cfg.model_timeout_ms = Some(50);
    let mut rt = Runtime::new(cfg, ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    // 1. Steer buffered first, Abort second: the Abort runs first and the Steer is rejected.
    rt.ingest_command(prompt("p1", &root, "long generation"))
        .unwrap();
    rt.step(ms(10)).unwrap();
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-1"),
        root.clone(),
        rt.control_target(&root).expect("active run target"),
        "actually, do something else",
    )))
    .expect("steer is admissible while the run awaits the model");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-1"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active run target"),
        reason: Some("user pressed stop".to_string()),
    }))
    .unwrap();

    let s2 = rt.step(ms(20)).unwrap();
    assert_eq!(
        s2.command_outcomes,
        vec![
            admitted("abort-1", &root),
            CommandOutcome::Rejected {
                command_id: CommandId::new("steer-1"),
                error: CoreError::ControlTargetChanged {
                    thread_id: root.clone(),
                },
            },
        ],
        "no buffered command may be dropped without an outcome"
    );
    assert!(
        !s2.events
            .iter()
            .any(|ev| { matches!(ev.payload, RuntimeEventPayload::SteerQueued) })
    );
    assert!(s2.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Aborted { .. },
                ..
            } if ev.command_id.as_ref() == Some(&CommandId::new("p1"))
        )
    }));
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);

    // 2. CloseThread also removes the Steer target before it can be applied.
    rt.ingest_command(prompt("p2", &root, "again")).unwrap();
    rt.step(ms(30)).unwrap();
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-2"),
        root.clone(),
        rt.control_target(&root).expect("active run target"),
        "too late",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-1"),
        thread_id: root.clone(),
    }))
    .unwrap();

    let s4 = rt.step(ms(40)).unwrap();
    assert_eq!(s4.command_outcomes.len(), 2);
    assert_eq!(s4.command_outcomes[0], admitted("close-1", &root));
    assert_eq!(
        s4.command_outcomes[1],
        CommandOutcome::Rejected {
            command_id: CommandId::new("steer-2"),
            error: CoreError::ControlTargetChanged {
                thread_id: root.clone(),
            },
        }
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Closed
    );

    // 3. A deadline that fires earlier in the same step preempts a buffered FollowUp as well.
    let other = ThreadId::new("other");
    rt.attach_thread(AttachThreadSpec::new(other.clone()))
        .unwrap();
    rt.ingest_command(prompt("p3", &other, "will time out"))
        .unwrap();
    let s5 = rt.step(ms(50)).unwrap();
    let m3 = run_model(&s5);
    assert_eq!(m3.deadline, Some(ms(100)));
    rt.ingest_command(RuntimeCommand::FollowUp(
        agentkit_runtime_core::FollowUpCommand::text(
            CommandId::new("fu-1"),
            other.clone(),
            rt.control_target(&other).expect("active run target"),
            "and then some",
        ),
    ))
    .unwrap();

    // Stepping exactly onto the model deadline expires it before the FollowUp is evaluated.
    let s6 = rt.step(ms(100)).unwrap();
    assert_eq!(
        s6.command_outcomes,
        vec![CommandOutcome::Rejected {
            command_id: CommandId::new("fu-1"),
            error: CoreError::ControlTargetChanged {
                thread_id: other.clone(),
            },
        }]
    );
    assert_eq!(
        rt.inspect_thread(&other).unwrap().status,
        ThreadStatus::Errored
    );

    // 4. A Prompt skips the generic re-validation (so that one queued during Compaction stays
    //    admitted); its own handler still has to reject it when a same-step CloseThread won.
    rt.ingest_command(prompt("p4", &other, "retry after the timeout"))
        .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-2"),
        thread_id: other.clone(),
    }))
    .unwrap();
    let s7 = rt.step(ms(110)).unwrap();
    assert_eq!(
        s7.command_outcomes,
        vec![
            admitted("close-2", &other),
            CommandOutcome::Rejected {
                command_id: CommandId::new("p4"),
                error: CoreError::ThreadClosed {
                    thread_id: other.clone(),
                    status: ThreadStatus::Closed,
                },
            },
        ],
        "a Prompt preempted by a same-step close must still report its rejection"
    );
    assert!(s7.new_entries.is_empty());
    assert_eq!(
        rt.inspect_thread(&other).unwrap().status,
        ThreadStatus::Closed
    );
}

#[test]
fn queued_prompt_during_compaction_reports_admitted_in_command_outcomes() {
    let mut rt = Runtime::new(config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    settle_run(&mut rt, &root, "p1", "first reply", 10);
    settle_run(&mut rt, &root, "p2", "second reply", 30);

    // Manual compaction: the thread is Compacting with a CompactContext in flight.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("compact-1"),
        thread_id: root.clone(),
    }))
    .unwrap();
    let s5 = rt.step(ms(50)).unwrap();
    let compact_op = match &s5.operations[..] {
        [Operation::CompactContext(op)] => op.clone(),
        other => panic!("expected one CompactContext, got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // A Prompt is admitted while Compacting and queues behind the compaction. Its step
    // carries no operation and no durable event, yet it must report Admitted and count as a
    // state change (a prompt was queued).
    rt.ingest_command(prompt("p3", &root, "after compaction"))
        .unwrap();
    let s6 = rt.step(ms(60)).unwrap();
    assert_eq!(s6.command_outcomes, vec![admitted("p3", &root)]);
    assert!(s6.operations.is_empty());
    assert!(s6.events.is_empty());
    assert!(s6.new_entries.is_empty());
    assert!(s6.state_changed);
    let queued: Vec<String> = rt.checkpoint().threads[0]
        .active_compaction
        .as_ref()
        .unwrap()
        .queued_prompts
        .iter()
        .map(|p| p.command_id.as_str().to_string())
        .collect();
    assert_eq!(queued, vec!["p3"]);

    // A Steer is not admissible on a Compacting thread: rejected eagerly, before any step.
    let err = rt
        .ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-late"),
            root.clone(),
            rt.control_target(&root)
                .expect("standalone compaction target"),
            "no",
        )))
        .unwrap_err();
    assert_eq!(err.code(), "invalid_state_for_command");

    // The compaction result resumes the thread and starts the queued Prompt.
    rt.ingest_result(OperationResult::compaction_ok(
        compact_op.runtime_incarnation,
        compact_op.operation_id,
        root.clone(),
        compact_op.source_leaf_id,
        compact_op.context_hash.clone(),
        CompactionSummary::from_text("summary of the first turn"),
    ))
    .unwrap();
    let s7 = rt.step(ms(70)).unwrap();
    assert!(s7.command_outcomes.is_empty(), "p3 was already reported");
    let m3 = run_model(&s7);
    let user_texts: Vec<String> = m3
        .messages
        .iter()
        .filter(|m| m.role == MessageRole::User)
        .map(|m| {
            m.content
                .iter()
                .filter_map(|b| match b {
                    agentkit_runtime_core::ContentBlock::Text { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .collect::<String>()
        })
        .collect();
    assert_eq!(
        user_texts,
        // `CompactionSummary::from_text` yields a User-role summary message.
        vec![
            "summary of the first turn".to_string(),
            "turn".to_string(),
            "after compaction".to_string(),
        ],
        "the model context is the summary, the kept tail, and the queued prompt"
    );
    assert!(s7.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&CommandId::new("p3"))
            && matches!(ev.payload, RuntimeEventPayload::RunStarted { .. })
    }));

    // A Steer admitted mid-run is likewise Admitted with only a Transient event to show for it.
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-1"),
        root.clone(),
        rt.control_target(&root).expect("active run target"),
        "focus",
    )))
    .unwrap();
    let s8 = rt.step(ms(80)).unwrap();
    assert_eq!(s8.command_outcomes, vec![admitted("steer-1", &root)]);
    assert!(s8.operations.is_empty());
    assert!(
        s8.events
            .iter()
            .all(|ev| ev.durability == DurabilityClass::Transient)
    );
    assert!(s8.state_changed);
}

#[test]
fn noop_stale_result_sets_state_changed_false() {
    let mut rt = Runtime::new(config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(prompt("p1", &root, "hello")).unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let stale = assistant_says(&run_model(&s1), "too late");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-1"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active run target"),
        reason: None,
    }))
    .unwrap();
    rt.step(ms(20)).unwrap();

    // A tick that only ignores a late result is a pure no-op.
    rt.ingest_result(stale).unwrap();
    let before = rt.checkpoint();
    let s3 = rt.step(ms(30)).unwrap();
    assert!(!s3.state_changed);
    assert!(s3.command_outcomes.is_empty());
    assert!(s3.new_threads.is_empty());
    assert!(s3.new_entries.is_empty());
    assert!(s3.operations.is_empty());
    assert_eq!(s3.next_wakeup, None);
    assert!(!s3.events.is_empty(), "the ignore itself is still reported");
    assert!(s3.events.iter().all(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: IgnoredResultReason::Late,
                    ..
                }
            )
    }));
    // Only the logical clock advanced; everything the caller would commit is identical.
    let mut after = rt.checkpoint();
    after.last_logical_time = before.last_logical_time;
    assert_eq!(
        after, before,
        "a no-op tick must leave every durable field untouched"
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().transcript.len(),
        1,
        "the late assistant text must not reach the transcript"
    );

    // An empty tick is a no-op too.
    let s4 = rt.step(ms(40)).unwrap();
    assert_eq!(s4, StepOutput::default());

    // Contrast: an Admitted command is a state change even without any operation or event.
    rt.ingest_command(prompt("p2", &root, "again")).unwrap();
    let s5 = rt.step(ms(50)).unwrap();
    assert!(s5.state_changed);
}

#[test]
fn every_durable_event_only_appears_on_a_state_changing_tick() {
    // `state_changed` is derived from the output, so a tick that reports a Durable or
    // Transient event, an operation, an entry, or a thread can never claim `false`. The
    // checkpoints taken around every step give a second opinion that does not depend on
    // the output.
    let mut rt = Runtime::new(config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.ingest_command(prompt("p1", &root, "hello")).unwrap();

    let mut ticks = Vec::new();
    // `states[i]` is the checkpoint right before tick `i`; the last entry follows tick 3.
    let mut states = vec![rt.checkpoint()];
    ticks.push(rt.step(ms(10)).unwrap());
    let m1 = run_model(&ticks[0]);
    rt.ingest_result(assistant_says(&m1, "hi")).unwrap();
    states.push(rt.checkpoint());
    ticks.push(rt.step(ms(20)).unwrap());
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        agentkit_runtime_core::SetSystemPromptCommand::new(
            CommandId::new("sp-1"),
            root.clone(),
            "be terse",
        ),
    ))
    .unwrap();
    states.push(rt.checkpoint());
    ticks.push(rt.step(ms(30)).unwrap());
    // A late receipt turns the fourth tick into a pure no-op that only reports a Diagnostic.
    rt.ingest_result(assistant_says(&m1, "too late")).unwrap();
    states.push(rt.checkpoint());
    ticks.push(rt.step(ms(40)).unwrap());
    states.push(rt.checkpoint());

    for (i, out) in ticks.iter().enumerate() {
        let reports_something = !out.operations.is_empty()
            || !out.new_entries.is_empty()
            || !out.new_threads.is_empty()
            || out
                .events
                .iter()
                .any(|ev| ev.durability != DurabilityClass::Diagnostic)
            || out
                .command_outcomes
                .iter()
                .any(|o| matches!(o, CommandOutcome::Admitted { .. }));
        assert_eq!(out.state_changed, reports_something, "{out:?}");

        let (before, after) = (&states[i], &states[i + 1]);
        let mut before_at_after_time = before.clone();
        before_at_after_time.last_logical_time = after.last_logical_time;
        assert_eq!(
            out.state_changed,
            before_at_after_time != *after,
            "tick {i}: `state_changed` must mirror whether the checkpoint moved"
        );
        let durable_events = out
            .events
            .iter()
            .filter(|ev| ev.durability != DurabilityClass::Diagnostic)
            .count();
        assert!(
            durable_events == 0 || out.state_changed,
            "tick {i} reported {} non-Diagnostic event(s) on a no-op tick",
            durable_events
        );
    }
    // Both directions are really exercised: three state-changing ticks that each carry a
    // Durable event, and one no-op tick.
    assert!(ticks[..3].iter().all(|out| {
        out.state_changed
            && out
                .events
                .iter()
                .any(|ev| ev.durability == DurabilityClass::Durable)
    }));
    assert_eq!(ticks.iter().filter(|out| !out.state_changed).count(), 1);

    let kinds: Vec<&str> = ticks
        .iter()
        .flat_map(|out| out.events.iter())
        .filter(|ev| ev.durability != DurabilityClass::Diagnostic)
        .map(|ev| match &ev.payload {
            RuntimeEventPayload::MessageAppended { .. } => "message_appended",
            RuntimeEventPayload::RunStarted { .. } => "run_started",
            RuntimeEventPayload::RunSettled { .. } => "run_settled",
            RuntimeEventPayload::SystemPromptUpdated { .. } => "system_prompt_updated",
            RuntimeEventPayload::StepStarted => "step_started",
            other => panic!("unexpected event {other:?}"),
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            "message_appended",
            "run_started",
            "step_started",
            "message_appended",
            "run_settled",
            "system_prompt_updated",
        ]
    );
    let entries: Vec<(String, u64)> = ticks
        .iter()
        .flat_map(|out| out.new_entries.iter())
        .map(|d| (d.thread_id.as_str().to_string(), d.entry.entry_id.0))
        .collect();
    assert_eq!(
        entries,
        vec![
            ("root".to_string(), 1),
            ("root".to_string(), 2),
            ("root".to_string(), 3)
        ]
    );
    assert!(matches!(
        ticks[2].new_entries[0].entry.kind,
        TranscriptEntryKind::SystemPrompt { .. }
    ));
    assert_eq!(rt.inspect_thread(&root).unwrap().entry_count, 3);
}
