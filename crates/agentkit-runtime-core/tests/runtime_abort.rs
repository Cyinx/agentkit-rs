use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CommandId, CommandOutcome, DurabilityClass,
    EntryId, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation,
    OperationError, OperationKind, OperationResult, PromptCommand, RunId, RunOutcome, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId, SideEffectStatus, ThreadId,
    ThreadStatus,
};

#[test]
fn abort_immediately_unbinds_active_run_model_with_none_side_effects_and_admits_next_prompt() {
    let config = RuntimeConfig::new(SessionId::new("session-abort"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("create runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");

    let prompt1_cmd = CommandId::new("prompt-1");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            prompt1_cmd.clone(),
            root.clone(),
            "start long generation",
        )))
        .expect("ingest prompt 1");
    let s1 = runtime.step(LogicalTime::from_millis(100)).expect("step 1");
    let run_model_op = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .expect("expected RunModel");

    // The prompt entry travels in the step delta the caller commits.
    assert!(s1.state_changed);
    assert_eq!(
        s1.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: prompt1_cmd.clone(),
            thread_id: root.clone(),
        }]
    );
    assert_eq!(s1.new_entries.len(), 1);
    assert_eq!(s1.new_entries[0].thread_id, root);
    assert_eq!(s1.new_entries[0].entry.entry_id, EntryId(1));

    // Abort while RunModel is still in flight.
    runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-1"),
            thread_id: root.clone(),
            target: runtime.control_target(&root).expect("active run target"),
            reason: Some("user pressed stop".to_string()),
        }))
        .expect("ingest abort");
    let s2 = runtime.step(LogicalTime::from_millis(120)).expect("step 2");

    // Runtime must immediately emit Operation::Cancel targeting the active RunModel.
    assert!(s2.operations.iter().any(|op| {
        matches!(
            op,
            Operation::Cancel(c)
                if c.target_operation_id == run_model_op.operation_id
                    && c.target_operation_kind == OperationKind::RunModel
                    && c.thread_id == root
                    && c.reason.as_deref() == Some("user pressed stop")
        )
    }));

    // Runtime must immediately settle the Run as Aborted with SideEffectStatus::None.
    assert!(s2.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&prompt1_cmd)
            && ev.run_id == Some(run_model_op.run_id)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        reason,
                        side_effect_status: SideEffectStatus::None,
                    },
                    ..
                } if reason.as_deref() == Some("user pressed stop")
            )
    }));

    // The Abort is reported Admitted in the very step that performed it.
    assert_eq!(
        s2.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("abort-1"),
            thread_id: root.clone(),
        }]
    );

    // Thread is immediately Idle without waiting for hung worker!
    let after_abort = runtime.inspect_thread(&root).expect("inspect");
    assert_eq!(after_abort.status, ThreadStatus::Idle);
    assert_eq!(after_abort.active_run_id, None);
    assert_eq!(after_abort.entry_count, 1);

    // A new Prompt can be admitted immediately while the old RunModel worker is still hung.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("prompt-2"),
            root.clone(),
            "second prompt right after abort",
        )))
        .expect("ingest prompt 2 immediately");
    let s3 = runtime.step(LogicalTime::from_millis(130)).expect("step 3");
    let op2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .expect("expected second RunModel");
    assert_eq!(op2.run_id, RunId(2));
    assert_ne!(op2.operation_id, run_model_op.operation_id);

    // Late response from the hung first worker is idempotently ignored with zero transcript write.
    let count_before_late = runtime.inspect_thread(&root).unwrap().entry_count;
    runtime
        .ingest_result(OperationResult::model_ok(
            run_model_op.runtime_incarnation,
            run_model_op.operation_id,
            root.clone(),
            run_model_op.run_id,
            run_model_op.step_id,
            run_model_op.attempt,
            true,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "stale output from hung worker",
            )),
        ))
        .expect("late result accepted as async race");
    let s4 = runtime.step(LogicalTime::from_millis(140)).expect("step 4");
    // A tick whose only output is the Diagnostic ignore event is a pure no-op.
    assert!(!s4.state_changed);
    assert!(s4.command_outcomes.is_empty());
    assert!(s4.new_entries.is_empty());
    assert!(s4.operations.is_empty());
    assert!(s4.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    operation_id,
                    reason: IgnoredResultReason::Late,
                    ..
                } if operation_id == run_model_op.operation_id
            )
    }));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().entry_count,
        count_before_late
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().active_run_id,
        Some(RunId(2))
    );
}

#[test]
fn cancelled_model_operation_result_settles_as_aborted_without_retry() {
    let config = RuntimeConfig::new(SessionId::new("session-cancelled-op"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(10)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");

    let prompt_cmd = CommandId::new("prompt-cancel-op");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            prompt_cmd.clone(),
            root.clone(),
            "hello",
        )))
        .expect("ingest");
    let s1 = runtime.step(LogicalTime::from_millis(10)).expect("s1");
    let op = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    runtime
        .ingest_result(OperationResult::model_err(
            op.runtime_incarnation,
            op.operation_id,
            root.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            false,
            OperationError::cancelled("cancelled during host shutdown", SideEffectStatus::None),
        ))
        .expect("ingest cancelled result");
    let s2 = runtime.step(LogicalTime::from_millis(20)).expect("s2");

    assert!(s2.operations.is_empty());
    assert_eq!(s2.next_wakeup, None);
    assert!(s2.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&prompt_cmd)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        reason,
                        side_effect_status: SideEffectStatus::None,
                    },
                    ..
                } if reason.as_deref() == Some("cancelled during host shutdown")
            )
    }));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
}
