use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CheckpointId, CommandId, ContentBlock,
    CoreError, DurabilityClass, EntryId, IgnoredResultReason, LogicalTime, MessageRole,
    ModelFailureKind, ModelResponse, ModelRetryPolicy, Operation, OperationError, OperationId,
    OperationKind, OperationResult, OperationResultPayload, PersistenceMode, PromptCommand,
    RestorePolicy, RunId, RunOutcome, RunPhase, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, RuntimeIncarnation, SessionId, SetSystemPromptCommand, SideEffectStatus,
    StepId, SystemPrompt, ThreadId, ThreadStatus, ToolOperationResult,
};

fn make_text_message(role: MessageRole, text: &str) -> CanonicalMessage {
    CanonicalMessage::text(role, text)
}

#[test]
fn prompt_to_run_model_to_settled_with_deterministic_ids_and_durable_events() {
    let config = RuntimeConfig::new(SessionId::new("session-1"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("create runtime");

    let root_id = ThreadId::new("root");
    let attached = runtime
        .attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach root thread");
    assert_eq!(attached.status, ThreadStatus::Idle);
    assert_eq!(attached.leaf_id, None);

    // CommandId is strictly correlation metadata; monotonic IDs must start deterministically at 1.
    let cmd_id = CommandId::new("client-corr-xyz-999");
    let ack = runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd_id.clone(),
            root_id.clone(),
            "hello agent",
        )))
        .expect("ingest prompt");
    assert_eq!(ack.command_id, cmd_id);
    assert_eq!(ack.thread_id, root_id);

    // ingest_command must only buffer — state must NOT advance before step().
    let before_step = runtime.inspect_thread(&root_id).expect("inspect root");
    assert_eq!(before_step.status, ThreadStatus::Idle);
    assert_eq!(before_step.entry_count, 0);

    // Step 1: admits Prompt -> appends user entry (EntryId(1)) -> emits RunModel (Op 1, Run 1, Step 1, attempt 1).
    let step1 = runtime.step(LogicalTime::from_millis(100)).expect("step 1");
    assert_eq!(step1.operations.len(), 1);

    let run_model_op = match &step1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel operation, got {other:?}"),
    };
    assert_eq!(run_model_op.runtime_incarnation, RuntimeIncarnation(1));
    assert_eq!(run_model_op.operation_id, OperationId(1));
    assert_eq!(run_model_op.thread_id, root_id);
    assert_eq!(run_model_op.run_id, RunId(1));
    assert_eq!(run_model_op.step_id, StepId(1));
    assert_eq!(run_model_op.attempt, 1);
    assert_eq!(run_model_op.messages.len(), 1);
    assert_eq!(run_model_op.messages[0].role, MessageRole::User);
    assert_eq!(
        run_model_op.messages[0].content,
        vec![ContentBlock::text("hello agent")]
    );

    // Durable RunStarted event carries caller's CommandId for correlation.
    assert!(step1.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&cmd_id)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunStarted {
                    prompt_entry_id: EntryId(1)
                }
            )
    }));

    let during_run = runtime.inspect_thread(&root_id).expect("inspect running");
    assert_eq!(during_run.status, ThreadStatus::Running);
    assert_eq!(during_run.active_run_id, Some(RunId(1)));
    assert_eq!(during_run.leaf_id, Some(EntryId(1)));

    // Step 2: deliver authoritative ModelResponse via OperationResult.
    let model_result = OperationResult::model_ok(
        run_model_op.runtime_incarnation,
        run_model_op.operation_id,
        run_model_op.thread_id.clone(),
        run_model_op.run_id,
        run_model_op.step_id,
        run_model_op.attempt,
        true,
        ModelResponse::from_message(make_text_message(MessageRole::Assistant, "hi human")),
    );
    runtime
        .ingest_result(model_result)
        .expect("ingest model result");

    // Again, ingest_result must not advance state before step().
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().status,
        ThreadStatus::Running
    );

    let step2 = runtime.step(LogicalTime::from_millis(120)).expect("step 2");
    assert!(step2.operations.is_empty());
    assert_eq!(step2.next_wakeup, None);

    // Durable MessageAppended + RunSettled(Settled) events with correlation CommandId.
    assert!(step2.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && matches!(
                ev.payload,
                RuntimeEventPayload::MessageAppended {
                    entry_id: EntryId(2),
                    role: MessageRole::Assistant
                }
            )
    }));
    assert!(step2.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&cmd_id)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled {
                        final_entry_id: Some(EntryId(2))
                    }
                }
            )
    }));

    let settled_view = runtime.inspect_thread(&root_id).expect("inspect settled");
    assert_eq!(settled_view.status, ThreadStatus::Idle);
    assert_eq!(settled_view.active_run_id, None);
    assert_eq!(settled_view.leaf_id, Some(EntryId(2)));
    assert_eq!(settled_view.entry_count, 2);

    // Second prompt increments RunId, StepId, OperationId, EntryId deterministically.
    let cmd2 = CommandId::new("different-corr-id");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            cmd2,
            root_id.clone(),
            "second question",
        )))
        .expect("ingest second prompt");
    let step3 = runtime.step(LogicalTime::from_millis(130)).expect("step 3");
    let op2 = match &step3.operations[0] {
        Operation::RunModel(op) => op,
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert_eq!(op2.operation_id, OperationId(2));
    assert_eq!(op2.run_id, RunId(2));
    assert_eq!(op2.step_id, StepId(2));
    assert_eq!(op2.messages.len(), 3);
}

#[test]
fn versioned_system_prompt_from_config_and_command_pins_at_top_and_exposes_readonly_projections() {
    let mut config = RuntimeConfig::new(SessionId::new("session-sys"));
    config.default_system_prompt = Some(SystemPrompt::new("default system instructions"));

    let mut runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("create runtime");
    let root_id = ThreadId::new("root");
    let view0 = runtime
        .attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach root");

    let sp0 = view0
        .system_prompt
        .as_ref()
        .expect("inherited default system prompt");
    assert_eq!(sp0.version, 1);
    assert_eq!(sp0.content, "default system instructions");
    assert_eq!(sp0.content_hash.len(), 64);

    // Update SystemPrompt via pure-data RuntimeCommand::SetSystemPrompt before Prompt.
    let sp_cmd_id = CommandId::new("cmd-sp-update");
    runtime
        .ingest_command(RuntimeCommand::SetSystemPrompt(
            SetSystemPromptCommand::new(
                sp_cmd_id.clone(),
                root_id.clone(),
                "updated coding guidelines v2",
            ),
        ))
        .expect("ingest set_system_prompt");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-prompt-1"),
            root_id.clone(),
            "fix the bug",
        )))
        .expect("ingest prompt");

    let step = runtime.step(LogicalTime::from_millis(10)).expect("step");

    // Durable SystemPromptUpdated event emitted with version 2 and fresh SHA-256 hash.
    let updated_hash = step
        .events
        .iter()
        .find_map(|ev| match &ev.payload {
            RuntimeEventPayload::SystemPromptUpdated {
                version,
                content_hash,
                ..
            } if ev.durability == DurabilityClass::Durable
                && ev.command_id.as_ref() == Some(&sp_cmd_id) =>
            {
                assert_eq!(*version, 2);
                Some(content_hash.clone())
            }
            _ => None,
        })
        .expect("expected SystemPromptUpdated event");
    assert_ne!(updated_hash, sp0.content_hash);

    // RunModel request projection pins the latest versioned SystemPrompt at index 0.
    let run_model = match &step.operations[0] {
        Operation::RunModel(op) => op,
        other => panic!("expected RunModel, got {other:?}"),
    };
    let projected_sp = run_model
        .system_prompt
        .as_ref()
        .expect("pinned system_prompt");
    assert_eq!(projected_sp.version, 2);
    assert_eq!(projected_sp.content, "updated coding guidelines v2");
    assert_eq!(projected_sp.content_hash, updated_hash);

    assert_eq!(run_model.messages.len(), 2);
    assert_eq!(run_model.messages[0].role, MessageRole::System);
    assert_eq!(
        run_model.messages[0].content,
        vec![ContentBlock::text("updated coding guidelines v2")]
    );
    assert_eq!(run_model.messages[1].role, MessageRole::User);
    assert_eq!(
        run_model.messages[1].content,
        vec![ContentBlock::text("fix the bug")]
    );

    // Read-only projections (single thread + graph view) return immutable owned values.
    let thread_view = runtime.inspect_thread(&root_id).expect("inspect thread");
    assert_eq!(
        thread_view.system_prompt.as_ref().map(|s| s.version),
        Some(2)
    );
    let graph_view = runtime.inspect_graph();
    assert_eq!(graph_view.session_id, SessionId::new("session-sys"));
    assert_eq!(graph_view.runtime_incarnation, RuntimeIncarnation(1));
    assert_eq!(graph_view.last_logical_time, LogicalTime::from_millis(10));
    assert_eq!(graph_view.threads.len(), 1);
    assert_eq!(graph_view.threads[0].thread_id, root_id);
    assert_eq!(graph_view.threads[0].status, ThreadStatus::Running);
    assert_eq!(graph_view.threads[0].system_prompt_version, Some(2));
    assert_eq!(graph_view.active_main_runs, 1);
}

#[test]
fn system_prompt_content_hash_matches_nist_fips_180_4_vectors() {
    // Independent known-good FIPS 180-4 SHA-256 test vectors (never recomputed by test code).
    let empty = SystemPrompt::new("");
    assert_eq!(
        empty.content_hash,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let abc = SystemPrompt::new("abc");
    assert_eq!(
        abc.content_hash,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn non_monotonic_logical_time_returns_error_with_zero_state_mutation() {
    let config = RuntimeConfig::new(SessionId::new("session-time"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(500)).expect("create runtime");
    let root_id = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

    // Ingest a prompt, then attempt to step backward in time.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-1"),
            root_id.clone(),
            "do work",
        )))
        .expect("ingest");

    let snap_before = runtime.snapshot();
    let thread_before = runtime.inspect_thread(&root_id).unwrap();
    let graph_before = runtime.inspect_graph();

    let err = runtime
        .step(LogicalTime::from_millis(499))
        .expect_err("backward logical time must fail");
    assert_eq!(
        err,
        CoreError::NonMonotonicTime {
            previous: LogicalTime::from_millis(500),
            provided: LogicalTime::from_millis(499),
        }
    );
    assert_eq!(err.code(), "non_monotonic_time");
    assert_eq!(err.side_effect_status(), SideEffectStatus::None);

    // Zero state mutation verified across snapshot and projections.
    assert_eq!(runtime.snapshot(), snap_before);
    assert_eq!(runtime.inspect_thread(&root_id).unwrap(), thread_before);
    assert_eq!(runtime.inspect_graph(), graph_before);

    // Equal logical time (500 == 500) is monotonic and processes the intact buffered command.
    let ok_step = runtime
        .step(LogicalTime::from_millis(500))
        .expect("equal logical time succeeds");
    assert_eq!(ok_step.operations.len(), 1);
    assert!(matches!(ok_step.operations[0], Operation::RunModel(_)));
}

#[test]
fn deadline_boundary_before_equal_after_on_model_timeout_and_retry_backoff() {
    let mut config = RuntimeConfig::new(SessionId::new("session-deadlines"));
    config.model_timeout_ms = Some(100);
    config.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(250)
        .with_max_backoff_ms(1_000)
        .with_backoff_multiplier(2);

    let mut runtime = Runtime::new(config, LogicalTime::from_millis(1_000)).expect("create");
    let root_id = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

    // 1. Model timeout boundary: start at 1000 -> deadline 1100.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-timeout-eq"),
            root_id.clone(),
            "slow prompt",
        )))
        .expect("ingest");
    let s1 = runtime.step(LogicalTime::from_millis(1_000)).expect("s1");
    assert_eq!(s1.next_wakeup, Some(LogicalTime::from_millis(1_100)));
    let op1_id = s1.operations[0].operation_id();

    // Before deadline (1099 < 1100): NOT expired.
    let before = runtime
        .step(LogicalTime::from_millis(1_099))
        .expect("before");
    assert!(before.operations.is_empty());
    assert!(before.events.is_empty());
    assert_eq!(before.next_wakeup, Some(LogicalTime::from_millis(1_100)));
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().status,
        ThreadStatus::Running
    );

    // Equal deadline (1100 == 1100): EXPIRED -> Cancel emitted + RunSettled(Failed(Timeout)).
    let equal = runtime
        .step(LogicalTime::from_millis(1_100))
        .expect("equal");
    assert!(equal.operations.iter().any(|op| {
        matches!(
            op,
            Operation::Cancel(c)
                if c.target_operation_id == op1_id
                    && c.target_operation_kind == OperationKind::RunModel
        )
    }));
    assert!(equal.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
    }));
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().status,
        ThreadStatus::Errored
    );

    // 2. After deadline (2150 > 2100): also expires deterministically.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-timeout-after"),
            root_id.clone(),
            "slow prompt 2",
        )))
        .expect("ingest from errored");
    let s2 = runtime.step(LogicalTime::from_millis(2_000)).expect("s2");
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(2_100)));

    let after = runtime
        .step(LogicalTime::from_millis(2_150))
        .expect("after");
    assert!(
        after
            .operations
            .iter()
            .any(|op| matches!(op, Operation::Cancel(_)))
    );
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().status,
        ThreadStatus::Errored
    );

    // 3. Retry backoff deadline boundary: fail at 3000 -> retry_at = 3250.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-retry-boundary"),
            root_id.clone(),
            "flaky prompt",
        )))
        .expect("ingest");
    let s3 = runtime.step(LogicalTime::from_millis(3_000)).expect("s3");
    let op3 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    runtime
        .ingest_result(OperationResult::model_err(
            op3.runtime_incarnation,
            op3.operation_id,
            op3.thread_id.clone(),
            op3.run_id,
            op3.step_id,
            op3.attempt,
            false,
            OperationError::model(ModelFailureKind::Transient, "503 unavailable"),
        ))
        .expect("ingest transient error");
    let s_retry_wait = runtime
        .step(LogicalTime::from_millis(3_000))
        .expect("schedule retry");
    assert!(s_retry_wait.operations.is_empty());
    assert_eq!(
        s_retry_wait.next_wakeup,
        Some(LogicalTime::from_millis(3_250))
    );
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().run_phase,
        Some(RunPhase::RetryWait)
    );

    // Before retry_at (3249 < 3250): still waiting.
    let retry_before = runtime
        .step(LogicalTime::from_millis(3_249))
        .expect("retry before");
    assert!(retry_before.operations.is_empty());
    assert_eq!(
        retry_before.next_wakeup,
        Some(LogicalTime::from_millis(3_250))
    );

    // Equal retry_at (3250 == 3250): dispatches attempt 2 with fresh OperationId!
    let retry_equal = runtime
        .step(LogicalTime::from_millis(3_250))
        .expect("retry equal");
    assert_eq!(retry_equal.operations.len(), 1);
    let op_retry = match &retry_equal.operations[0] {
        Operation::RunModel(op) => op,
        other => panic!("expected RunModel retry, got {other:?}"),
    };
    assert_ne!(op_retry.operation_id, op3.operation_id);
    assert_eq!(op_retry.run_id, op3.run_id);
    assert_eq!(op_retry.step_id, op3.step_id);
    assert_eq!(op_retry.attempt, 2);
}

#[test]
fn operation_result_protocol_errors_return_core_error_while_async_races_are_idempotently_ignored() {
    let config = RuntimeConfig::new(SessionId::new("session-proto"));
    let mut runtime =
        Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("create runtime");
    let root_id = ThreadId::new("root");
    let other_id = ThreadId::new("other");
    runtime
        .attach_thread(AttachThreadSpec::new(
            root_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach root");
    runtime
        .attach_thread(AttachThreadSpec::new(
            other_id.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach other");

    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("c1"),
            root_id.clone(),
            "hello",
        )))
        .expect("ingest");
    let s1 = runtime.step(LogicalTime::from_millis(10)).expect("step");
    let op = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // 1. Unknown OperationId -> CoreError::UnknownOperationId
    let unknown_err = runtime
        .ingest_result(OperationResult::model_ok(
            op.runtime_incarnation,
            OperationId(999),
            op.thread_id.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            false,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "bogus")),
        ))
        .expect_err("unknown op must fail");
    assert_eq!(unknown_err.code(), "unknown_operation_id");

    // 2. Wrong OperationKind -> CoreError::WrongOperationKind
    let wrong_kind_err = runtime
        .ingest_result(OperationResult {
            runtime_incarnation: op.runtime_incarnation,
            operation_id: op.operation_id,
            operation_kind: OperationKind::RunTool,
            thread_id: op.thread_id.clone(),
            run_id: Some(op.run_id),
            step_id: Some(op.step_id),
            call_id: None,
            attempt: Some(op.attempt),
            payload: OperationResultPayload::RunTool(ToolOperationResult {
                outcome: Ok(serde_json::json!({"ok": true})),
            }),
        })
        .expect_err("wrong_kind must fail");
    assert_eq!(wrong_kind_err.code(), "wrong_kind");

    // 3. Mismatched ThreadId -> CoreError::MismatchedThreadId
    let bad_thread_err = runtime
        .ingest_result(OperationResult::model_ok(
            op.runtime_incarnation,
            op.operation_id,
            other_id.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            false,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "wrong thread")),
        ))
        .expect_err("mismatched thread must fail");
    assert_eq!(bad_thread_err.code(), "mismatched_thread_id");

    // 4. Mismatched RunId -> CoreError::MismatchedRunId
    let bad_run_err = runtime
        .ingest_result(OperationResult::model_ok(
            op.runtime_incarnation,
            op.operation_id,
            op.thread_id.clone(),
            RunId(42),
            op.step_id,
            op.attempt,
            false,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "wrong run")),
        ))
        .expect_err("mismatched run must fail");
    assert_eq!(bad_run_err.code(), "mismatched_run_id");

    // 5. Future RuntimeIncarnation -> CoreError::FutureRuntimeIncarnation
    let future_inc_err = runtime
        .ingest_result(OperationResult::model_ok(
            RuntimeIncarnation(9),
            op.operation_id,
            op.thread_id.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            false,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "future")),
        ))
        .expect_err("future incarnation must fail");
    assert_eq!(future_inc_err.code(), "future_runtime_incarnation");

    // Valid completion succeeds and writes 1 assistant entry (total 2 entries).
    let valid_res = OperationResult::model_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.run_id,
        op.step_id,
        op.attempt,
        false,
        ModelResponse::from_message(make_text_message(MessageRole::Assistant, "real answer")),
    );
    runtime.ingest_result(valid_res.clone()).expect("valid");
    let s2 = runtime.step(LogicalTime::from_millis(20)).expect("s2");
    assert!(
        s2.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::RunSettled { .. }))
    );
    assert_eq!(runtime.inspect_thread(&root_id).unwrap().entry_count, 2);

    // 6. Duplicate async race -> Ok(()) + Diagnostic event + ZERO transcript write.
    runtime
        .ingest_result(valid_res)
        .expect("duplicate is async race");
    let s_dup = runtime.step(LogicalTime::from_millis(25)).expect("s_dup");
    assert!(s_dup.operations.is_empty());
    assert!(s_dup.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: IgnoredResultReason::Duplicate,
                    ..
                }
            )
    }));
    assert_eq!(runtime.inspect_thread(&root_id).unwrap().entry_count, 2);

    // 7. Late async race (Abort before late result arrives) -> Diagnostic event + ZERO transcript write.
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("c2"),
            root_id.clone(),
            "will abort",
        )))
        .expect("ingest c2");
    let s3 = runtime.step(LogicalTime::from_millis(30)).expect("s3");
    let op2 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    runtime
        .ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("abort-1"),
            thread_id: root_id.clone(),
            reason: Some("user cancelled".to_string()),
        }))
        .expect("ingest abort");
    let s_abort = runtime.step(LogicalTime::from_millis(35)).expect("abort");
    assert!(
        s_abort
            .operations
            .iter()
            .any(|o| matches!(o, Operation::Cancel(_)))
    );
    let count_after_abort = runtime.inspect_thread(&root_id).unwrap().entry_count;

    runtime
        .ingest_result(OperationResult::model_ok(
            op2.runtime_incarnation,
            op2.operation_id,
            op2.thread_id.clone(),
            op2.run_id,
            op2.step_id,
            op2.attempt,
            true,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "late ghost")),
        ))
        .expect("late result accepted as race");
    let s_late = runtime.step(LogicalTime::from_millis(40)).expect("s_late");
    assert!(s_late.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    reason: IgnoredResultReason::Late,
                    ..
                }
            )
    }));
    assert_eq!(
        runtime.inspect_thread(&root_id).unwrap().entry_count,
        count_after_abort
    );

    // 8. Stale RuntimeIncarnation (after restore bumps 1 -> 2) -> Diagnostic event + ZERO transcript write.
    let snap = runtime.snapshot();
    let mut transcripts = BTreeMap::new();
    transcripts.insert(
        root_id.clone(),
        runtime.inspect_thread(&root_id).unwrap().transcript,
    );
    let (mut restored, _) = Runtime::restore(
        config,
        snap,
        transcripts,
        LogicalTime::from_millis(50),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore");
    assert_eq!(
        restored.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(2)
    );

    restored
        .ingest_result(OperationResult::model_ok(
            RuntimeIncarnation(1),
            op2.operation_id,
            root_id.clone(),
            op2.run_id,
            op2.step_id,
            op2.attempt,
            false,
            ModelResponse::from_message(make_text_message(MessageRole::Assistant, "old life")),
        ))
        .expect("stale incarnation accepted as race");
    let s_stale = restored
        .step(LogicalTime::from_millis(55))
        .expect("s_stale");
    assert!(s_stale.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    result_incarnation: RuntimeIncarnation(1),
                    reason: IgnoredResultReason::StaleIncarnation,
                    ..
                }
            )
    }));
    assert_eq!(
        restored.inspect_thread(&root_id).unwrap().entry_count,
        count_after_abort
    );
}

#[test]
fn model_failure_retry_backoff_exhaustion_and_partial_output_forbids_retry_for_all_kinds() {
    // Part A: Retryable RateLimited respects retry_after_ms, succeeds on retry attempt 2.
    let mut config = RuntimeConfig::new(SessionId::new("session-retry"));
    config.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(500)
        .with_max_backoff_ms(5_000)
        .with_backoff_multiplier(2);
    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
    let tid = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        tid.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        tid.clone(),
        "retry me",
    )))
    .expect("ingest");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let op1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_err(
        op1.runtime_incarnation,
        op1.operation_id,
        tid.clone(),
        op1.run_id,
        op1.step_id,
        1,
        false,
        OperationError::model(ModelFailureKind::RateLimited, "429").with_retry_after_ms(1_200),
    ))
    .expect("ingest 429");
    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(1_310)));
    assert!(s2.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::ModelRetryScheduled {
                failed_attempt: 1,
                next_attempt: 2,
                failure_kind: ModelFailureKind::RateLimited,
                ..
            }
        )
    }));

    // Fire wakeup at 1310 -> attempt 2 dispatched, succeeds -> settled cleanly!
    let s3 = rt.step(LogicalTime::from_millis(1_310)).expect("s3");
    let op2 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel attempt 2, got {other:?}"),
    };
    assert_eq!(op2.attempt, 2);
    rt.ingest_result(OperationResult::model_ok(
        op2.runtime_incarnation,
        op2.operation_id,
        tid.clone(),
        op2.run_id,
        op2.step_id,
        2,
        false,
        ModelResponse::from_message(make_text_message(MessageRole::Assistant, "recovered")),
    ))
    .expect("ingest ok");
    let s4 = rt.step(LogicalTime::from_millis(1_350)).expect("s4");
    assert!(s4.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Settled { .. }
            }
        )
    }));
    assert_eq!(rt.inspect_thread(&tid).unwrap().status, ThreadStatus::Idle);

    // Part B: Non-retryable kinds NEVER retry even when emitted_partial_output == false.
    let non_retryable = [
        ModelFailureKind::ContextOverflow,
        ModelFailureKind::Authentication,
        ModelFailureKind::InvalidRequest,
        ModelFailureKind::ContentPolicy,
        ModelFailureKind::WorkerPanic,
        ModelFailureKind::Fatal,
    ];
    let mut now = 2_000u64;
    for kind in non_retryable {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("nr-{kind:?}")),
            tid.clone(),
            "prompt",
        )))
        .expect("ingest from idle or errored");
        let dispatch = rt.step(LogicalTime::from_millis(now)).expect("dispatch");
        let op = match &dispatch.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        now += 10;
        rt.ingest_result(OperationResult::model_err(
            op.runtime_incarnation,
            op.operation_id,
            tid.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            false,
            OperationError::model(kind, "terminal error"),
        ))
        .expect("ingest err");
        let failed = rt.step(LogicalTime::from_millis(now)).expect("failed");
        assert_eq!(
            failed.next_wakeup, None,
            "non-retryable {kind:?} must not schedule retry"
        );
        assert!(failed.events.iter().any(|ev| {
            matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
        }));
        assert_eq!(
            rt.inspect_thread(&tid).unwrap().status,
            ThreadStatus::Errored
        );
        now += 10;
    }

    // Part C: emitted_partial_output == true FORBIDS auto-retry for EVERY ModelFailureKind,
    // including normally retryable RateLimited / Transient / Timeout!
    let all_kinds = [
        ModelFailureKind::RateLimited,
        ModelFailureKind::Transient,
        ModelFailureKind::Timeout,
        ModelFailureKind::ContextOverflow,
        ModelFailureKind::Authentication,
        ModelFailureKind::InvalidRequest,
        ModelFailureKind::ContentPolicy,
        ModelFailureKind::WorkerPanic,
        ModelFailureKind::Fatal,
    ];
    for kind in all_kinds {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("partial-{kind:?}")),
            tid.clone(),
            "streaming prompt",
        )))
        .expect("ingest");
        let dispatch = rt.step(LogicalTime::from_millis(now)).expect("dispatch");
        let op = match &dispatch.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        now += 10;
        rt.ingest_result(OperationResult::model_err(
            op.runtime_incarnation,
            op.operation_id,
            tid.clone(),
            op.run_id,
            op.step_id,
            op.attempt,
            true, // partial output already emitted downstream!
            OperationError::model(kind, "failed mid-stream"),
        ))
        .expect("ingest partial err");
        let out = rt.step(LogicalTime::from_millis(now)).expect("step");
        assert!(
            out.operations.is_empty(),
            "emitted_partial_output=true must forbid retry for {kind:?}"
        );
        assert_eq!(
            out.next_wakeup, None,
            "emitted_partial_output=true must not schedule wakeup for {kind:?}"
        );
        assert!(
            !out.events
                .iter()
                .any(|e| matches!(e.payload, RuntimeEventPayload::ModelRetryScheduled { .. })),
            "must not emit ModelRetryScheduled for {kind:?} after partial output"
        );
        assert!(out.events.iter().any(|ev| {
            matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
        }));
        assert_eq!(
            rt.inspect_thread(&tid).unwrap().status,
            ThreadStatus::Errored
        );
        now += 10;
    }
}

#[test]
fn durable_thread_emits_commit_batch_and_advances_watermark_while_ephemeral_emits_none() {
    let config = RuntimeConfig::new(SessionId::new("session-persist"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("rt");
    let durable_id = ThreadId::new("durable-root");
    let eph_id = ThreadId::new("ephemeral-root");

    rt.attach_thread(AttachThreadSpec::new(
        durable_id.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach durable");
    rt.attach_thread(AttachThreadSpec::new(
        eph_id.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach ephemeral");

    // Prompt on ephemeral thread produces ZERO PersistCommitBatch.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("eph-1"),
        eph_id.clone(),
        "ephemeral prompt",
    )))
    .expect("ingest eph");
    let s_eph = rt.step(LogicalTime::from_millis(10)).expect("step eph");
    assert!(
        !s_eph
            .operations
            .iter()
            .any(|op| matches!(op, Operation::PersistCommitBatch(_)))
    );

    // Prompt on durable thread emits RunModel + PersistCommitBatch(CheckpointId(1)).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("dur-1"),
        durable_id.clone(),
        "durable prompt",
    )))
    .expect("ingest dur");
    let s_dur = rt.step(LogicalTime::from_millis(20)).expect("step dur");
    let persist_op = s_dur
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("expected PersistCommitBatch for Durable thread");
    assert_eq!(persist_op.batch.checkpoint_id, CheckpointId(1));
    assert_eq!(persist_op.batch.dirty_cuts.len(), 1);
    assert_eq!(persist_op.batch.dirty_cuts[0].thread_id, durable_id);
    assert_eq!(persist_op.batch.dirty_cuts[0].entries.len(), 1);

    // Acknowledge persist -> persisted_watermark advances to leaf_id.
    rt.ingest_result(OperationResult::persist_ok(
        persist_op.runtime_incarnation,
        persist_op.operation_id,
        persist_op.thread_id,
        persist_op.batch.checkpoint_id,
    ))
    .expect("ingest persist ok");
    let s_ack = rt.step(LogicalTime::from_millis(30)).expect("step ack");
    assert!(s_ack.operations.is_empty());
    let view = rt.inspect_thread(&durable_id).unwrap();
    assert_eq!(view.persisted_watermark, view.leaf_id);
}

#[test]
fn retry_exhaustion_settles_as_failed_with_exponential_backoff_and_allows_fresh_prompt() {
    let mut config = RuntimeConfig::new(SessionId::new("session-exhaust"));
    config.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(100)
        .with_max_backoff_ms(1_000)
        .with_backoff_multiplier(2);
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("rt");
    let tid = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        tid.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("exhaust-1"),
        tid.clone(),
        "fail three times",
    )))
    .expect("ingest");
    let s1 = rt.step(LogicalTime::from_millis(0)).expect("s1");
    let op1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert_eq!(op1.attempt, 1);

    // Attempt 1 fails -> retry_at = 0 + 100 = 100.
    rt.ingest_result(OperationResult::model_err(
        op1.runtime_incarnation,
        op1.operation_id,
        tid.clone(),
        op1.run_id,
        op1.step_id,
        1,
        false,
        OperationError::model(ModelFailureKind::Transient, "err 1"),
    ))
    .expect("err 1");
    let w1 = rt.step(LogicalTime::from_millis(0)).expect("w1");
    assert_eq!(w1.next_wakeup, Some(LogicalTime::from_millis(100)));

    // Attempt 2 dispatched at 100 -> fails -> retry_at = 100 + 200 = 300.
    let s2 = rt.step(LogicalTime::from_millis(100)).expect("s2");
    let op2 = match &s2.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel attempt 2, got {other:?}"),
    };
    assert_eq!(op2.attempt, 2);
    rt.ingest_result(OperationResult::model_err(
        op2.runtime_incarnation,
        op2.operation_id,
        tid.clone(),
        op2.run_id,
        op2.step_id,
        2,
        false,
        OperationError::model(ModelFailureKind::Transient, "err 2"),
    ))
    .expect("err 2");
    let w2 = rt.step(LogicalTime::from_millis(100)).expect("w2");
    assert_eq!(w2.next_wakeup, Some(LogicalTime::from_millis(300)));

    // Attempt 3 dispatched at 300 -> fails -> exhausted -> RunSettled(Failed) + Errored.
    let s3 = rt.step(LogicalTime::from_millis(300)).expect("s3");
    let op3 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel attempt 3, got {other:?}"),
    };
    assert_eq!(op3.attempt, 3);
    rt.ingest_result(OperationResult::model_err(
        op3.runtime_incarnation,
        op3.operation_id,
        tid.clone(),
        op3.run_id,
        op3.step_id,
        3,
        false,
        OperationError::model(ModelFailureKind::Transient, "err 3"),
    ))
    .expect("err 3");
    let final_step = rt.step(LogicalTime::from_millis(310)).expect("final");
    assert!(final_step.operations.is_empty());
    assert_eq!(final_step.next_wakeup, None);
    assert!(final_step.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&CommandId::new("exhaust-1"))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
    }));
    assert_eq!(
        rt.inspect_thread(&tid).unwrap().status,
        ThreadStatus::Errored
    );

    // Subsequent Prompt on Errored thread is admitted with fresh RunId(2).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("fresh-2"),
        tid.clone(),
        "try again",
    )))
    .expect("prompt after errored");
    let s4 = rt.step(LogicalTime::from_millis(320)).expect("s4");
    let op4 = match &s4.operations[0] {
        Operation::RunModel(op) => op,
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert_eq!(op4.run_id, RunId(2));
    assert_eq!(op4.attempt, 1);
}
