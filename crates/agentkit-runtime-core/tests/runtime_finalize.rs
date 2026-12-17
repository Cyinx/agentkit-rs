use agentkit_runtime_core::{
    AttachThreadSpec, CommandId, CommandOutcome, DurabilityClass, EntryId, LogicalTime,
    MessageRole, Operation, PromptCommand, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, SessionId, SideEffectStatus, StepMode, ThreadId, ThreadStatus,
};

#[test]
fn finalize_admits_idle_prompt_as_started_and_aborted_in_one_step() {
    let config = RuntimeConfig::new(SessionId::new("session-finalize"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    let command_id = CommandId::new("same-prompt");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            command_id.clone(),
            root.clone(),
            "only once",
        )))
        .expect("ingest prompt");

    let now = LogicalTime::from_millis(110);
    let output = runtime
        .step_with_mode(
            now,
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize step");

    assert!(
        output.command_outcomes.iter().any(|outcome| matches!(
            outcome,
            CommandOutcome::Admitted { command_id: id, thread_id }
                if id == &command_id && thread_id == &root
        )),
        "prompt must be admitted: {:?}",
        output.command_outcomes
    );
    assert!(
        output.operations.is_empty(),
        "finalize must not emit new external work: {:?}",
        output.operations
    );
    assert!(output.state_changed);
    assert_eq!(output.new_entries.len(), 1);
    let entry = &output.new_entries[0].entry;
    assert!(matches!(
        &entry.kind,
        agentkit_runtime_core::TranscriptEntryKind::Message { message }
            if message.role == MessageRole::User
    ));

    let events: Vec<_> = output
        .events
        .iter()
        .filter(|event| {
            event.command_id.as_ref() == Some(&command_id)
                && event.durability == DurabilityClass::Durable
        })
        .collect();
    let payloads: Vec<_> = events
        .iter()
        .map(|event| (&event.payload, event.run_id, event.step_id))
        .collect();
    assert_eq!(
        payloads.len(),
        3,
        "expected message, started, settled: {payloads:?}"
    );
    assert!(matches!(
        payloads[0].0,
        RuntimeEventPayload::MessageAppended { entry_id, role }
            if *entry_id == entry.entry_id && *role == MessageRole::User
    ));
    let run_id = payloads[1].1.expect("RunStarted carries RunId");
    let step_id = payloads[1].2.expect("RunStarted carries StepId");
    assert!(matches!(
        payloads[1].0,
        RuntimeEventPayload::RunStarted { prompt_entry_id }
            if *prompt_entry_id == entry.entry_id
    ));
    assert_eq!(payloads[2].1, Some(run_id));
    assert_eq!(payloads[2].2, Some(step_id));
    assert!(matches!(
        payloads[2].0,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some(reason),
                side_effect_status: SideEffectStatus::None,
            }
        } if reason == "daemon shutdown"
    ));

    let view = runtime.inspect_thread(&root).expect("view");
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.active_run_id, None);
    assert_eq!(
        view.last_run_outcome,
        Some(RunOutcome::Aborted {
            reason: Some("daemon shutdown".to_string()),
            side_effect_status: SideEffectStatus::None,
        })
    );
}

fn tool_call_response() -> agentkit_runtime_core::ModelResponse {
    use agentkit_runtime_core::{
        CanonicalMessage, ContentBlock, ModelResponse, ToolCall, ToolCallId,
    };
    let call = ToolCall {
        call_id: ToolCallId::new("call-1"),
        name: "danger".to_string(),
        arguments: serde_json::json!({}),
        extra: Default::default(),
    };
    let mut message = CanonicalMessage::text(MessageRole::Assistant, "calling a tool");
    message.content.push(ContentBlock::ToolUse {
        call_id: call.call_id.clone(),
        name: call.name.clone(),
        arguments: call.arguments.clone(),
        extra: Default::default(),
    });
    ModelResponse {
        message,
        tool_calls: vec![call],
        stop_reason: None,
        usage: None,
        provider_metadata: Default::default(),
        extra: Default::default(),
    }
}

#[test]
fn finalize_keeps_natural_completion_and_does_not_start_authorization_or_tools() {
    // A model answer that arrived before shutdown still completes naturally.
    let config = RuntimeConfig::new(SessionId::new("session-finalize-complete"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    let command_id = CommandId::new("prompt-1");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            command_id.clone(),
            root.clone(),
            "answer me",
        )))
        .expect("ingest");
    let first = runtime
        .step_with_mode(LogicalTime::from_millis(100), StepMode::Normal)
        .expect("normal step");
    let run_model = first
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(model) => Some(model.clone()),
            _ => None,
        })
        .expect("RunModel");
    runtime
        .ingest_result(agentkit_runtime_core::OperationResult::model_ok(
            run_model.runtime_incarnation,
            run_model.operation_id,
            run_model.thread_id.clone(),
            run_model.run_id,
            run_model.step_id,
            run_model.attempt,
            false,
            agentkit_runtime_core::ModelResponse::from_message(
                agentkit_runtime_core::CanonicalMessage::text(MessageRole::Assistant, "done"),
            ),
        ))
        .expect("ingest model result");
    let settled = runtime
        .step_with_mode(
            LogicalTime::from_millis(110),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(settled.operations.is_empty());
    assert!(settled.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Settled { .. }
        }
    )));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().last_run_outcome,
        Some(RunOutcome::Settled {
            final_entry_id: Some(EntryId(2))
        })
    );

    // Tool calls returned by the model before shutdown must not authorize or start tools.
    let config = RuntimeConfig::new(SessionId::new("session-finalize-tools")).with_tool(
        agentkit_runtime_core::ToolSpec {
            name: "danger".to_string(),
            read_only: false,
            sequential: false,
            interrupts_run: false,
            schema_version: None,
            metadata: Default::default(),
        },
    );
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    let command_id = CommandId::new("same-prompt");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            command_id.clone(),
            root.clone(),
            "call a tool",
        )))
        .expect("ingest");
    let first = runtime.step(LogicalTime::from_millis(100)).expect("step");
    let run_model = first
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(model) => Some(model.clone()),
            _ => None,
        })
        .expect("RunModel");
    runtime
        .ingest_result(agentkit_runtime_core::OperationResult::model_ok(
            run_model.runtime_incarnation,
            run_model.operation_id,
            run_model.thread_id.clone(),
            run_model.run_id,
            run_model.step_id,
            run_model.attempt,
            false,
            tool_call_response(),
        ))
        .expect("ingest model result");
    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(110),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized
            .operations
            .iter()
            .all(|op| matches!(op, Operation::Cancel(_))),
        "no authorization/tool/model work may start: {:?}",
        finalized.operations
    );
    assert!(finalized.operations.is_empty());
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some(reason),
                ..
            }
        } if reason == "daemon shutdown"
    )));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
}
