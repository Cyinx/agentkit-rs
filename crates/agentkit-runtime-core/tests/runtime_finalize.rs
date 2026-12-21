use agentkit_runtime_core::{
    ApprovalDecision, AttachThreadSpec, CanonicalMessage, CommandId, CommandOutcome,
    CompactCommand, CompactionPolicy, CompactionSummary, DurabilityClass, EntryId, LogicalTime,
    MessageRole, ModelResponse, Operation, OperationResult, PromptCommand, ResolveApprovalCommand,
    RunAbortOrigin, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    SessionId, SideEffectStatus, StepMode, ThreadId, ThreadStatus, ToolAuthorizationDecision,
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
        RuntimeEventPayload::RunStarted {
            prompt_entry_id,
            continued_from: None,
        }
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
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            ..
        } if reason == "daemon shutdown"
    ));

    let view = runtime.inspect_thread(&root).expect("view");
    assert_eq!(view.status, ThreadStatus::Idle);
    assert_eq!(view.active_run_id, None);
    let summary = &runtime.inspect_graph().threads[0];
    assert_eq!(summary.latest_run_id, Some(run_id));
    assert!(!summary.has_pending_work);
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
            outcome: RunOutcome::Settled { .. },
            abort_origin: None,
            ..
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
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            ..
        } if reason == "daemon shutdown"
    )));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
}

fn find_op(
    output: &agentkit_runtime_core::StepOutput,
    pred: impl Fn(&Operation) -> bool,
) -> &Operation {
    output
        .operations
        .iter()
        .find(|op| pred(op))
        .expect("expected operation")
}

#[test]
fn finalize_preserves_natural_input_required_and_pairs_the_interrupting_tool_once() {
    let config = RuntimeConfig::new(SessionId::new("session-finalize-input-required")).with_tool(
        agentkit_runtime_core::ToolSpec {
            name: "danger".to_string(),
            read_only: false,
            sequential: false,
            interrupts_run: true,
            schema_version: None,
            metadata: Default::default(),
        },
    );
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    let command_id = CommandId::new("ask");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            command_id.clone(),
            root.clone(),
            "ask me",
        )))
        .expect("ingest");
    let s1 = runtime.step(LogicalTime::from_millis(100)).expect("s1");
    let model = match find_op(&s1, |op| matches!(op, Operation::RunModel(_))) {
        Operation::RunModel(model) => model.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_call_response(),
        ))
        .expect("model");
    let s2 = runtime.step(LogicalTime::from_millis(110)).expect("s2");
    let auth = match find_op(&s2, |op| matches!(op, Operation::AuthorizeTool(_))) {
        Operation::AuthorizeTool(op) => op.clone(),
        _ => unreachable!(),
    };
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
        .expect("authorize");
    let s3 = runtime.step(LogicalTime::from_millis(120)).expect("s3");
    let run_tool = match find_op(&s3, |op| matches!(op, Operation::RunTool(_))) {
        Operation::RunTool(op) => op.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::tool_ok(
            run_tool.runtime_incarnation,
            run_tool.operation_id,
            root.clone(),
            run_tool.run_id,
            run_tool.step_id,
            run_tool.call_id.clone(),
            serde_json::json!({"asked": true}),
        ))
        .expect("tool");

    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(130),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized.operations.is_empty(),
        "no new operation may start: {:?}",
        finalized.operations
    );
    let tool_entries: Vec<_> = finalized
        .new_entries
        .iter()
        .filter(|delta| {
            matches!(
                &delta.entry.kind,
                agentkit_runtime_core::TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
            )
        })
        .collect();
    assert_eq!(tool_entries.len(), 1, "tool result paired exactly once");
    let final_entry_id = tool_entries[0].entry.entry_id;
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::InputRequired { final_entry_id: Some(id) },
            abort_origin: None,
            ..
        } if *id == final_entry_id
    )));
    let view = runtime.inspect_thread(&root).expect("view");
    assert_eq!(view.status, ThreadStatus::WaitingInput);
    assert_eq!(view.active_run_id, None);
    assert_eq!(
        view.last_run_outcome,
        Some(RunOutcome::InputRequired {
            final_entry_id: Some(final_entry_id)
        })
    );
}

#[test]
fn finalize_after_compaction_completion_settles_queued_prompts_by_command_id() {
    let mut config = RuntimeConfig::new(SessionId::new("session-finalize-compaction"));
    config.compaction_policy = CompactionPolicy::default().with_keep_recent_messages(1);
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");

    let mut now = 10u64;
    for (index, text) in ["first", "second"].into_iter().enumerate() {
        runtime
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new(format!("seed-{index}")),
                root.clone(),
                text,
            )))
            .expect("seed prompt");
        let step = runtime
            .step(LogicalTime::from_millis(now))
            .expect("seed step");
        let model = match find_op(&step, |op| matches!(op, Operation::RunModel(_))) {
            Operation::RunModel(model) => model.clone(),
            _ => unreachable!(),
        };
        runtime
            .ingest_result(OperationResult::model_ok(
                model.runtime_incarnation,
                model.operation_id,
                root.clone(),
                model.run_id,
                model.step_id,
                model.attempt,
                false,
                ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    format!("reply-{index}"),
                )),
            ))
            .expect("seed model");
        now += 10;
        runtime
            .step(LogicalTime::from_millis(now))
            .expect("seed reply");
        now += 10;
    }

    runtime
        .ingest_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("compact"),
            thread_id: root.clone(),
        }))
        .expect("compact");
    let step = runtime
        .step(LogicalTime::from_millis(now))
        .expect("start compact");
    let compaction = match find_op(&step, |op| matches!(op, Operation::CompactContext(_))) {
        Operation::CompactContext(op) => op.clone(),
        _ => unreachable!(),
    };
    let p1 = CommandId::new("queued-p1");
    let p2 = CommandId::new("queued-p2");
    for id in [&p1, &p2] {
        runtime
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                id.clone(),
                root.clone(),
                "queued during compaction",
            )))
            .expect("queue prompt");
    }
    now += 10;
    let queued = runtime
        .step(LogicalTime::from_millis(now))
        .expect("queue step");
    assert!(queued.operations.is_empty());
    runtime
        .ingest_result(OperationResult::compaction_ok(
            compaction.runtime_incarnation,
            compaction.operation_id,
            root.clone(),
            compaction.source_leaf_id,
            compaction.context_hash.clone(),
            CompactionSummary::from_text("compacted"),
        ))
        .expect("compaction result");
    now += 10;
    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(now),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized.operations.is_empty(),
        "{:?}",
        finalized.operations
    );
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::CompactionCompleted { .. }
    )));
    for id in [&p1, &p2] {
        assert!(
            !finalized.events.iter().any(|event| {
                event.command_id.as_ref() == Some(id)
                    && matches!(&event.payload, RuntimeEventPayload::RunStarted { .. })
            }),
            "an unstarted queued prompt must not invent a RunId"
        );
        assert!(finalized.events.iter().any(|event| {
            event.command_id.as_ref() == Some(id)
                && event.run_id.is_none()
                && matches!(
                    &event.payload,
                    RuntimeEventPayload::RunSettled {
                        outcome: RunOutcome::Aborted {
                            reason: Some(reason),
                            side_effect_status: SideEffectStatus::None,
                        },
                        abort_origin: None,
                        ..
                    } if reason == "daemon shutdown"
                )
        }));
    }
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
}

#[test]
fn finalize_keeps_approved_decision_and_settles_unstarted_tool_once() {
    let config = RuntimeConfig::new(SessionId::new("session-finalize-approved")).with_tool(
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
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("prompt"),
            root.clone(),
            "call danger",
        )))
        .expect("prompt");
    let step = runtime
        .step(LogicalTime::from_millis(100))
        .expect("model step");
    let model = match find_op(&step, |op| matches!(op, Operation::RunModel(_))) {
        Operation::RunModel(model) => model.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_call_response(),
        ))
        .expect("model");
    let step = runtime
        .step(LogicalTime::from_millis(110))
        .expect("auth step");
    let auth = match find_op(&step, |op| matches!(op, Operation::AuthorizeTool(_))) {
        Operation::AuthorizeTool(op) => op.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::require_approval(serde_json::json!({}), "pol-1")
                .expect("require approval"),
        ))
        .expect("authorize");
    let step = runtime
        .step(LogicalTime::from_millis(120))
        .expect("approval request");
    assert!(
        step.operations
            .iter()
            .any(|op| matches!(op, Operation::RequestApproval(_)))
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    let approval = runtime.pending_approvals().remove(0);
    let approve_id = CommandId::new("approve");
    runtime
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: approve_id.clone(),
            thread_id: root.clone(),
            runtime_incarnation: approval.runtime_incarnation,
            operation_id: approval.operation_id,
            call_id: approval.call_id.clone(),
            args_hash: approval.args_hash.clone(),
            policy_version: approval.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: Some("reviewed".to_string()),
        }))
        .expect("approve");
    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(130),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized.operations.is_empty(),
        "{:?}",
        finalized.operations
    );
    assert!(finalized.events.iter().any(|event| {
        event.command_id.as_ref() == Some(&approve_id)
            && matches!(
                &event.payload,
                RuntimeEventPayload::ApprovalResolved {
                    outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Approved,
                    ..
                }
            )
    }));
    let tool_entries: Vec<_> = finalized
        .new_entries
        .iter()
        .filter(|delta| {
            matches!(
                &delta.entry.kind,
                agentkit_runtime_core::TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
            )
        })
        .collect();
    assert_eq!(
        tool_entries.len(),
        1,
        "approved-unstarted tool settles once"
    );
    assert_eq!(
        finalized
            .call_facts
            .iter()
            .map(|fact| fact.disposition)
            .collect::<Vec<_>>(),
        vec![agentkit_runtime_core::CallDisposition::NotStarted],
        "the approved but unstarted tool keeps its decision and not-started disposition"
    );
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ToolCallCompleted {
            is_error: true,
            side_effect_status: SideEffectStatus::None,
            ..
        }
    )));
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some(reason),
                ..
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            ..
        } if reason == "daemon shutdown"
    )));
    let view = runtime.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert!(runtime.pending_approvals().is_empty());
    assert_eq!(
        view.transcript
            .iter()
            .filter(|entry| matches!(
                &entry.kind,
                agentkit_runtime_core::TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
            ))
            .count(),
        1,
        "the approved tool is paired exactly once"
    );
}

#[test]
fn finalize_settles_retryable_model_failure_as_shutdown_without_retry() {
    let config = RuntimeConfig::new(SessionId::new("session-finalize-retry"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("prompt"),
            root.clone(),
            "retry me",
        )))
        .expect("prompt");
    let step = runtime
        .step(LogicalTime::from_millis(100))
        .expect("model step");
    let model = match find_op(&step, |op| matches!(op, Operation::RunModel(_))) {
        Operation::RunModel(model) => model.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::model_err(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            agentkit_runtime_core::OperationError::model(
                agentkit_runtime_core::ModelFailureKind::RateLimited,
                "slow down",
            ),
        ))
        .expect("model error");
    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(110),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized.operations.is_empty(),
        "{:?}",
        finalized.operations
    );
    assert!(!finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ModelRetryScheduled { .. }
    )));
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some(reason),
                ..
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            ..
        } if reason == "daemon shutdown"
    )));
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
}

#[test]
fn finalize_expires_quiescent_approval_once_without_starting_tool() {
    let config = RuntimeConfig::new(SessionId::new("session-finalize-expired")).with_tool(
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
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("prompt"),
            root.clone(),
            "call danger",
        )))
        .expect("prompt");
    let step = runtime
        .step(LogicalTime::from_millis(100))
        .expect("model step");
    let model = match find_op(&step, |op| matches!(op, Operation::RunModel(_))) {
        Operation::RunModel(model) => model.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::model_ok(
            model.runtime_incarnation,
            model.operation_id,
            root.clone(),
            model.run_id,
            model.step_id,
            model.attempt,
            false,
            tool_call_response(),
        ))
        .expect("model");
    let step = runtime
        .step(LogicalTime::from_millis(110))
        .expect("auth step");
    let auth = match find_op(&step, |op| matches!(op, Operation::AuthorizeTool(_))) {
        Operation::AuthorizeTool(op) => op.clone(),
        _ => unreachable!(),
    };
    runtime
        .ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            ToolAuthorizationDecision::require_approval(serde_json::json!({}), "pol-1")
                .expect("require approval")
                .with_approval_timeout_ms(50),
        ))
        .expect("authorize");
    let step = runtime
        .step(LogicalTime::from_millis(120))
        .expect("approval request");
    assert!(
        step.operations
            .iter()
            .any(|op| matches!(op, Operation::RequestApproval(_)))
    );
    assert_eq!(
        runtime.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    let finalized = runtime
        .step_with_mode(
            LogicalTime::from_millis(200),
            StepMode::Finalize {
                reason: "daemon shutdown".to_string(),
            },
        )
        .expect("finalize");
    assert!(
        finalized.operations.is_empty(),
        "{:?}",
        finalized.operations
    );
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ApprovalResolved {
            outcome: agentkit_runtime_core::ApprovalResolutionOutcome::Expired,
            ..
        }
    )));
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::ToolCallCompleted {
            is_error: true,
            side_effect_status: SideEffectStatus::None,
            error_code: Some(code),
            ..
        } if code == "approval_expired"
    )));
    assert_eq!(
        finalized
            .call_facts
            .iter()
            .map(|fact| fact.disposition)
            .collect::<Vec<_>>(),
        vec![agentkit_runtime_core::CallDisposition::NotStarted]
    );
    assert!(finalized.events.iter().any(|event| matches!(
        &event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Aborted {
                reason: Some(reason),
                ..
            },
            abort_origin: Some(RunAbortOrigin::Finalization),
            ..
        } if reason == "daemon shutdown"
    )));
    let view = runtime.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Idle);
    assert!(runtime.pending_approvals().is_empty());
    assert_eq!(
        view.transcript
            .iter()
            .filter(|entry| matches!(
                &entry.kind,
                agentkit_runtime_core::TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Tool
            ))
            .count(),
        1
    );
}
