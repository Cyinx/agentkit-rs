use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, ApprovalResolutionOutcome, AttachThreadSpec, CanonicalMessage,
    CloseThreadCommand, ColdThreadSpec, CommandId, CompactCommand, ContentBlock, CoreError,
    DurabilityClass, EntryId, FollowUpCommand, IgnoredResultReason, LogicalTime, MessageRole,
    ModelFailureKind, ModelResponse, Operation, OperationError, OperationKind, OperationResult,
    PersistenceMode, PromptCommand, ResolveApprovalCommand, RunId, RunOutcome, RunPhase, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId, SideEffectStatus, SteerCommand,
    StepId, TOOL_SPAWN_AGENT, ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolCall,
    ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind,
};
use serde_json::{Value, json};

fn extract_tool_results(
    messages: &[CanonicalMessage],
) -> Vec<(ToolCallId, Value, bool, String, Option<String>)> {
    messages
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .map(|m| match &m.content[0] {
            ContentBlock::ToolResult {
                call_id,
                content,
                is_error,
                extra,
            } => (
                call_id.clone(),
                content.clone(),
                *is_error,
                extra
                    .get("side_effect_status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                extra
                    .get("error_code")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            ),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect()
}

fn read_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn write_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn interrupting_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        sequential: true,
        interrupts_run: true,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn assistant_tool_calls(calls: Vec<ToolCall>) -> ModelResponse {
    let content = calls
        .iter()
        .map(|c| ContentBlock::ToolUse {
            call_id: c.call_id.clone(),
            name: c.name.clone(),
            arguments: c.arguments.clone(),
            extra: BTreeMap::new(),
        })
        .collect();
    ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
        tool_calls: calls,
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn runtime_with_restored_status(status: ThreadStatus) -> (Runtime, ThreadId) {
    let session_id = SessionId::new("sess-admission-matrix");
    let root = ThreadId::new("root");
    let mut config = RuntimeConfig::new(session_id);
    config.enable_collab_tools = true;
    config.compaction_policy.keep_recent_messages = 1;
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");

    match status {
        ThreadStatus::Loading => {
            rt.register_cold_thread(ColdThreadSpec {
                thread_id: root.clone(),
                parent_thread_id: None,
                persisted_watermark: Some(EntryId(1)),
                leaf_id: Some(EntryId(1)),
            })
            .expect("register cold");
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-trigger-load"),
                root.clone(),
                "hydrate",
            )))
            .expect("prompt cold");
            rt.step(LogicalTime::from_millis(10)).expect("step load");
            assert_eq!(
                rt.inspect_thread(&root).unwrap().status,
                ThreadStatus::Loading
            );
            (rt, root)
        }
        ThreadStatus::Compacting => {
            let mut spec = AttachThreadSpec::new(root.clone(), PersistenceMode::Ephemeral);
            spec.initial_entries = vec![
                TranscriptEntry {
                    entry_id: EntryId(1),
                    parent_entry_id: None,
                    logical_time: LogicalTime::from_millis(1),
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::Message {
                        message: CanonicalMessage::text(MessageRole::User, "first"),
                    },
                },
                TranscriptEntry {
                    entry_id: EntryId(2),
                    parent_entry_id: Some(EntryId(1)),
                    logical_time: LogicalTime::from_millis(2),
                    run_id: None,
                    step_id: None,
                    kind: TranscriptEntryKind::Message {
                        message: CanonicalMessage::text(MessageRole::Assistant, "reply"),
                    },
                },
            ];
            rt.attach_thread(spec).expect("attach");
            rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
                command_id: CommandId::new("cmd-compact"),
                thread_id: root.clone(),
            }))
            .expect("compact");
            rt.step(LogicalTime::from_millis(10)).expect("step compact");
            assert_eq!(
                rt.inspect_thread(&root).unwrap().status,
                ThreadStatus::Compacting
            );
            (rt, root)
        }
        ThreadStatus::PendingCreate | ThreadStatus::OrphanCleanupPending => {
            rt.attach_thread(AttachThreadSpec::new(
                root.clone(),
                PersistenceMode::Durable,
            ))
            .expect("attach root");
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-spawn"),
                root.clone(),
                "spawn durable child",
            )))
            .expect("prompt");
            let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
            let m1 = s1
                .operations
                .iter()
                .find_map(|op| match op {
                    Operation::RunModel(m) => Some(m.clone()),
                    _ => None,
                })
                .expect("RunModel");
            rt.ingest_result(OperationResult::model_ok(
                m1.runtime_incarnation,
                m1.operation_id,
                root.clone(),
                m1.run_id,
                m1.step_id,
                m1.attempt,
                false,
                assistant_tool_calls(vec![ToolCall {
                    call_id: ToolCallId::new("call-spawn"),
                    name: TOOL_SPAWN_AGENT.to_string(),
                    arguments: json!({"mode": "fresh", "persistence_mode": "durable"}),
                    extra: BTreeMap::new(),
                }]),
            ))
            .expect("model ok");
            let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
            let child = s2
                .operations
                .iter()
                .find_map(|op| match op {
                    Operation::CreateThread(c) => Some(c.thread_id.clone()),
                    _ => None,
                })
                .expect("CreateThread");
            assert_eq!(
                rt.inspect_thread(&child).unwrap().status,
                ThreadStatus::PendingCreate
            );
            if status == ThreadStatus::OrphanCleanupPending {
                rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
                    command_id: CommandId::new("cmd-close-parent"),
                    thread_id: root,
                }))
                .expect("close parent");
                rt.step(LogicalTime::from_millis(30)).expect("step orphan");
                assert_eq!(
                    rt.inspect_thread(&child).unwrap().status,
                    ThreadStatus::OrphanCleanupPending
                );
            }
            (rt, child)
        }
        ThreadStatus::Closing => {
            let mut spec = AttachThreadSpec::new(root.clone(), PersistenceMode::Durable);
            spec.initial_entries = vec![TranscriptEntry {
                entry_id: EntryId(1),
                parent_entry_id: None,
                logical_time: LogicalTime::from_millis(1),
                run_id: None,
                step_id: None,
                kind: TranscriptEntryKind::Message {
                    message: CanonicalMessage::text(MessageRole::User, "dirty"),
                },
            }];
            rt.attach_thread(spec).expect("attach");
            rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
                command_id: CommandId::new("cmd-close-dirty"),
                thread_id: root.clone(),
            }))
            .expect("close");
            rt.step(LogicalTime::from_millis(10)).expect("step closing");
            assert_eq!(
                rt.inspect_thread(&root).unwrap().status,
                ThreadStatus::Closing
            );
            (rt, root)
        }
        ThreadStatus::Closed => {
            rt.attach_thread(AttachThreadSpec::new(
                root.clone(),
                PersistenceMode::Ephemeral,
            ))
            .expect("attach");
            rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
                command_id: CommandId::new("cmd-close"),
                thread_id: root.clone(),
            }))
            .expect("close");
            rt.step(LogicalTime::from_millis(10)).expect("step closed");
            assert_eq!(
                rt.inspect_thread(&root).unwrap().status,
                ThreadStatus::Closed
            );
            (rt, root)
        }
        other => panic!("unexpected status for helper: {other:?}"),
    }
}

#[test]
fn admission_matrix_enforces_prompt_steer_followup_across_all_states_and_forbids_next_run() {
    // 0. NextRun input mode MUST NOT exist in the command protocol.
    let next_run_json = json!({
        "kind": "next_run",
        "command_id": "cmd-bad",
        "thread_id": "root",
        "content": [{"type": "text", "text": "forbidden"}]
    });
    assert!(
        serde_json::from_value::<RuntimeCommand>(next_run_json).is_err(),
        "NextRun command mode must not be accepted"
    );

    // 1. Non-running live states (Idle, WaitingInput, Errored):
    //    - Reject Steer & FollowUp with InvalidStateForCommand
    //    - Admit Prompt
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-live-non-running"));
        config.tools = vec![interrupting_tool_spec("ask_user")];
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        // State: Idle
        assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
        let err_s = rt
            .ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-idle"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err();
        assert_eq!(
            err_s,
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Idle,
                command: "steer".to_string(),
            }
        );
        let err_f = rt
            .ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-idle"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err();
        assert_eq!(
            err_f,
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Idle,
                command: "follow_up".to_string(),
            }
        );

        // Prompt admitted from Idle -> Running(AwaitModel)
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "ask me",
        )))
        .expect("prompt in Idle");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = match &s1.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };

        // State: Running -> Prompt rejected with CoreError::ThreadBusy (code = "busy")
        let err_busy = rt
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-busy-running"),
                root.clone(),
                "busy",
            )))
            .unwrap_err();
        assert_eq!(err_busy.code(), "busy");
        assert_eq!(
            err_busy,
            CoreError::ThreadBusy {
                thread_id: root.clone(),
                status: ThreadStatus::Running,
            }
        );

        // Drive ask_user to reach WaitingInput
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![ToolCall {
                call_id: ToolCallId::new("call_ask"),
                name: "ask_user".to_string(),
                arguments: json!({"question": "proceed?"}),
                extra: BTreeMap::new(),
            }]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let auth = match &s2.operations[0] {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        };
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id,
            ToolAuthorizationDecision::allow(json!({"question": "proceed?"})).unwrap(),
        ))
        .expect("auth ok");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        let run_tool = match &s3.operations[0] {
            Operation::RunTool(op) => op.clone(),
            other => panic!("expected RunTool, got {other:?}"),
        };
        rt.ingest_result(OperationResult::tool_ok(
            run_tool.runtime_incarnation,
            run_tool.operation_id,
            root.clone(),
            run_tool.run_id,
            run_tool.step_id,
            run_tool.call_id,
            json!({"prompted": true}),
        ))
        .expect("tool ok");
        rt.step(LogicalTime::from_millis(40)).expect("s4");

        // State: WaitingInput -> reject Steer & FollowUp, admit Prompt
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingInput
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-wi"),
                    root.clone(),
                    "no",
                )
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::WaitingInput,
                command: "steer".to_string(),
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-wi"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::WaitingInput,
                command: "follow_up".to_string(),
            }
        );

        // Prompt from WaitingInput -> fail fatally to reach Errored
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p2"),
            root.clone(),
            "yes",
        )))
        .expect("prompt in WaitingInput");
        let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
        let m2 = match &s5.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        rt.ingest_result(OperationResult::model_err(
            m2.runtime_incarnation,
            m2.operation_id,
            root.clone(),
            m2.run_id,
            m2.step_id,
            m2.attempt,
            false,
            OperationError::model(agentkit_runtime_core::ModelFailureKind::Fatal, "boom"),
        ))
        .expect("fatal err");
        rt.step(LogicalTime::from_millis(60)).expect("s6");

        // State: Errored -> reject Steer & FollowUp, admit Prompt
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::Errored
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-err"),
                    root.clone(),
                    "no",
                )
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Errored,
                command: "steer".to_string(),
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-err"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Errored,
                command: "follow_up".to_string(),
            }
        );
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p3"),
            root.clone(),
            "retry from errored",
        )))
        .expect("prompt admitted from Errored");
    }

    // 2. WaitingApproval state -> reject Prompt (busy), admit Steer & FollowUp
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-waiting-approval-admission"));
        config.tools = vec![write_tool_spec("shell")];
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "run shell",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = match &s1.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "ls"}),
                extra: BTreeMap::new(),
            }]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let auth = match &s2.operations[0] {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        };
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id,
            ToolAuthorizationDecision::require_approval(json!({"cmd": "ls"}), "pol-v1").unwrap(),
        ))
        .expect("require approval");
        rt.step(LogicalTime::from_millis(30)).expect("s3");
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval
        );

        let err_busy = rt
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-busy-appr"),
                root.clone(),
                "busy",
            )))
            .unwrap_err();
        assert_eq!(err_busy.code(), "busy");
        assert_eq!(
            err_busy,
            CoreError::ThreadBusy {
                thread_id: root.clone(),
                status: ThreadStatus::WaitingApproval,
            }
        );
    }

    // 3. Loading state -> reject Prompt (busy), reject Steer & FollowUp (InvalidStateForCommand)
    {
        let (mut rt, root) = runtime_with_restored_status(ThreadStatus::Loading);
        let err_busy = rt
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-loading"),
                root.clone(),
                "busy",
            )))
            .unwrap_err();
        assert_eq!(err_busy.code(), "busy");
        assert_eq!(
            err_busy,
            CoreError::ThreadBusy {
                thread_id: root.clone(),
                status: ThreadStatus::Loading,
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-loading"),
                    root.clone(),
                    "no",
                )
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Loading,
                command: "steer".to_string(),
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-loading"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status: ThreadStatus::Loading,
                command: "follow_up".to_string(),
            }
        );
    }

    // 4. Compacting & PendingCreate states -> reject Steer & FollowUp
    for status in [ThreadStatus::Compacting, ThreadStatus::PendingCreate] {
        let (mut rt, root) = runtime_with_restored_status(status);
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-nonrun"),
                    root.clone(),
                    "no",
                )
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status,
                command: "steer".to_string(),
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-nonrun"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err(),
            CoreError::InvalidStateForCommand {
                thread_id: root.clone(),
                status,
                command: "follow_up".to_string(),
            }
        );
    }

    // 5. Closing, Closed, OrphanCleanupPending -> reject Prompt, Steer, FollowUp with ThreadClosed
    for status in [
        ThreadStatus::Closing,
        ThreadStatus::Closed,
        ThreadStatus::OrphanCleanupPending,
    ] {
        let (mut rt, root) = runtime_with_restored_status(status);
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("p-closed"),
                root.clone(),
                "no",
            )))
            .unwrap_err(),
            CoreError::ThreadClosed {
                thread_id: root.clone(),
                status,
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Steer(
                agentkit_runtime_core::SteerCommand::text(
                    CommandId::new("s-closed"),
                    root.clone(),
                    "no",
                )
            ))
            .unwrap_err(),
            CoreError::ThreadClosed {
                thread_id: root.clone(),
                status,
            }
        );
        assert_eq!(
            rt.ingest_command(RuntimeCommand::FollowUp(
                agentkit_runtime_core::FollowUpCommand::text(
                    CommandId::new("f-closed"),
                    root.clone(),
                    "no",
                ),
            ))
            .unwrap_err(),
            CoreError::ThreadClosed {
                thread_id: root.clone(),
                status,
            }
        );
    }

    let _ = read_tool_spec("unused");
}

#[test]
fn steer_in_await_model_does_not_cancel_run_model_skips_all_returned_tool_calls_and_injects_steer_on_same_run()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-await-model"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("write_file")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(100)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("cmd-prompt-1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "inspect and edit repo",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert_eq!(m1.run_id, RunId(1));
    assert_eq!(m1.step_id, StepId(1));

    // Steer arrives while RunModel is still in flight (AwaitModel).
    let steer_cmd = CommandId::new("cmd-steer-1");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        steer_cmd.clone(),
        root.clone(),
        "Stop! Skip editing and only explain the layout.",
    )))
    .expect("admit steer in AwaitModel");

    let s2 = rt.step(LogicalTime::from_millis(110)).expect("s2");
    assert!(
        s2.operations.is_empty(),
        "Steer in AwaitModel MUST NOT cancel in-flight RunModel; got {:?}",
        s2.operations
    );
    assert!(s2.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Transient
            && ev.command_id.as_ref() == Some(&steer_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(ev.payload, RuntimeEventPayload::SteerQueued)
    }));
    let view_mid = rt.inspect_thread(&root).unwrap();
    assert_eq!(view_mid.status, ThreadStatus::Running);
    assert_eq!(view_mid.run_phase, Some(RunPhase::AwaitModel));
    assert_eq!(view_mid.active_run_id, Some(RunId(1)));

    // ModelResult returns with 3 tool calls (shared read, sequential write, unknown tool).
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        true,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("c0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b.rs", "content": "x"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "nonexistent".to_string(),
                arguments: json!({}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("ingest model_ok");

    let s3 = rt.step(LogicalTime::from_millis(120)).expect("s3");
    // ZERO AuthorizeTool, RequestApproval, or RunTool operations emitted!
    assert_eq!(s3.operations.len(), 1);
    let m2 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected next RunModel after steer, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1), "Steer must reuse current RunId");
    assert_eq!(m2.step_id, StepId(2));
    assert_eq!(m2.attempt, 1);

    // Every tool call got a ToolCallCompleted event with skipped_by_steer & SideEffectStatus::None in order 0..3.
    let tool_events: Vec<(usize, ToolCallId, bool, SideEffectStatus, Option<String>)> = s3
        .events
        .iter()
        .filter_map(|ev| match &ev.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_index,
                call_id,
                is_error,
                side_effect_status,
                error_code,
                ..
            } => Some((
                *call_index,
                call_id.clone(),
                *is_error,
                *side_effect_status,
                error_code.clone(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(
        tool_events,
        vec![
            (
                0,
                ToolCallId::new("c0"),
                true,
                SideEffectStatus::None,
                Some("skipped_by_steer".to_string())
            ),
            (
                1,
                ToolCallId::new("c1"),
                true,
                SideEffectStatus::None,
                Some("skipped_by_steer".to_string())
            ),
            (
                2,
                ToolCallId::new("c2"),
                true,
                SideEffectStatus::None,
                Some("skipped_by_steer".to_string())
            ),
        ]
    );

    // SteerApplied emitted with durable class & steer command_id.
    assert!(s3.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&steer_cmd)
            && ev.run_id == Some(RunId(1))
            && ev.step_id == Some(StepId(2))
            && matches!(ev.payload, RuntimeEventPayload::SteerApplied { .. })
    }));

    // Verify exact message order projected into step 2 RunModel:
    // [User(prompt), Assistant(3 tool calls), Tool(c0), Tool(c1), Tool(c2), User(steer)]
    assert_eq!(m2.messages.len(), 6);
    assert_eq!(m2.messages[0].role, MessageRole::User);
    assert_eq!(m2.messages[1].role, MessageRole::Assistant);
    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 3);
    for (idx, expected_id) in ["c0", "c1", "c2"].iter().enumerate() {
        assert_eq!(results[idx].0, ToolCallId::new(*expected_id));
        assert!(results[idx].2, "skipped_by_steer must have is_error=true");
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
        assert_eq!(results[idx].1["code"], "skipped_by_steer");
        assert_eq!(results[idx].1["side_effect_status"], "none");
    }
    assert_eq!(m2.messages[5].role, MessageRole::User);
    assert_eq!(
        m2.messages[5].content,
        vec![ContentBlock::text(
            "Stop! Skip editing and only explain the layout."
        )]
    );

    // Final model response settles the original Prompt RunId(1).
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "Here is the layout.",
        )),
    ))
    .expect("model step 2 ok");
    let s4 = rt.step(LogicalTime::from_millis(130)).expect("s4");
    assert!(s4.operations.is_empty());
    assert!(s4.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&prompt_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
}

#[test]
fn steer_same_tick_with_tool_free_model_result_and_multiple_steers_preserve_fifo_without_premature_settle()
 {
    let config = RuntimeConfig::new(SessionId::new("sess-steer-same-tick-model"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "draft answer",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Same tick: ModelResult (NO tool calls!) arrives AND two Steers arrive before step().
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "initial draft",
        )),
    ))
    .expect("model ok");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-a"),
        root.clone(),
        "correction A",
    )))
    .expect("steer a");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-b"),
        root.clone(),
        "correction B",
    )))
    .expect("steer b");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert!(
        !s2.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::RunSettled { .. })),
        "MUST NOT prematurely settle when Steer arrived in same tick as tool-free ModelResult"
    );
    assert_eq!(s2.operations.len(), 1);
    let m2 = match &s2.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));
    assert_eq!(m2.messages.len(), 4);
    assert_eq!(
        m2.messages[0].content,
        vec![ContentBlock::text("draft answer")]
    );
    assert_eq!(
        m2.messages[1].content,
        vec![ContentBlock::text("initial draft")]
    );
    assert_eq!(
        m2.messages[2].content,
        vec![ContentBlock::text("correction A")]
    );
    assert_eq!(
        m2.messages[3].content,
        vec![ContentBlock::text("correction B")]
    );
}

#[test]
fn steer_in_await_authorize_cancels_in_flight_authorize_tool_skips_unstarted_batch_ignores_late_auth_and_injects_steer()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-await-auth"));
    config.tools = vec![write_tool_spec("write_file"), read_tool_spec("read_file")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "run 3 tools",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "write_file".to_string(),
                arguments: json!({"path": "a"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "c"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Step 2 dispatches AuthorizeTool for t0 only (sequential batch).
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 1);
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0), got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitAuthorize)
    );

    // Steer arrives while t0 AuthorizeTool is in flight.
    let steer_cmd = CommandId::new("steer-auth");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        steer_cmd.clone(),
        root.clone(),
        "cancel writes and just report status",
    )))
    .expect("steer in AwaitAuthorize");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    // Must emit Cancel for auth0 AND immediately emit RunModel step 2 on SAME RunId!
    assert!(s3.operations.iter().any(|op| {
        matches!(
            op,
            Operation::Cancel(c)
                if c.target_operation_id == auth0.operation_id
                    && c.target_operation_kind == OperationKind::AuthorizeTool
                    && c.thread_id == root
        )
    }));
    let m2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .expect("expected next RunModel immediately after cancelling AuthorizeTool");
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));

    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 3);
    for (idx, cid) in ["t0", "t1", "t2"].iter().enumerate() {
        assert_eq!(results[idx].0, ToolCallId::new(*cid));
        assert!(results[idx].2);
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
    }
    assert_eq!(
        m2.messages.last().unwrap().content,
        vec![ContentBlock::text("cancel writes and just report status")]
    );

    // Late AuthorizeToolResult for cancelled auth0 must be ignored as Late with zero RunTool.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "a"})).unwrap(),
    ))
    .expect("late auth result accepted as async race");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(s4.operations.is_empty());
    assert!(s4.events.iter().any(|ev| {
        matches!(
            ev.payload,
            RuntimeEventPayload::IgnoredOperationResult {
                operation_id,
                reason: IgnoredResultReason::Late,
                ..
            } if operation_id == auth0.operation_id
        )
    }));
}

#[test]
fn steer_in_await_tools_waits_for_in_flight_run_tool_skips_remaining_sequential_tools_commits_in_call_order_and_injects_steer()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-await-tools"));
    config.tools = vec![write_tool_spec("write_file"), read_tool_spec("read_file")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "edit 3 files",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "write_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "c.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "a.rs"})).unwrap(),
    ))
    .expect("auth0 allow");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t0), got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitTools)
    );

    // Steer arrives while t0 RunTool is in flight and t1, t2 are still unstarted.
    let steer_cmd = CommandId::new("steer-tools");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        steer_cmd.clone(),
        root.clone(),
        "skip b.rs and c.rs after a.rs finishes",
    )))
    .expect("steer in AwaitTools");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(
        s4.operations.is_empty(),
        "MUST NOT cancel in-flight RunTool or dispatch RunModel before in-flight RunTool completes; got {:?}",
        s4.operations
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitTools)
    );

    // Now in-flight t0 finishes cleanly -> batch commits [t0 ok, t1 skipped, t2 skipped] & injects Steer!
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id,
        json!({"written": "a.rs"}),
    ))
    .expect("t0 ok");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert_eq!(s5.operations.len(), 1);
    let m2 = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));

    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 3);
    // t0: real committed result
    assert_eq!(results[0].0, ToolCallId::new("t0"));
    assert_eq!(results[0].1, json!({"written": "a.rs"}));
    assert!(!results[0].2);
    assert_eq!(results[0].3, "committed");
    assert_eq!(results[0].4, None);
    // t1 & t2: skipped_by_steer with side_effect_status = None
    for (idx, cid) in [(1, "t1"), (2, "t2")] {
        assert_eq!(results[idx].0, ToolCallId::new(cid));
        assert!(results[idx].2);
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
    }
    assert_eq!(
        m2.messages.last().unwrap().content,
        vec![ContentBlock::text("skip b.rs and c.rs after a.rs finishes")]
    );
}

#[test]
fn steer_in_mixed_shared_batch_and_same_tick_tool_result_preserves_completed_waits_for_running_cancels_auth_and_approval()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-mixed-shared"));
    config.tools = vec![read_tool_spec("read_file")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read 5 files in parallel",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(
            (0..5)
                .map(|i| ToolCall {
                    call_id: ToolCallId::new(format!("s{i}")),
                    name: "read_file".to_string(),
                    arguments: json!({"path": format!("f{i}.rs")}),
                    extra: BTreeMap::new(),
                })
                .collect(),
        ),
    ))
    .expect("model ok");

    // Step 2 dispatches 5 concurrent AuthorizeTool ops (all shared).
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert_eq!(s2.operations.len(), 5);
    let auths: Vec<_> = s2
        .operations
        .iter()
        .map(|op| match op {
            Operation::AuthorizeTool(a) => a.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        })
        .collect();

    // Allow s0, s1, s2; RequireApproval for s4; leave s3 still Authorizing!
    for i in [0, 1, 2] {
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auths[i].runtime_incarnation,
            auths[i].operation_id,
            root.clone(),
            auths[i].run_id,
            auths[i].step_id,
            auths[i].call_id.clone(),
            ToolAuthorizationDecision::allow(json!({"path": format!("f{i}.rs")})).unwrap(),
        ))
        .expect("allow");
    }
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auths[4].runtime_incarnation,
        auths[4].operation_id,
        root.clone(),
        auths[4].run_id,
        auths[4].step_id,
        auths[4].call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"path": "f4.rs"}), "pol-v1")
            .unwrap()
            .with_approval_timeout_ms(10_000),
    ))
    .expect("require approval s4");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let mut run_ops = BTreeMap::new();
    let mut req_s4 = None;
    for op in &s3.operations {
        match op {
            Operation::RunTool(r) => {
                run_ops.insert(r.call_id.clone(), r.clone());
            }
            Operation::RequestApproval(req) => {
                req_s4 = Some(req.clone());
            }
            other => panic!("unexpected op {other:?}"),
        }
    }
    let run_s0 = run_ops.remove(&ToolCallId::new("s0")).expect("run s0");
    let run_s1 = run_ops.remove(&ToolCallId::new("s1")).expect("run s1");
    let run_s2 = run_ops.remove(&ToolCallId::new("s2")).expect("run s2");
    let req_s4 = req_s4.expect("req s4");

    // Complete s0 on tick 40.
    rt.ingest_result(OperationResult::tool_ok(
        run_s0.runtime_incarnation,
        run_s0.operation_id,
        root.clone(),
        run_s0.run_id,
        run_s0.step_id,
        run_s0.call_id,
        json!({"file": "f0"}),
    ))
    .expect("s0 ok");
    rt.step(LogicalTime::from_millis(40)).expect("s4");

    // Now on tick 50, SAME TICK: s1 ToolResult arrives AND Steer arrives!
    // State at tick 50: s0=Completed, s1=ToolResult arriving in Phase 3, s2=Running, s3=Authorizing, s4=AwaitingApproval!
    rt.ingest_result(OperationResult::tool_ok(
        run_s1.runtime_incarnation,
        run_s1.operation_id,
        root.clone(),
        run_s1.run_id,
        run_s1.step_id,
        run_s1.call_id,
        json!({"file": "f1"}),
    ))
    .expect("s1 ok same tick");
    let steer_cmd = CommandId::new("steer-mixed");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        steer_cmd.clone(),
        root.clone(),
        "pivot after s2 finishes",
    )))
    .expect("steer mixed");

    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    // Must cancel s3 (AuthorizeTool), MUST NOT cancel s2 (RunTool), MUST exit s4 approval!
    assert_eq!(s5.operations.len(), 1);
    assert!(matches!(
        &s5.operations[0],
        Operation::Cancel(c)
            if c.target_operation_id == auths[3].operation_id
                && c.target_operation_kind == OperationKind::AuthorizeTool
    ));
    assert!(s5.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&steer_cmd)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_id,
                    outcome: ApprovalResolutionOutcome::Steered,
                    ..
                } if *operation_id == req_s4.operation_id && *call_id == ToolCallId::new("s4")
            )
    }));
    assert!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_approvals
            .is_empty()
    );

    // Late ResolveApproval for s4 MUST be rejected immediately!
    let late_appr_err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-appr-s4"),
            thread_id: root.clone(),
            runtime_incarnation: req_s4.runtime_incarnation,
            operation_id: req_s4.operation_id,
            call_id: req_s4.call_id.clone(),
            args_hash: req_s4.args_hash.clone(),
            policy_version: req_s4.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .unwrap_err();
    assert!(matches!(
        late_appr_err,
        CoreError::InvalidStateForCommand { .. }
    ));

    // Complete in-flight s2 -> strict assistant call order [s0, s1, s2, s3(skipped), s4(skipped)] + Steer!
    rt.ingest_result(OperationResult::tool_ok(
        run_s2.runtime_incarnation,
        run_s2.operation_id,
        root.clone(),
        run_s2.run_id,
        run_s2.step_id,
        run_s2.call_id,
        json!({"file": "f2"}),
    ))
    .expect("s2 ok");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert_eq!(s6.operations.len(), 1);
    let m2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));

    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 5);
    assert_eq!(results[0].0, ToolCallId::new("s0"));
    assert_eq!(results[0].1, json!({"file": "f0"}));
    assert!(!results[0].2);
    assert_eq!(results[1].0, ToolCallId::new("s1"));
    assert_eq!(results[1].1, json!({"file": "f1"}));
    assert!(!results[1].2);
    assert_eq!(results[2].0, ToolCallId::new("s2"));
    assert_eq!(results[2].1, json!({"file": "f2"}));
    assert!(!results[2].2);
    for (idx, cid) in [(3, "s3"), (4, "s4")] {
        assert_eq!(results[idx].0, ToolCallId::new(cid));
        assert!(results[idx].2);
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
    }
    assert_eq!(
        m2.messages.last().unwrap().content,
        vec![ContentBlock::text("pivot after s2 finishes")]
    );
}

#[test]
fn steer_in_waiting_approval_exits_approval_immediately_skips_unstarted_batch_rejects_late_resolve_and_injects_steer()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-waiting-approval"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "read then run shell then write",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "README.md"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "rm -rf tmp"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t2"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "cargo build"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model ok");

    // Sequential batch: authorize & run t0 first.
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "README.md"})).unwrap(),
    ))
    .expect("auth0 allow");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id,
        json!({"readme": "ok"}),
    ))
    .expect("t0 ok");

    // Next step authorizes t1 -> RequireApproval (deadline = 50_050).
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let auth1 = match &s4.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t1), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id,
        ToolAuthorizationDecision::require_approval(json!({"cmd": "rm -rf tmp"}), "pol-v1")
            .unwrap()
            .with_approval_timeout_ms(50_000),
    ))
    .expect("auth1 require approval");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let req1 = match &s5.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval(t1), got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    assert_eq!(s5.next_wakeup, Some(LogicalTime::from_millis(50_050)));

    // Steer arrives while WaitingApproval!
    let steer_cmd = CommandId::new("steer-exit-approval");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        steer_cmd.clone(),
        root.clone(),
        "Nevermind the shell commands, just summarize README.md",
    )))
    .expect("admit steer in WaitingApproval");

    let s6 = rt.step(LogicalTime::from_millis(100)).expect("s6");
    // Must exit WaitingApproval immediately, re-acquire slot, commit batch, inject Steer, and dispatch RunModel!
    assert_eq!(s6.operations.len(), 1);
    let m2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));
    assert_eq!(s6.next_wakeup, None);

    assert!(s6.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&steer_cmd)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::ApprovalResolved {
                    operation_id,
                    call_index: 1,
                    call_id,
                    outcome: ApprovalResolutionOutcome::Steered,
                    ..
                } if *operation_id == req1.operation_id && *call_id == ToolCallId::new("t1")
            )
    }));

    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Running);
    assert_eq!(view.run_phase, Some(RunPhase::AwaitModel));
    assert!(view.pending_approvals.is_empty());
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Check paired tool results in m2: [t0 ok, t1 skipped_by_steer, t2 skipped_by_steer] + User(steer).
    let results = extract_tool_results(&m2.messages);
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].0, ToolCallId::new("t0"));
    assert_eq!(results[0].1, json!({"readme": "ok"}));
    assert!(!results[0].2);
    for (idx, cid) in [(1, "t1"), (2, "t2")] {
        assert_eq!(results[idx].0, ToolCallId::new(cid));
        assert!(results[idx].2);
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
    }
    assert_eq!(
        m2.messages.last().unwrap().content,
        vec![ContentBlock::text(
            "Nevermind the shell commands, just summarize README.md"
        )]
    );

    // Subsequent late ResolveApproval MUST be rejected!
    let late_err = rt
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-approve"),
            thread_id: root.clone(),
            runtime_incarnation: req1.runtime_incarnation,
            operation_id: req1.operation_id,
            call_id: req1.call_id.clone(),
            args_hash: req1.args_hash.clone(),
            policy_version: req1.policy_version.clone(),
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .unwrap_err();
    assert!(matches!(late_err, CoreError::InvalidStateForCommand { .. }));

    // Advancing past the old approval deadline produces zero false ApprovalExpired events.
    let s7 = rt.step(LogicalTime::from_millis(60_000)).expect("s7");
    assert!(s7.events.is_empty());
    assert!(s7.operations.is_empty());
}

#[test]
fn steer_in_waiting_approval_when_slot_pool_is_full_exits_approval_immediately_and_queues_in_awaiting_slot()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-approval-full-pool"));
    config.max_active_main_runs = 1;
    config.run_timeout_ms = Some(5_000);
    config.tools = vec![write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let thread_a = ThreadId::new("thread-a");
    let thread_b = ThreadId::new("thread-b");
    rt.attach_thread(AttachThreadSpec::new(
        thread_a.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach a");
    rt.attach_thread(AttachThreadSpec::new(
        thread_b.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach b");

    // Drive Thread A into WaitingApproval at t=30 (releases main slot!).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        thread_a.clone(),
        "run shell on A",
    )))
    .expect("prompt a");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let ma1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel A, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        ma1.runtime_incarnation,
        ma1.operation_id,
        thread_a.clone(),
        ma1.run_id,
        ma1.step_id,
        ma1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("ca1"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "echo hi"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model a ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth_a = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool A, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_a.runtime_incarnation,
        auth_a.operation_id,
        thread_a.clone(),
        auth_a.run_id,
        auth_a.step_id,
        auth_a.call_id,
        ToolAuthorizationDecision::require_approval(json!({"cmd": "echo hi"}), "pol-v1")
            .unwrap()
            .with_approval_timeout_ms(60_000),
    ))
    .expect("require approval a");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req_a = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval A, got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&thread_a).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // Thread B takes the sole main slot at t=40.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        thread_b.clone(),
        "work on B",
    )))
    .expect("prompt b");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let mb1 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel B, got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Steer arrives for Thread A while slot pool is FULL!
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-a-full"),
        thread_a.clone(),
        "skip shell on A",
    )))
    .expect("steer a");
    let s5 = rt.step(LogicalTime::from_millis(100)).expect("s5");
    // Thread A MUST exit WaitingApproval immediately, emit ZERO RunModel/RunTool, and wait in AwaitingSlot!
    assert!(
        s5.operations.is_empty(),
        "pool is full so Thread A must not dispatch RunModel yet; got {:?}",
        s5.operations
    );
    let view_a = rt.inspect_thread(&thread_a).unwrap();
    assert_eq!(view_a.status, ThreadStatus::Running);
    assert_eq!(view_a.run_phase, Some(RunPhase::AwaitingSlot));
    assert!(view_a.pending_approvals.is_empty());
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Late ResolveApproval for Thread A is rejected immediately even while in AwaitingSlot!
    assert!(
        rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("late-a"),
            thread_id: thread_a.clone(),
            runtime_incarnation: req_a.runtime_incarnation,
            operation_id: req_a.operation_id,
            call_id: req_a.call_id,
            args_hash: req_a.args_hash,
            policy_version: req_a.policy_version,
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .is_err()
    );

    // Thread B settles at t=2_000 -> Thread A acquires slot, commits skipped batch, injects Steer, dispatches RunModel!
    rt.ingest_result(OperationResult::model_ok(
        mb1.runtime_incarnation,
        mb1.operation_id,
        thread_b.clone(),
        mb1.run_id,
        mb1.step_id,
        mb1.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "B done")),
    ))
    .expect("model b ok");
    let s6 = rt.step(LogicalTime::from_millis(2_000)).expect("s6");
    assert_eq!(s6.operations.len(), 1);
    let ma2 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel A step 2 after slot freed, got {other:?}"),
    };
    assert_eq!(ma2.thread_id, thread_a);
    assert_eq!(ma2.run_id, ma1.run_id);
    assert_eq!(ma2.step_id, StepId(3));
    let results = extract_tool_results(&ma2.messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, ToolCallId::new("ca1"));
    assert_eq!(results[0].4.as_deref(), Some("skipped_by_steer"));
    assert_eq!(
        ma2.messages.last().unwrap().content,
        vec![ContentBlock::text("skip shell on A")]
    );
}

#[test]
fn steer_in_awaiting_slot_after_approval_skips_approved_ready_to_run_tool_before_slot_granted() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-awaiting-slot"));
    config.max_active_main_runs = 1;
    config.tools = vec![write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let thread_a = ThreadId::new("thread-a");
    let thread_b = ThreadId::new("thread-b");
    rt.attach_thread(AttachThreadSpec::new(
        thread_a.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach a");
    rt.attach_thread(AttachThreadSpec::new(
        thread_b.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach b");

    // Thread A -> WaitingApproval (t0 awaiting approval, t1 pending).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        thread_a.clone(),
        "run two shell cmds",
    )))
    .expect("prompt a");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let ma1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel A, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        ma1.runtime_incarnation,
        ma1.operation_id,
        thread_a.clone(),
        ma1.run_id,
        ma1.step_id,
        ma1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "step 1"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "step 2"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("model a ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        thread_a.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::require_approval(json!({"cmd": "step 1"}), "pol-v1").unwrap(),
    ))
    .expect("require approval");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let req0 = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };

    // Thread B occupies the sole main slot.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        thread_b.clone(),
        "occupy slot",
    )))
    .expect("prompt b");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let mb1 = match &s4.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel B, got {other:?}"),
    };

    // Human approves Thread A's t0 while pool is full -> Thread A moves to Running(AwaitingSlot) with t0 ReadyToRun!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-a"),
        thread_id: thread_a.clone(),
        runtime_incarnation: req0.runtime_incarnation,
        operation_id: req0.operation_id,
        call_id: req0.call_id,
        args_hash: req0.args_hash,
        policy_version: req0.policy_version,
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve a");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(s5.operations.is_empty());
    assert_eq!(
        rt.inspect_thread(&thread_a).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );

    // BEFORE Thread B finishes, user sends Steer to Thread A while still in AwaitingSlot!
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-awaiting-slot"),
        thread_a.clone(),
        "actually abort both approved & pending tools",
    )))
    .expect("steer a in AwaitingSlot");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    assert!(s6.operations.is_empty());

    // Thread B finishes -> Thread A acquires slot and MUST NOT dispatch RunTool for t0!
    // Instead it commits [t0 skipped_by_steer, t1 skipped_by_steer] and dispatches RunModel with Steer!
    rt.ingest_result(OperationResult::model_ok(
        mb1.runtime_incarnation,
        mb1.operation_id,
        thread_b.clone(),
        mb1.run_id,
        mb1.step_id,
        mb1.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "B done")),
    ))
    .expect("model b ok");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    assert_eq!(s7.operations.len(), 1);
    let ma2 = match &s7.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel A (ZERO RunTool for skipped t0!), got {other:?}"),
    };
    assert_eq!(ma2.thread_id, thread_a);
    assert_eq!(ma2.run_id, ma1.run_id);
    let results = extract_tool_results(&ma2.messages);
    assert_eq!(results.len(), 2);
    for (idx, cid) in [(0, "t0"), (1, "t1")] {
        assert_eq!(results[idx].0, ToolCallId::new(cid));
        assert!(results[idx].2);
        assert_eq!(results[idx].3, "none");
        assert_eq!(results[idx].4.as_deref(), Some("skipped_by_steer"));
    }
    assert_eq!(
        ma2.messages.last().unwrap().content,
        vec![ContentBlock::text(
            "actually abort both approved & pending tools"
        )]
    );
}

#[test]
fn follow_up_in_running_and_waiting_approval_never_interrupts_and_drains_fifo_one_by_one_on_tool_free_model_return()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-followup-fifo"));
    config.tools = vec![read_tool_spec("read_file"), write_tool_spec("shell")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "initial task",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 1, got {other:?}"),
    };

    // Model step 1 calls [t0 (read), t1 (shell -> RequireApproval)].
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "read_file".to_string(),
                arguments: json!({"path": "lib.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "cargo test"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("m1 ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0), got {other:?}"),
    };

    // Enqueue FollowUp #1 while in Running(AwaitAuthorize) -> MUST NOT cancel auth0 or interrupt!
    let fu1_cmd = CommandId::new("fu-1");
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        fu1_cmd.clone(),
        root.clone(),
        "follow-up 1: check clippy",
    )))
    .expect("admit follow_up 1");
    let s2b = rt.step(LogicalTime::from_millis(25)).expect("s2b");
    assert!(s2b.operations.is_empty(), "FollowUp must not cancel auth0");
    assert!(s2b.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Transient
            && ev.command_id.as_ref() == Some(&fu1_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(ev.payload, RuntimeEventPayload::FollowUpQueued)
    }));

    // t0 authorizes and runs normally.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "lib.rs"})).unwrap(),
    ))
    .expect("auth0 allow");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id,
        json!({"ok": true}),
    ))
    .expect("t0 ok");

    // t1 requests approval -> enters WaitingApproval.
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let auth1 = match &s4.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t1), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id,
        ToolAuthorizationDecision::require_approval(json!({"cmd": "cargo test"}), "pol-v1")
            .unwrap()
            .with_approval_timeout_ms(30_000),
    ))
    .expect("require approval t1");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let req1 = match &s5.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval(t1), got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Enqueue FollowUp #2 while in WaitingApproval -> MUST NOT exit approval or acquire slot!
    let fu2_cmd = CommandId::new("fu-2");
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        fu2_cmd.clone(),
        root.clone(),
        "follow-up 2: summarize",
    )))
    .expect("admit follow_up 2 in WaitingApproval");
    let s5b = rt.step(LogicalTime::from_millis(60)).expect("s5b");
    assert!(s5b.operations.is_empty());
    assert_eq!(s5b.next_wakeup, Some(req1.approval_deadline));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().pending_approvals.len(), 1);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    assert!(s5b.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&fu2_cmd)
            && matches!(ev.payload, RuntimeEventPayload::FollowUpQueued)
    }));

    // Approve t1 and finish it -> step 2 RunModel must NOT inject FollowUp yet (responding to tool results).
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-t1"),
        thread_id: root.clone(),
        runtime_incarnation: req1.runtime_incarnation,
        operation_id: req1.operation_id,
        call_id: req1.call_id,
        args_hash: req1.args_hash,
        policy_version: req1.policy_version,
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .expect("approve t1");
    let s6 = rt.step(LogicalTime::from_millis(70)).expect("s6");
    let run1 = match &s6.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t1), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id,
        json!({"exit_code": 0}),
    ))
    .expect("t1 ok");
    let s7 = rt.step(LogicalTime::from_millis(80)).expect("s7");
    let m2 = match &s7.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.messages.len(), 4); // User(p1), Assistant(t0,t1), Tool(t0), Tool(t1)

    // Model step 2 makes one more tool call t2 -> FollowUps still wait without interrupting!
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("t2"),
            name: "read_file".to_string(),
            arguments: json!({"path": "Cargo.toml"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m2 ok");
    let s8 = rt.step(LogicalTime::from_millis(90)).expect("s8");
    let auth2 = match &s8.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t2), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "Cargo.toml"})).unwrap(),
    ))
    .expect("auth2 allow");
    let s9 = rt.step(LogicalTime::from_millis(100)).expect("s9");
    let run2 = match &s9.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t2), got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run2.runtime_incarnation,
        run2.operation_id,
        root.clone(),
        run2.run_id,
        run2.step_id,
        run2.call_id,
        json!({"name": "agentkit"}),
    ))
    .expect("t2 ok");
    let s10 = rt.step(LogicalTime::from_millis(110)).expect("s10");
    let m3 = match &s10.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 3, got {other:?}"),
    };

    // Model step 3 returns text with NO tool calls -> pops ONLY FollowUp #1 FIFO on SAME RunId!
    rt.ingest_result(OperationResult::model_ok(
        m3.runtime_incarnation,
        m3.operation_id,
        root.clone(),
        m3.run_id,
        m3.step_id,
        m3.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "initial task done",
        )),
    ))
    .expect("m3 ok");
    let s11 = rt.step(LogicalTime::from_millis(120)).expect("s11");
    assert!(
        !s11.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::RunSettled { .. }))
    );
    assert!(s11.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&fu1_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(ev.payload, RuntimeEventPayload::FollowUpApplied { .. })
    }));
    let m4 = match &s11.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 4 for FollowUp #1, got {other:?}"),
    };
    assert_eq!(m4.run_id, RunId(1));
    assert_eq!(
        m4.messages.last().unwrap().content,
        vec![ContentBlock::text("follow-up 1: check clippy")]
    );
    // FollowUp #2 must NOT have been injected yet!
    assert!(
        !m4.messages
            .iter()
            .any(|m| m.content == vec![ContentBlock::text("follow-up 2: summarize")])
    );

    // Model step 4 (responding to FollowUp #1) returns text with NO tool calls -> pops FollowUp #2 FIFO!
    rt.ingest_result(OperationResult::model_ok(
        m4.runtime_incarnation,
        m4.operation_id,
        root.clone(),
        m4.run_id,
        m4.step_id,
        m4.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "clippy is clean",
        )),
    ))
    .expect("m4 ok");
    let s12 = rt.step(LogicalTime::from_millis(130)).expect("s12");
    assert!(s12.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Durable
            && ev.command_id.as_ref() == Some(&fu2_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(ev.payload, RuntimeEventPayload::FollowUpApplied { .. })
    }));
    let m5 = match &s12.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 5 for FollowUp #2, got {other:?}"),
    };
    assert_eq!(m5.run_id, RunId(1));
    assert_eq!(
        m5.messages.last().unwrap().content,
        vec![ContentBlock::text("follow-up 2: summarize")]
    );

    // Model step 5 returns final summary with NO tool calls -> queue empty -> RunSettled(Settled)!
    rt.ingest_result(OperationResult::model_ok(
        m5.runtime_incarnation,
        m5.operation_id,
        root.clone(),
        m5.run_id,
        m5.step_id,
        m5.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "all done summary",
        )),
    ))
    .expect("m5 ok");
    let s13 = rt.step(LogicalTime::from_millis(140)).expect("s13");
    assert!(s13.operations.is_empty());
    assert!(s13.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&prompt_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
}

#[test]
fn follow_up_same_tick_with_tool_free_model_result_is_not_dropped_and_continues_same_run() {
    let config = RuntimeConfig::new(SessionId::new("sess-followup-same-tick"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "question 1",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 1, got {other:?}"),
    };

    // Same tick: tool-free ModelResult AND FollowUp both arrive before step()!
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "answer 1")),
    ))
    .expect("m1 ok");
    let fu_cmd = CommandId::new("fu-same-tick");
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        fu_cmd.clone(),
        root.clone(),
        "question 2",
    )))
    .expect("follow_up admitted before step");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert!(
        !s2.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::RunSettled { .. })),
        "same-tick FollowUp must prevent premature RunSettled"
    );
    assert_eq!(s2.operations.len(), 1);
    let m2 = match &s2.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 2, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(m2.step_id, StepId(2));
    assert_eq!(m2.messages.len(), 3);
    assert_eq!(
        m2.messages[2].content,
        vec![ContentBlock::text("question 2")]
    );
}

#[test]
fn steer_takes_priority_over_queued_follow_ups_without_losing_follow_up_fifo_order() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-steer-plus-followup"));
    config.tools = vec![write_tool_spec("write_file")];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let prompt_cmd = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "do work",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 1, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("t0"),
                name: "write_file".to_string(),
                arguments: json!({"path": "a"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("t1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("m1 ok");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth0 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool(t0), got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth0.runtime_incarnation,
        auth0.operation_id,
        root.clone(),
        auth0.run_id,
        auth0.step_id,
        auth0.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "a"})).unwrap(),
    ))
    .expect("auth0 allow");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run0 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool(t0), got {other:?}"),
    };

    // Queue 2 FollowUps FIRST, then send a Steer while t0 is running!
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        CommandId::new("fu-1"),
        root.clone(),
        "follow-up first",
    )))
    .expect("fu-1");
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        CommandId::new("fu-2"),
        root.clone(),
        "follow-up second",
    )))
    .expect("fu-2");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-urgent"),
        root.clone(),
        "urgent steer now",
    )))
    .expect("steer");
    rt.step(LogicalTime::from_millis(40)).expect("s4");

    // Finish t0 -> t1 skipped_by_steer, ONLY Steer injected into step 2!
    rt.ingest_result(OperationResult::tool_ok(
        run0.runtime_incarnation,
        run0.operation_id,
        root.clone(),
        run0.run_id,
        run0.step_id,
        run0.call_id,
        json!({"done": "a"}),
    ))
    .expect("t0 ok");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let m2 = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 2 with Steer, got {other:?}"),
    };
    assert_eq!(m2.run_id, RunId(1));
    assert_eq!(
        m2.messages.last().unwrap().content,
        vec![ContentBlock::text("urgent steer now")]
    );

    // Step 2 returns tool-free -> FollowUp #1 drains!
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "steered ok")),
    ))
    .expect("m2 ok");
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let m3 = match &s6.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 3 with fu-1, got {other:?}"),
    };
    assert_eq!(m3.run_id, RunId(1));
    assert_eq!(
        m3.messages.last().unwrap().content,
        vec![ContentBlock::text("follow-up first")]
    );

    // Step 3 returns tool-free -> FollowUp #2 drains!
    rt.ingest_result(OperationResult::model_ok(
        m3.runtime_incarnation,
        m3.operation_id,
        root.clone(),
        m3.run_id,
        m3.step_id,
        m3.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "fu1 ok")),
    ))
    .expect("m3 ok");
    let s7 = rt.step(LogicalTime::from_millis(70)).expect("s7");
    let m4 = match &s7.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel 4 with fu-2, got {other:?}"),
    };
    assert_eq!(m4.run_id, RunId(1));
    assert_eq!(
        m4.messages.last().unwrap().content,
        vec![ContentBlock::text("follow-up second")]
    );

    // Step 4 returns tool-free -> finally settles RunId(1)!
    rt.ingest_result(OperationResult::model_ok(
        m4.runtime_incarnation,
        m4.operation_id,
        root.clone(),
        m4.run_id,
        m4.step_id,
        m4.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "fu2 ok")),
    ))
    .expect("m4 ok");
    let s8 = rt.step(LogicalTime::from_millis(80)).expect("s8");
    assert!(s8.operations.is_empty());
    assert!(s8.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&prompt_cmd)
            && ev.run_id == Some(RunId(1))
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. }
                }
            )
    }));
}

#[test]
fn edge_cases_same_tick_abort_authorize_require_approval_retry_wait_and_interrupting_tool_with_steer()
 {
    // Case A: Same-tick Abort beats Steer & FollowUp without resurrecting run or writing phantom user msgs.
    {
        let config = RuntimeConfig::new(SessionId::new("sess-edge-abort-steer"));
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "start",
        )))
        .expect("prompt");
        rt.step(LogicalTime::from_millis(10)).expect("s1");

        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("s1"),
            root.clone(),
            "steer",
        )))
        .expect("steer");
        rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("f1"),
            root.clone(),
            "followup",
        )))
        .expect("fu");
        rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
            command_id: CommandId::new("a1"),
            thread_id: root.clone(),
            reason: Some("stop all".to_string()),
        }))
        .expect("abort");

        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        assert!(s2.events.iter().any(|ev| {
            matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted { .. }
                }
            )
        }));
        let view = rt.inspect_thread(&root).unwrap();
        assert_eq!(view.status, ThreadStatus::Idle);
        assert_eq!(
            view.entry_count, 1,
            "no steer/followup appended after abort"
        );
    }

    // Case B: Same-tick AuthorizeToolResult(RequireApproval) + Steer skips without entering WaitingApproval.
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-edge-same-tick-auth-steer"));
        config.tools = vec![write_tool_spec("shell")];
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "run shell",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = match &s1.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "shell".to_string(),
                arguments: json!({"cmd": "rm"}),
                extra: BTreeMap::new(),
            }]),
        ))
        .expect("m1 ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let auth = match &s2.operations[0] {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        };

        // Same tick: RequireApproval arrives AND Steer arrives -> never emits RequestApproval!
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id,
            ToolAuthorizationDecision::require_approval(json!({"cmd": "rm"}), "pol-v1").unwrap(),
        ))
        .expect("require approval");
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-now"),
            root.clone(),
            "cancel rm",
        )))
        .expect("steer");

        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        assert!(
            !s3.operations
                .iter()
                .any(|op| matches!(op, Operation::RequestApproval(_))),
            "must not emit RequestApproval when steered in same tick"
        );
        assert!(matches!(s3.operations[0], Operation::RunModel(_)));
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::Running
        );
        assert!(
            rt.inspect_thread(&root)
                .unwrap()
                .pending_approvals
                .is_empty()
        );
    }

    // Case C: Steer & FollowUp during RetryWait respect backoff and inject cleanly on retry + completion.
    {
        let config = RuntimeConfig::new(SessionId::new("sess-edge-retry-wait"));
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "initial",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = match &s1.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        rt.ingest_result(OperationResult::model_err(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            OperationError::model(ModelFailureKind::RateLimited, "429"),
        ))
        .expect("rate limit");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let retry_at = s2.next_wakeup.expect("retry wakeup");
        assert_eq!(
            rt.inspect_thread(&root).unwrap().run_phase,
            Some(RunPhase::RetryWait)
        );

        // Steer and FollowUp arrive during RetryWait.
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-rw"),
            root.clone(),
            "steered during backoff",
        )))
        .expect("steer in RetryWait");
        rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("fu-rw"),
            root.clone(),
            "followup during backoff",
        )))
        .expect("fu in RetryWait");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        assert!(
            s3.operations.is_empty(),
            "must still respect backoff deadline"
        );

        // At exact retry_at deadline -> retry RunModel carries Steer immediately!
        let s4 = rt.step(retry_at).expect("s4");
        let m2 = match &s4.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected retry RunModel, got {other:?}"),
        };
        assert_eq!(m2.run_id, RunId(1));
        assert_eq!(m2.attempt, 2);
        assert_eq!(m2.messages.len(), 2);
        assert_eq!(
            m2.messages[1].content,
            vec![ContentBlock::text("steered during backoff")]
        );

        // Retry succeeds with no tool calls -> FollowUp drains on same RunId!
        rt.ingest_result(OperationResult::model_ok(
            m2.runtime_incarnation,
            m2.operation_id,
            root.clone(),
            m2.run_id,
            m2.step_id,
            m2.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "ok")),
        ))
        .expect("m2 ok");
        let s5 = rt.step(retry_at.saturating_add_millis(10)).expect("s5");
        let m3 = match &s5.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected FollowUp RunModel, got {other:?}"),
        };
        assert_eq!(m3.run_id, RunId(1));
        assert_eq!(
            m3.messages.last().unwrap().content,
            vec![ContentBlock::text("followup during backoff")]
        );
    }

    // Case D: Steer arriving while RunInterruptingTool is already running does not drop admitted Steer.
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-edge-interrupting-steer"));
        config.tools = vec![
            interrupting_tool_spec("ask_user"),
            read_tool_spec("read_file"),
        ];
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p1"),
            root.clone(),
            "clarify",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = match &s1.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!("expected RunModel, got {other:?}"),
        };
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![
                ToolCall {
                    call_id: ToolCallId::new("ask1"),
                    name: "ask_user".to_string(),
                    arguments: json!({"q": "env?"}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("read1"),
                    name: "read_file".to_string(),
                    arguments: json!({"path": "x"}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("m1 ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let auth0 = match &s2.operations[0] {
            Operation::AuthorizeTool(op) => op.clone(),
            other => panic!("expected AuthorizeTool, got {other:?}"),
        };
        rt.ingest_result(OperationResult::authorize_tool_ok(
            auth0.runtime_incarnation,
            auth0.operation_id,
            root.clone(),
            auth0.run_id,
            auth0.step_id,
            auth0.call_id,
            ToolAuthorizationDecision::allow(json!({"q": "env?"})).unwrap(),
        ))
        .expect("allow");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        let run0 = match &s3.operations[0] {
            Operation::RunTool(op) => op.clone(),
            other => panic!("expected RunTool(ask_user), got {other:?}"),
        };

        // Steer arrives while ask_user is running -> skips read1, waits for ask_user, then continues with Steer!
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-ask"),
            root.clone(),
            "use staging env directly",
        )))
        .expect("steer while ask_user running");
        rt.step(LogicalTime::from_millis(40)).expect("s4");

        rt.ingest_result(OperationResult::tool_ok(
            run0.runtime_incarnation,
            run0.operation_id,
            root.clone(),
            run0.run_id,
            run0.step_id,
            run0.call_id,
            json!({"asked": true}),
        ))
        .expect("ask_user ok");
        let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
        let m2 = match &s5.operations[0] {
            Operation::RunModel(op) => op.clone(),
            other => panic!(
                "expected RunModel with Steer instead of dropping into WaitingInput, got {other:?}"
            ),
        };
        assert_eq!(m2.run_id, RunId(1));
        let results = extract_tool_results(&m2.messages);
        assert_eq!(results.len(), 2);
        assert!(!results[0].2);
        assert_eq!(results[1].4.as_deref(), Some("skipped_by_steer"));
        assert_eq!(
            m2.messages.last().unwrap().content,
            vec![ContentBlock::text("use staging env directly")]
        );
    }
}
