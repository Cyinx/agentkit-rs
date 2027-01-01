//! Ticket 01: `UpdateSessionSurface` command/event, admission, command-id correlation and
//! deterministic replay, wire round-trip, and recovery with a new `RuntimeConfig`.

use std::collections::BTreeMap;

use agentkit_runtime_core::checkpoint::decode_checkpoint_envelope;
use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CloseThreadCommand, CommandId, CommandOutcome,
    ContentBlock, CoreError, DurabilityClass, EntryId, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationResult, PromptCommand, RecoveryPolicy, RunModelOperation, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload, SessionId,
    SetSystemPromptCommand, SystemPrompt, ThreadId, ThreadStatus, ToolAuthorizationMode, ToolCall,
    ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind, UpdateSessionSurfaceCommand,
    estimate_input_tokens,
};
use serde_json::json;

const CHECKPOINT_0_8_0: &[u8] = include_bytes!("fixtures/v3_0_8_0_checkpoint.json");

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn tool(name: &str, read_only: bool) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only,
        sequential: !read_only,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn surface_config(session: &str) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new(session));
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![tool("legacy_tool", false)];
    cfg.default_system_prompt = Some(SystemPrompt::new("old default prompt"));
    cfg
}

fn prompt(id: &str, thread: &ThreadId, text: &str) -> RuntimeCommand {
    RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(id),
        thread.clone(),
        text,
    ))
}

fn update(
    id: &str,
    thread: &ThreadId,
    tools: Vec<ToolSpec>,
    default_system_prompt: Option<SystemPrompt>,
    signature: &str,
) -> RuntimeCommand {
    RuntimeCommand::UpdateSessionSurface(UpdateSessionSurfaceCommand {
        command_id: CommandId::new(id),
        thread_id: thread.clone(),
        tools,
        default_system_prompt,
        signature: signature.to_string(),
    })
}

fn assistant_text(text: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text))
}

fn model_ok(op: &RunModelOperation, response: ModelResponse) -> OperationResult {
    OperationResult::model_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.run_id,
        op.step_id,
        op.attempt,
        false,
        response,
    )
}

fn run_model_for(step: &agentkit_runtime_core::StepOutput, thread: &ThreadId) -> RunModelOperation {
    step.operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected RunModel for {thread}, got {:?}", step.operations))
}

fn tool_names(tools: &[ToolSpec]) -> Vec<&str> {
    tools.iter().map(|t| t.name.as_str()).collect()
}

fn message_texts(messages: &[CanonicalMessage]) -> Vec<String> {
    messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn admitted_update_replaces_tools_and_default_prompt_and_preserves_history() {
    let mut rt = Runtime::new(surface_config("sess-surface"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(prompt("p1", &root, "first question"))
        .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let m1 = run_model_for(&s1, &root);
    assert_eq!(tool_names(&m1.tools), vec!["legacy_tool"]);
    assert_eq!(
        m1.system_prompt.as_ref().map(|sp| sp.content.as_str()),
        Some("old default prompt")
    );
    rt.ingest_result(model_ok(&m1, assistant_text("first answer")))
        .unwrap();
    rt.step(ms(20)).unwrap();

    let before_update = rt.inspect_thread(&root).unwrap();
    assert_eq!(before_update.status, ThreadStatus::Idle);
    assert_eq!(before_update.transcript.len(), 2);
    let transcript_before = before_update.transcript.clone();
    let leaf_before = before_update.leaf_id;
    let estimate_old = rt.context_estimate_tokens(&root).unwrap();

    let new_tools = vec![tool("read_file", true), tool("write_file", false)];
    let new_prompt = SystemPrompt::new("new default prompt v2");
    let ack = rt
        .ingest_command(update(
            "surface-1",
            &root,
            new_tools.clone(),
            Some(new_prompt.clone()),
            "sig-v2",
        ))
        .unwrap();
    assert_eq!(ack.command_id, CommandId::new("surface-1"));
    assert_eq!(ack.thread_id, root);

    let s2 = rt.step(ms(30)).unwrap();
    assert!(s2.state_changed);
    assert_eq!(
        s2.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("surface-1"),
            thread_id: root.clone(),
        }]
    );
    assert_eq!(s2.events.len(), 1);
    let event = &s2.events[0];
    assert_eq!(event.durability, DurabilityClass::Durable);
    assert_eq!(event.thread_id, root);
    assert_eq!(event.command_id, Some(CommandId::new("surface-1")));
    assert_eq!(event.run_id, None);
    assert_eq!(event.step_id, None);
    assert_eq!(
        event.payload,
        RuntimeEventPayload::SessionSurfaceUpdated {
            signature: "sig-v2".to_string(),
            tool_count: 2,
        }
    );

    // History, leaf, and the already-pinned thread prompt are untouched by a surface update.
    let after_update = rt.inspect_thread(&root).unwrap();
    assert_eq!(after_update.transcript, transcript_before);
    assert_eq!(after_update.leaf_id, leaf_before);
    assert_eq!(after_update.status, ThreadStatus::Idle);
    assert_eq!(
        after_update
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("old default prompt")
    );

    // RuntimeConfig is not part of the checkpoint: neither new tools, prompt, nor signature leak in.
    let checkpoint_json = serde_json::to_string(&rt.checkpoint_v3()).unwrap();
    assert!(!checkpoint_json.contains("read_file"));
    assert!(!checkpoint_json.contains("write_file"));
    assert!(!checkpoint_json.contains("new default prompt v2"));
    assert!(!checkpoint_json.contains("sig-v2"));

    // Context estimate immediately reflects the replaced tool list.
    let estimate_after_update = rt.context_estimate_tokens(&root).unwrap();
    assert_ne!(estimate_after_update, estimate_old);

    // New attached threads inherit the replaced default prompt.
    let fresh = rt
        .attach_thread(AttachThreadSpec::new(ThreadId::new("fresh-root")))
        .unwrap();
    assert_eq!(
        fresh.system_prompt.as_ref().map(|sp| sp.content.as_str()),
        Some("new default prompt v2")
    );

    // The next RunModel carries the new tools, the new user message, and preserved history.
    rt.ingest_command(prompt("p2", &root, "second question"))
        .unwrap();
    let s3 = rt.step(ms(40)).unwrap();
    let m2 = run_model_for(&s3, &root);
    assert_eq!(m2.tools, new_tools);
    let texts = message_texts(&m2.messages);
    assert!(texts.contains(&"first question".to_string()));
    assert!(texts.contains(&"first answer".to_string()));
    assert!(texts.contains(&"second question".to_string()));
    assert_eq!(
        rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&m2))
    );
    assert!(estimate_input_tokens(&m2) > estimate_after_update);
}

#[test]
fn session_surface_updated_event_is_durable_with_command_correlation_while_running() {
    let mut rt = Runtime::new(surface_config("sess-surface-event"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.ingest_command(prompt("p1", &root, "keep running"))
        .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    let m1 = run_model_for(&s1, &root);

    // Other thread statuses are admitted (only Closed is rejected).
    rt.ingest_command(update(
        "surface-running",
        &root,
        vec![tool("read_file", true)],
        Some(SystemPrompt::new("running default")),
        "sig-running",
    ))
    .unwrap();
    let s2 = rt.step(ms(20)).unwrap();
    assert!(s2.state_changed);
    assert_eq!(
        s2.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("surface-running"),
            thread_id: root.clone(),
        }]
    );
    assert_eq!(s2.events.len(), 1);
    let event = &s2.events[0];
    assert_eq!(event.durability, DurabilityClass::Durable);
    assert_eq!(event.thread_id, root);
    assert_eq!(event.command_id, Some(CommandId::new("surface-running")));
    assert_eq!(event.run_id, None);
    assert_eq!(event.step_id, None);
    assert!(matches!(
        &event.payload,
        RuntimeEventPayload::SessionSurfaceUpdated {
            signature,
            tool_count,
        } if signature == "sig-running" && *tool_count == 1
    ));

    // The active run is still able to finish normally.
    rt.ingest_result(model_ok(&m1, assistant_text("done")))
        .unwrap();
    let s3 = rt.step(ms(30)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(
        s3.events
            .iter()
            .any(|event| matches!(event.payload, RuntimeEventPayload::RunSettled { .. }))
    );
}

#[test]
fn admission_rejects_unknown_and_closed_threads() {
    let mut rt = Runtime::new(surface_config("sess-surface-admission"), ms(0)).unwrap();

    let missing = ThreadId::new("missing");
    let err = rt
        .ingest_command(update(
            "surface-missing",
            &missing,
            vec![tool("read_file", true)],
            None,
            "sig-missing",
        ))
        .expect_err("unknown thread must be rejected eagerly");
    assert_eq!(err, CoreError::ThreadNotFound { thread_id: missing });

    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-root"),
        thread_id: root.clone(),
    }))
    .unwrap();
    rt.step(ms(10)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Closed
    );

    let err = rt
        .ingest_command(update(
            "surface-closed",
            &root,
            vec![tool("read_file", true)],
            None,
            "sig-closed",
        ))
        .expect_err("closed thread must be rejected eagerly");
    assert_eq!(
        err,
        CoreError::ThreadClosed {
            thread_id: root,
            status: ThreadStatus::Closed,
        }
    );
}

#[test]
fn same_step_close_preempts_buffered_update_surface_as_rejected_without_mutating_config() {
    let mut rt = Runtime::new(surface_config("sess-surface-preempt"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    let other = ThreadId::new("other");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.attach_thread(AttachThreadSpec::new(other.clone()))
        .unwrap();

    rt.ingest_command(update(
        "surface-preempted",
        &root,
        vec![tool("read_file", true), tool("write_file", false)],
        Some(SystemPrompt::new("must not apply")),
        "sig-preempted",
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-root"),
        thread_id: root.clone(),
    }))
    .unwrap();

    let step = rt.step(ms(10)).unwrap();
    assert_eq!(
        step.command_outcomes,
        vec![
            CommandOutcome::Admitted {
                command_id: CommandId::new("close-root"),
                thread_id: root.clone(),
            },
            CommandOutcome::Rejected {
                command_id: CommandId::new("surface-preempted"),
                error: CoreError::ThreadClosed {
                    thread_id: root.clone(),
                    status: ThreadStatus::Closed,
                },
            },
        ]
    );
    assert!(
        !step.events.iter().any(|event| matches!(
            event.payload,
            RuntimeEventPayload::SessionSurfaceUpdated { .. }
        )),
        "rejected update must not emit SessionSurfaceUpdated"
    );

    // The rejected command did not mutate the in-memory config.
    rt.ingest_command(prompt("p-other", &other, "still old surface"))
        .unwrap();
    let next = rt.step(ms(20)).unwrap();
    let model = run_model_for(&next, &other);
    assert_eq!(tool_names(&model.tools), vec!["legacy_tool"]);
    let fresh = rt
        .attach_thread(AttachThreadSpec::new(ThreadId::new("fresh-after-reject")))
        .unwrap();
    assert_eq!(
        fresh.system_prompt.as_ref().map(|sp| sp.content.as_str()),
        Some("old default prompt")
    );
}

#[test]
fn update_with_none_default_prompt_clears_inherited_default() {
    let mut rt = Runtime::new(surface_config("sess-surface-none"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(update(
        "surface-none",
        &root,
        vec![tool("read_file", true)],
        None,
        "sig-none",
    ))
    .unwrap();
    let step = rt.step(ms(10)).unwrap();
    assert_eq!(
        step.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("surface-none"),
            thread_id: root,
        }]
    );

    let fresh = rt
        .attach_thread(AttachThreadSpec::new(ThreadId::new("fresh-root")))
        .unwrap();
    assert_eq!(fresh.system_prompt, None);
}

#[test]
fn updated_default_prompt_applies_to_fresh_spawned_children() {
    let mut cfg = RuntimeConfig::new(SessionId::new("sess-surface-spawn"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![tool("read_file", true)];
    cfg.default_system_prompt = Some(SystemPrompt::new("old spawn default"));
    let mut rt = Runtime::new(cfg, ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(update(
        "surface-spawn",
        &root,
        vec![tool("read_file", true)],
        Some(SystemPrompt::new("new spawn default")),
        "sig-spawn",
    ))
    .unwrap();
    rt.step(ms(10)).unwrap();

    rt.ingest_command(prompt("p-spawn", &root, "spawn a child"))
        .unwrap();
    let s1 = rt.step(ms(20)).unwrap();
    let m1 = run_model_for(&s1, &root);
    assert_eq!(
        m1.system_prompt.as_ref().map(|sp| sp.content.as_str()),
        Some("old spawn default")
    );

    let call = ToolCall {
        call_id: ToolCallId::new("call_spawn"),
        name: "spawn_agent".to_string(),
        arguments: json!({"mode": "fresh"}),
        extra: BTreeMap::new(),
    };
    let response = ModelResponse::from_message(CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![ContentBlock::ToolUse {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            extra: BTreeMap::new(),
        }],
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    });
    rt.ingest_result(model_ok(&m1, response)).unwrap();
    let s2 = rt.step(ms(30)).unwrap();
    assert_eq!(s2.new_threads.len(), 1);
    let child = s2.new_threads[0].thread_id.clone();
    let child_view = rt.inspect_thread(&child).unwrap();
    assert_eq!(
        child_view
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("new spawn default")
    );
}

#[test]
fn update_surface_and_set_system_prompt_compose_in_one_step() {
    let mut rt = Runtime::new(surface_config("sess-surface-compose"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(update(
        "surface-compose",
        &root,
        vec![tool("read_file", true), tool("write_file", false)],
        Some(SystemPrompt::new("new default")),
        "sig-compose",
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(
            CommandId::new("sp-compose"),
            root.clone(),
            "thread-specific prompt",
        ),
    ))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    assert_eq!(
        s1.command_outcomes,
        vec![
            CommandOutcome::Admitted {
                command_id: CommandId::new("surface-compose"),
                thread_id: root.clone(),
            },
            CommandOutcome::Admitted {
                command_id: CommandId::new("sp-compose"),
                thread_id: root.clone(),
            },
        ]
    );
    assert!(s1.events.iter().any(|event| matches!(
        event.payload,
        RuntimeEventPayload::SessionSurfaceUpdated { .. }
    )));
    assert!(s1.events.iter().any(|event| matches!(
        event.payload,
        RuntimeEventPayload::SystemPromptUpdated { .. }
    )));

    rt.ingest_command(prompt("p-compose", &root, "hello"))
        .unwrap();
    let s2 = rt.step(ms(20)).unwrap();
    let model = run_model_for(&s2, &root);
    assert_eq!(tool_names(&model.tools), vec!["read_file", "write_file"]);
    assert_eq!(
        model
            .system_prompt
            .as_ref()
            .map(|sp| (sp.content.as_str(), sp.version)),
        Some(("thread-specific prompt", 2))
    );
}

#[test]
fn command_id_correlation_serde_roundtrip_and_deterministic_replay() {
    let mut rt = Runtime::new(surface_config("sess-surface-replay"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    let tools_v1 = vec![tool("read_file", true), tool("write_file", false)];
    let prompt_v1 = Some(SystemPrompt::new("replay default v1"));
    rt.ingest_command(update(
        "surface-replay",
        &root,
        tools_v1.clone(),
        prompt_v1.clone(),
        "sig-replay-1",
    ))
    .unwrap();

    // Clone before the step: identical command stream must yield identical output and checkpoint.
    let mut clone = rt.clone();
    let out_a = rt.step(ms(10)).unwrap();
    let out_b = clone.step(ms(10)).unwrap();
    assert_eq!(out_a, out_b);
    assert_eq!(rt.checkpoint_v3(), clone.checkpoint_v3());
    assert_eq!(rt.inspect_graph(), clone.inspect_graph());

    assert_eq!(
        out_a.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("surface-replay"),
            thread_id: root.clone(),
        }]
    );
    assert_eq!(out_a.events.len(), 1);
    let event = &out_a.events[0];
    assert_eq!(event.command_id, Some(CommandId::new("surface-replay")));
    assert_eq!(event.thread_id, root);
    assert_eq!(
        event.payload,
        RuntimeEventPayload::SessionSurfaceUpdated {
            signature: "sig-replay-1".to_string(),
            tool_count: 2,
        }
    );

    // Lossless serde round-trip for the command and the durable event.
    let command = UpdateSessionSurfaceCommand {
        command_id: CommandId::new("surface-replay"),
        thread_id: root.clone(),
        tools: tools_v1,
        default_system_prompt: prompt_v1,
        signature: "sig-replay-1".to_string(),
    };
    let command_wire = serde_json::to_value(RuntimeCommand::UpdateSessionSurface(command.clone()))
        .expect("serialize update_session_surface");
    assert_eq!(command_wire["kind"], "update_session_surface");
    assert_eq!(command_wire["command_id"], "surface-replay");
    assert_eq!(command_wire["thread_id"], "root");
    assert_eq!(
        command_wire["signature"],
        serde_json::Value::String("sig-replay-1".to_string())
    );
    assert!(command_wire["default_system_prompt"].is_object());
    let decoded: RuntimeCommand =
        serde_json::from_value(command_wire.clone()).expect("deserialize update_session_surface");
    assert_eq!(decoded, RuntimeCommand::UpdateSessionSurface(command));

    let event_wire = serde_json::to_value(event).expect("serialize event");
    let decoded_event: RuntimeEvent =
        serde_json::from_value(event_wire.clone()).expect("deserialize event");
    assert_eq!(&decoded_event, event);
    assert_eq!(
        event_wire["payload"],
        json!({
            "event_type": "session_surface_updated",
            "signature": "sig-replay-1",
            "tool_count": 2
        })
    );
    assert!(event_wire["payload"]["tool_count"].is_u64());

    // Runtime does not deduplicate command ids internally; Host owns idempotency mapping.
    let tools_v2 = vec![tool("read_file", true)];
    rt.ingest_command(update(
        "surface-replay",
        &root,
        tools_v2,
        None,
        "sig-replay-2",
    ))
    .unwrap();
    let out_dup = rt.step(ms(20)).unwrap();
    assert_eq!(
        out_dup.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("surface-replay"),
            thread_id: root.clone(),
        }]
    );
    assert_eq!(out_dup.events.len(), 1);
    assert_eq!(
        out_dup.events[0].command_id,
        Some(CommandId::new("surface-replay"))
    );
    assert_eq!(
        out_dup.events[0].payload,
        RuntimeEventPayload::SessionSurfaceUpdated {
            signature: "sig-replay-2".to_string(),
            tool_count: 1,
        }
    );
}

fn compat_entries() -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    let root = ThreadId::new("root");
    let entries = vec![
        TranscriptEntry {
            entry_id: EntryId(1),
            parent_entry_id: None,
            logical_time: ms(100),
            run_id: Some(agentkit_runtime_core::RunId(1)),
            step_id: Some(agentkit_runtime_core::StepId(1)),
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::User,
                    content: vec![ContentBlock::Text {
                        text: "go".to_string(),
                        extra: BTreeMap::new(),
                    }],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
        TranscriptEntry {
            entry_id: EntryId(2),
            parent_entry_id: Some(EntryId(1)),
            logical_time: ms(100),
            run_id: Some(agentkit_runtime_core::RunId(1)),
            step_id: Some(agentkit_runtime_core::StepId(1)),
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::Assistant,
                    content: vec![
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("a"),
                            name: "write_seq".to_string(),
                            arguments: json!({"target": "a.txt"}),
                            extra: BTreeMap::new(),
                        },
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("b"),
                            name: "write_seq".to_string(),
                            arguments: json!({"target": "b.txt"}),
                            extra: BTreeMap::new(),
                        },
                    ],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
    ];
    BTreeMap::from([(root, entries)])
}

#[test]
fn recover_v3_with_updated_config_uses_new_tools_prompt_and_context_estimate() {
    let decoded = decode_checkpoint_envelope(3, CHECKPOINT_0_8_0).expect("decode 0.8.0 checkpoint");
    let entries = compat_entries();

    let mut updated_cfg = RuntimeConfig::new(SessionId::new("compat-080"));
    updated_cfg.tools = vec![tool("new_read", true), tool("new_write", false)];
    updated_cfg.default_system_prompt = Some(SystemPrompt::new("updated 0.10 default prompt"));

    let (mut rt, output) = Runtime::recover_v3(
        updated_cfg,
        decoded.checkpoint.clone(),
        entries,
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover 0.8.0 checkpoint with updated config");
    assert!(output.state_changed);
    assert_eq!(
        rt.inspect_thread(&ThreadId::new("root")).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Recovery itself does not persist RuntimeConfig into the checkpoint.
    let recovered_checkpoint = serde_json::to_string(&rt.checkpoint_v3()).unwrap();
    assert!(!recovered_checkpoint.contains("new_read"));
    assert!(!recovered_checkpoint.contains("new_write"));
    assert!(!recovered_checkpoint.contains("updated 0.10 default prompt"));

    // A newly attached thread inherits the updated default prompt supplied at recovery.
    let probe = ThreadId::new("probe-new");
    let probe_view = rt
        .attach_thread(AttachThreadSpec::new(probe.clone()))
        .unwrap();
    assert_eq!(
        probe_view
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("updated 0.10 default prompt")
    );

    rt.ingest_command(prompt("p-new", &probe, "use recovered config"))
        .unwrap();
    let step = rt.step(ms(210)).unwrap();
    let model = run_model_for(&step, &probe);
    assert_eq!(tool_names(&model.tools), vec!["new_read", "new_write"]);
    assert_eq!(
        model.system_prompt.as_ref().map(|sp| sp.content.as_str()),
        Some("updated 0.10 default prompt")
    );
    assert_eq!(
        rt.context_estimate_tokens(&probe),
        Some(estimate_input_tokens(&model))
    );
}

#[test]
fn recover_v3_with_old_config_keeps_0_8_0_fixture_behavior_unchanged() {
    let decoded = decode_checkpoint_envelope(3, CHECKPOINT_0_8_0).expect("decode 0.8.0 checkpoint");
    let entries = compat_entries();

    let mut old_cfg = RuntimeConfig::new(SessionId::new("compat-080"));
    old_cfg.tools = vec![tool("write_seq", false)];

    let (mut rt, output) = Runtime::recover_v3(
        old_cfg,
        decoded.checkpoint.clone(),
        entries.clone(),
        ms(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover 0.8.0 checkpoint with old config");
    assert!(output.state_changed);
    let recovered = rt.inspect_thread(&ThreadId::new("root")).unwrap();
    assert_eq!(recovered.status, ThreadStatus::WaitingApproval);
    assert_eq!(recovered.system_prompt, None);
    assert_eq!(recovered.transcript, entries[&ThreadId::new("root")]);
    assert!(
        output
            .operations
            .iter()
            .any(|operation| matches!(operation, Operation::RequestApproval(_)))
    );

    let probe = ThreadId::new("probe-old");
    let probe_view = rt
        .attach_thread(AttachThreadSpec::new(probe.clone()))
        .unwrap();
    assert_eq!(probe_view.system_prompt, None);

    rt.ingest_command(prompt("p-old", &probe, "old behavior"))
        .unwrap();
    let step = rt.step(ms(210)).unwrap();
    let model = run_model_for(&step, &probe);
    assert_eq!(tool_names(&model.tools), vec!["write_seq"]);
    assert_eq!(model.system_prompt, None);
    assert_eq!(
        rt.context_estimate_tokens(&probe),
        Some(estimate_input_tokens(&model))
    );
}

#[test]
fn recovered_checkpoint_uses_config_supplied_at_recovery_not_config_from_update() {
    let mut rt = Runtime::new(surface_config("sess-surface-recover-live"), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    let new_tools = vec![tool("read_file", true), tool("write_file", false)];
    rt.ingest_command(update(
        "surface-live",
        &root,
        new_tools.clone(),
        Some(SystemPrompt::new("live updated default")),
        "sig-live",
    ))
    .unwrap();
    rt.step(ms(10)).unwrap();

    let checkpoint = rt.checkpoint_v3();
    let entries = BTreeMap::new();

    // Recovery with a new RuntimeConfig uses that config for the next RunModel and estimate.
    let mut new_cfg = surface_config("sess-surface-recover-live");
    new_cfg.tools = new_tools.clone();
    new_cfg.default_system_prompt = Some(SystemPrompt::new("supplied recovery default"));
    let (mut new_rt, _) = Runtime::recover_v3(
        new_cfg,
        checkpoint.clone(),
        entries.clone(),
        ms(20),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    new_rt
        .ingest_command(prompt("p-new-cfg", &root, "new config"))
        .unwrap();
    let new_step = new_rt.step(ms(30)).unwrap();
    let new_model = run_model_for(&new_step, &root);
    assert_eq!(new_model.tools, new_tools);
    // The thread's pinned SystemPrompt comes from the checkpoint, not RuntimeConfig.
    assert_eq!(
        new_model
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("old default prompt")
    );
    assert_eq!(
        new_rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&new_model))
    );
    let probe_new = new_rt
        .attach_thread(AttachThreadSpec::new(ThreadId::new("probe-default")))
        .unwrap();
    assert_eq!(
        probe_new
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("supplied recovery default")
    );

    // Recovery with the old RuntimeConfig shows the update was never saved in the checkpoint.
    let old_cfg = surface_config("sess-surface-recover-live");
    let (mut old_rt, _) = Runtime::recover_v3(
        old_cfg,
        checkpoint,
        entries,
        ms(20),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    old_rt
        .ingest_command(prompt("p-old-cfg", &root, "old config"))
        .unwrap();
    let old_step = old_rt.step(ms(30)).unwrap();
    let old_model = run_model_for(&old_step, &root);
    assert_eq!(tool_names(&old_model.tools), vec!["legacy_tool"]);
    assert_eq!(
        old_model
            .system_prompt
            .as_ref()
            .map(|sp| sp.content.as_str()),
        Some("old default prompt")
    );
    assert_eq!(
        old_rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&old_model))
    );
}
