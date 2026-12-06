use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CloseAgentArgs, CloseThreadCommand, CommandId,
    ContentBlock, CoreError, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationError, OperationKind, OperationResult, PersistenceMode, PromptCommand,
    ResolveApprovalCommand, RunOutcome, RunPhase, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, SessionId, SetSystemPromptCommand, StorageFailureKind, TOOL_CLOSE_AGENT,
    TOOL_SPAWN_AGENT, TOOL_WAIT_AGENTS, ThreadId, ThreadStatus, ToolAuthorizationDecision,
    ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind,
    WaitCommand, WaitMode, WaitOutcomeStatus,
};
use serde_json::{Value, json};

fn read_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn write_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "write_file".to_string(),
        read_only: false,
        sequential: false,
        interrupts_run: false,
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

fn collab_config(session: &str) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new(session));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    cfg.tools = vec![read_tool_spec(), write_tool_spec()];
    cfg
}

fn find_tool_result_block<'a>(
    transcript: &'a [TranscriptEntry],
    call_id: &str,
) -> (&'a Value, bool, &'a BTreeMap<String, Value>) {
    for entry in transcript.iter().rev() {
        if let TranscriptEntryKind::Message { message } = &entry.kind
            && message.role == MessageRole::Tool
        {
            for block in &message.content {
                if let ContentBlock::ToolResult {
                    call_id: cid,
                    content,
                    is_error,
                    extra,
                } = block
                    && cid.as_str() == call_id
                {
                    return (content, *is_error, extra);
                }
            }
        }
    }
    panic!("missing tool_result for call_id `{call_id}`");
}

#[test]
fn close_agent_disabled_is_intercepted_without_authorize_or_run_tool() {
    let mut cfg = RuntimeConfig::new(SessionId::new("close-agent-disabled"));
    cfg.enable_collab_tools = false;
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    cfg.tools = vec![read_tool_spec()];

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut child_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Ephemeral);
    child_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(child_spec).unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "try close_agent while disabled",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert!(
        !m1.tools.iter().any(|t| t.name == TOOL_CLOSE_AGENT),
        "close_agent must not be exposed when enable_collab_tools == false"
    );

    let args = CloseAgentArgs {
        thread_id: child.clone(),
        reason: Some("disabled test".to_string()),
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
            call_id: ToolCallId::new("c_close_off"),
            name: TOOL_CLOSE_AGENT.to_string(),
            arguments: serde_json::to_value(&args).unwrap(),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert!(
        !s2.operations
            .iter()
            .any(|op| matches!(op, Operation::AuthorizeTool(_) | Operation::RunTool(_))),
        "close_agent must never emit AuthorizeTool or RunTool"
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Idle,
        "disabled close_agent must not close child"
    );
    let view = rt.inspect_thread(&root).unwrap();
    let (content, is_error, extra) = find_tool_result_block(&view.transcript, "c_close_off");
    assert!(is_error);
    assert_eq!(content["code"], "collab_tools_disabled");
    assert_eq!(extra["side_effect_status"], "none");
}

#[test]
fn close_agent_is_sequential_enforces_descendant_guard_closes_parent_before_child_and_frees_sub_slot()
 {
    let mut cfg = collab_config("close-agent-seq-guard");
    cfg.max_active_sub_runs = 1;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();

    let root = ThreadId::new("root");
    let other_root = ThreadId::new("other-root");
    let child_a = ThreadId::new("root/child-a");
    let grandchild = ThreadId::new("root/child-a/grandchild");
    let child_b = ThreadId::new("root/child-b");

    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        other_root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    for (tid, parent) in [
        (&child_a, &root),
        (&grandchild, &child_a),
        (&child_b, &root),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(parent.clone());
        rt.attach_thread(spec).unwrap();
    }

    // Start child_a (occupies the sole sub_run slot) and child_b (queued in AwaitingSlot).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-ca"),
        child_a.clone(),
        "run child_a",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-cb"),
        child_b.clone(),
        "wait for sub slot",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "test close_agent guards and sequential batch",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();

    let m_root = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .expect("root RunModel");
    let m_child_a = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child_a => Some(m.clone()),
            _ => None,
        })
        .expect("child_a RunModel");
    assert_eq!(
        rt.inspect_thread(&child_b).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot),
        "child_b must be queued in AwaitingSlot while child_a holds the sole sub slot"
    );
    assert!(
        m_root
            .tools
            .iter()
            .any(|t| t.name == TOOL_CLOSE_AGENT && t.sequential && !t.read_only),
        "enable_collab_tools must expose sequential close_agent tool"
    );

    // Also verify child_a cannot close its own parent (root), self, or sibling (child_b)!
    rt.ingest_result(OperationResult::model_ok(
        m_child_a.runtime_incarnation,
        m_child_a.operation_id,
        child_a.clone(),
        m_child_a.run_id,
        m_child_a.step_id,
        m_child_a.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("ca_close_parent"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "root"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("ca_close_self"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "root/child-a"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("ca_close_sibling"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "root/child-b"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("ca_close_unrelated"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "other-root"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("ca_close_missing"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "does-not-exist"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m_child_a_2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child_a => Some(m.clone()),
            _ => None,
        })
        .expect("child_a continues after guard rejections");

    let ca_view = rt.inspect_thread(&child_a).unwrap();
    for cid in [
        "ca_close_parent",
        "ca_close_self",
        "ca_close_sibling",
        "ca_close_unrelated",
    ] {
        let (val, is_err, extra) = find_tool_result_block(&ca_view.transcript, cid);
        assert!(is_err, "{cid} must fail descendant guard");
        assert_eq!(val["code"], "non_descendant_close_target");
        assert_eq!(extra["side_effect_status"], "none");
    }
    let (missing_val, missing_err, _) =
        find_tool_result_block(&ca_view.transcript, "ca_close_missing");
    assert!(missing_err);
    assert_eq!(missing_val["code"], "thread_not_found");

    // None of those targets were closed!
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        rt.inspect_thread(&child_a).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        rt.inspect_thread(&child_b).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        rt.inspect_thread(&other_root).unwrap().status,
        ThreadStatus::Idle
    );

    // Put grandchild into WaitingAgents or Running (Wait is valid without slot) or prompt grandchild
    // Actually give grandchild a standalone Wait? No, grandchild has no children. Let's have root run
    // mixed batch: [read_file, close_agent(child_a), read_file] — MUST execute strictly sequentially!
    rt.ingest_result(OperationResult::model_ok(
        m_root.runtime_incarnation,
        m_root.operation_id,
        root.clone(),
        m_root.run_id,
        m_root.step_id,
        m_root.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("r_read_1"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("r_close_ca"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "root/child-a", "reason": "done with subtree"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("r_read_2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    // Only call 0 (r_read_1) may be authorized! child_a is still Running, r_read_2 not authorized!
    assert_eq!(s3.operations.len(), 1);
    let auth1 = match &s3.operations[0] {
        Operation::AuthorizeTool(a) => a.clone(),
        other => panic!("expected AuthorizeTool for r_read_1, got {other:?}"),
    };
    assert_eq!(auth1.call_id, ToolCallId::new("r_read_1"));
    assert_eq!(
        rt.inspect_thread(&child_a).unwrap().status,
        ThreadStatus::Running
    );

    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth1.runtime_incarnation,
        auth1.operation_id,
        root.clone(),
        auth1.run_id,
        auth1.step_id,
        auth1.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "a.rs"})).unwrap(),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let run1 = match &s4.operations[0] {
        Operation::RunTool(r) => r.clone(),
        other => panic!("expected RunTool for r_read_1, got {other:?}"),
    };

    // Finish r_read_1 -> close_agent(child_a) intercepts in core:
    // 1. Aborts child_a (cancelling m_child_a_2) BEFORE closing grandchild!
    // 2. Frees sub_run slot -> child_b immediately acquires slot and emits RunModel in the SAME tick!
    // 3. Advances to call 2 (r_read_2) AuthorizeTool!
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id,
        json!({"ok": true}),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();

    assert_eq!(
        rt.inspect_thread(&child_a).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&grandchild).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&child_b).unwrap().run_phase,
        Some(RunPhase::AwaitModel),
        "freeing child_a's sub slot must immediately promote AwaitingSlot sibling child_b"
    );
    assert!(s5.operations.iter().any(|op| matches!(
        op,
        Operation::Cancel(c) if c.target_operation_id == m_child_a_2.operation_id
    )));
    assert!(s5.operations.iter().any(|op| matches!(
        op,
        Operation::RunModel(m) if m.thread_id == child_b
    )));
    assert!(s5.operations.iter().any(|op| matches!(
        op,
        Operation::AuthorizeTool(a) if a.call_id == ToolCallId::new("r_read_2")
    )));
    assert!(
        !s5.operations
            .iter()
            .any(|op| op.kind() == OperationKind::DeleteThread),
        "close_agent must never emit DeleteThread for normal threads"
    );

    // Verify strict parent-before-child event order: child_a RunSettled/ThreadClosed before grandchild ThreadClosed!
    let ca_run_settled_idx = s5
        .events
        .iter()
        .position(|e| {
            e.thread_id == child_a && matches!(e.payload, RuntimeEventPayload::RunSettled { .. })
        })
        .expect("child_a RunSettled");
    let ca_closed_idx = s5
        .events
        .iter()
        .position(|e| {
            e.thread_id == child_a && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
        })
        .expect("child_a ThreadClosed");
    let gc_closed_idx = s5
        .events
        .iter()
        .position(|e| {
            e.thread_id == grandchild && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
        })
        .expect("grandchild ThreadClosed");
    assert!(ca_run_settled_idx < ca_closed_idx);
    assert!(
        ca_closed_idx < gc_closed_idx,
        "parent (child_a) must close strictly before child (grandchild)"
    );

    // Finish r_read_2 -> root calls close_agent(child_a) AGAIN (already Closed) -> returns thread_closed error!
    let auth2 = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) if a.call_id == ToolCallId::new("r_read_2") => {
                Some(a.clone())
            }
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth2.runtime_incarnation,
        auth2.operation_id,
        root.clone(),
        auth2.run_id,
        auth2.step_id,
        auth2.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "b.rs"})).unwrap(),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();
    let run2 = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(r) => Some(r.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::tool_ok(
        run2.runtime_incarnation,
        run2.operation_id,
        root.clone(),
        run2.run_id,
        run2.step_id,
        run2.call_id,
        json!({"ok": true}),
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(70)).unwrap();
    let m_root_2 = s7
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::model_ok(
        m_root_2.runtime_incarnation,
        m_root_2.operation_id,
        root.clone(),
        m_root_2.run_id,
        m_root_2.step_id,
        m_root_2.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("r_close_again"),
            name: TOOL_CLOSE_AGENT.to_string(),
            arguments: json!({"thread_id": "root/child-a"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert!(
        !s8.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed)),
        "closing already-Closed descendant via close_agent must NOT emit duplicate ThreadClosed"
    );
    let root_view = rt.inspect_thread(&root).unwrap();
    let (again_val, again_err, again_extra) =
        find_tool_result_block(&root_view.transcript, "r_close_again");
    assert!(again_err);
    assert_eq!(again_val["code"], "thread_closed");
    assert_eq!(again_extra["side_effect_status"], "none");
}

#[test]
fn close_agent_followed_by_wait_agents_in_same_batch_awaits_closing_persist_before_waking() {
    let mut cfg = collab_config("close-then-wait-same-batch");
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();

    let root = ThreadId::new("root");
    let child = ThreadId::new("z-child");
    let grandchild = ThreadId::new("a-grandchild");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Durable);
    c_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(c_spec).unwrap();
    let mut gc_spec = AttachThreadSpec::new(grandchild.clone(), PersistenceMode::Durable);
    gc_spec.parent_thread_id = Some(child.clone());
    rt.attach_thread(gc_spec).unwrap();

    // Make both Durable child and grandchild dirty, and hold their initial persist in flight.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-c"),
        child.clone(),
        "dirty child",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-gc"),
        grandchild.clone(),
        "dirty gc",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "close child and wait",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_root = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();

    // Root returns [close_agent(child), wait_agents([child, grandchild])].
    rt.ingest_result(OperationResult::model_ok(
        m_root.runtime_incarnation,
        m_root.operation_id,
        root.clone(),
        m_root.run_id,
        m_root.step_id,
        m_root.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("c_close"),
                name: TOOL_CLOSE_AGENT.to_string(),
                arguments: json!({"thread_id": "z-child"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_wait"),
                name: TOOL_WAIT_AGENTS.to_string(),
                arguments: json!({"targets": ["z-child", "a-grandchild"], "mode": "all"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let _s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt.inspect_thread(&grandchild).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents,
        "wait_agents must NOT wake while child & grandchild are still in Closing"
    );

    // Ack p1 -> both child and grandchild converge to Closed in parent-before-child order
    // ("z-child" BEFORE "a-grandchild") and wake root!
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let closed_order: Vec<ThreadId> = s3
        .events
        .iter()
        .filter(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed))
        .map(|e| e.thread_id.clone())
        .collect();
    assert_eq!(
        closed_order,
        vec![child.clone(), grandchild.clone()],
        "PersistCommitBatch ack on Closing subtree must emit ThreadClosed parent-before-child"
    );
    assert!(s3.operations.iter().any(|op| matches!(
        op,
        Operation::RunModel(m) if m.thread_id == root
    )));
}

#[test]
fn external_close_thread_enforces_parent_before_child_across_three_levels_commits_final_batch_and_never_deletes_durable_history()
 {
    let mut cfg = collab_config("close-thread-pbc-durable");
    cfg.max_active_main_runs = 2;
    cfg.max_active_sub_runs = 4;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();

    // Deliberately choose lexicographically inverted IDs ("z-parent" > "m-child" > "a-grandchild")
    // to prove parent-before-child ordering comes from graph depth, not accidental string sorting!
    let parent = ThreadId::new("z-parent");
    let child = ThreadId::new("m-child");
    let grandchild = ThreadId::new("a-grandchild");

    rt.attach_thread(AttachThreadSpec::new(
        parent.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Durable);
    c_spec.parent_thread_id = Some(parent.clone());
    rt.attach_thread(c_spec).unwrap();
    let mut gc_spec = AttachThreadSpec::new(grandchild.clone(), PersistenceMode::Durable);
    gc_spec.parent_thread_id = Some(child.clone());
    rt.attach_thread(gc_spec).unwrap();

    // Start active runs on all 3 Durable threads.
    for (cmd_id, tid, text) in [
        ("p-parent", &parent, "parent work"),
        ("p-child", &child, "child work"),
        ("p-gc", &grandchild, "grandchild work"),
    ] {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(cmd_id),
            tid.clone(),
            text,
        )))
        .unwrap();
    }
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_parent = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == parent => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let m_child = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let m_gc = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == grandchild => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .unwrap();
    let _s2 = rt.step(LogicalTime::from_millis(15)).unwrap();

    // Have parent request a tool that enters WaitingApproval, while child & grandchild stay Running.
    rt.ingest_result(OperationResult::model_ok(
        m_parent.runtime_incarnation,
        m_parent.operation_id,
        parent.clone(),
        m_parent.run_id,
        m_parent.step_id,
        m_parent.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_write"),
            name: "write_file".to_string(),
            arguments: json!({"path": "out.txt"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let auth_p = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .unwrap();
    let p2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .unwrap();
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_p.runtime_incarnation,
        auth_p.operation_id,
        parent.clone(),
        auth_p.run_id,
        auth_p.step_id,
        auth_p.call_id,
        ToolAuthorizationDecision::require_approval(json!({"path": "out.txt"}), "pol-v1").unwrap(),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let p3 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id,
        p3.batch.checkpoint_id,
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(35)).unwrap();
    let req_app = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(r) => Some(r.clone()),
            _ => None,
        })
        .expect("parent RequestApproval");
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Also make child & grandchild dirty (each gets a SetSystemPrompt before close).
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-child"), child.clone(), "child prompt v1"),
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-gc"), grandchild.clone(), "gc prompt v1"),
    ))
    .unwrap();

    // Same tick as CloseThread(parent): also buffer ResolveApproval(parent) AND SetSystemPrompt(child)!
    // Both MUST be stopped/rejected because CloseThread stops admission first!
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-parent"),
        thread_id: parent.clone(),
    }))
    .unwrap();
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("late-approve"),
        thread_id: parent.clone(),
        runtime_incarnation: req_app.runtime_incarnation,
        operation_id: req_app.operation_id,
        call_id: req_app.call_id,
        args_hash: req_app.args_hash,
        policy_version: req_app.policy_version,
        decision: agentkit_runtime_core::ApprovalDecision::Approve,
        reason: None,
    }))
    .unwrap();

    let s6 = rt.step(LogicalTime::from_millis(40)).unwrap();

    // 1. Strict parent-before-child ordering in RunSettled & Cancel operations!
    let settled_order: Vec<ThreadId> = s6
        .events
        .iter()
        .filter_map(|e| match e.payload {
            RuntimeEventPayload::RunSettled { .. } => Some(e.thread_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        settled_order,
        vec![parent.clone(), child.clone(), grandchild.clone()],
        "RunSettled must fire strictly parent-before-child"
    );

    let cancel_targets: Vec<(ThreadId, agentkit_runtime_core::OperationId)> = s6
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::Cancel(c) => Some((c.thread_id.clone(), c.target_operation_id)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cancel_targets,
        vec![
            (child.clone(), m_child.operation_id),
            (grandchild.clone(), m_gc.operation_id),
        ],
        "Cancel operations must fire parent-before-child"
    );

    // 2. Same-tick SetSystemPrompt on child/grandchild MUST NOT have mutated closing threads!
    assert_eq!(rt.inspect_thread(&child).unwrap().system_prompt, None);
    assert_eq!(rt.inspect_thread(&grandchild).unwrap().system_prompt, None);
    assert!(s6.events.iter().any(|e| matches!(
        e.payload,
        RuntimeEventPayload::ApprovalResolutionRejected { .. }
    )));

    // 3. Admission is immediately stopped on all threads in the subtree.
    for tid in [&parent, &child, &grandchild] {
        assert!(matches!(
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("after-close"),
                tid.clone(),
                "must fail",
            ))),
            Err(CoreError::ThreadClosed { .. })
        ));
    }

    // 4. Parent is Closing (dirty from ApprovalResolved + aborted tool result); child & grandchild
    //    had no new dirty entries since p1 (SetSystemPrompt was blocked), so they converged or Closing.
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closing
    );
    assert!(
        !s6.operations
            .iter()
            .any(|op| op.kind() == OperationKind::DeleteThread),
        "CloseThread must NEVER emit DeleteThread for committed Durable threads"
    );

    // 5. Final PersistCommitBatch is emitted in Phase 6 -> ack converges parent to Closed!
    let final_persist = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("final PersistCommitBatch during Closing");
    rt.ingest_result(OperationResult::persist_ok(
        final_persist.runtime_incarnation,
        final_persist.operation_id,
        final_persist.thread_id,
        final_persist.batch.checkpoint_id,
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(50)).unwrap();

    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&grandchild).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(
        s7.events.iter().any(
            |e| e.thread_id == parent && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
        )
    );
    assert!(rt.uncommitted_dirty_cuts().is_empty());

    // Verify last_run_outcome was populated on closed running threads.
    assert!(matches!(
        rt.inspect_thread(&parent).unwrap().last_run_outcome,
        Some(RunOutcome::Aborted { .. })
    ));
    assert!(matches!(
        rt.inspect_thread(&child).unwrap().last_run_outcome,
        Some(RunOutcome::Aborted { .. })
    ));
    assert!(matches!(
        rt.inspect_thread(&grandchild).unwrap().last_run_outcome,
        Some(RunOutcome::Aborted { .. })
    ));

    // Verify Wait command on closed thread fails admission cleanly.
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: CommandId::new("wait-closed"),
            thread_id: parent,
            targets: vec![child],
            mode: WaitMode::All,
            timeout_ms: None,
        })),
        Err(CoreError::ThreadClosed { .. })
    ));
}

// ---------------------------------------------------------------------------
// Slice 2: Cross-tick OrphanCleanupPending & DeleteThread (CreateThread & ForkThread)
// ---------------------------------------------------------------------------

#[test]
fn cross_tick_create_thread_success_after_parent_close_emits_delete_thread_and_wakes_ancestor_into_full_slot_pool()
 {
    let mut cfg = collab_config("cross-tick-orphan-create");
    cfg.max_active_main_runs = 1;
    cfg.max_active_sub_runs = 4;
    cfg.max_depth = 3;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let grandparent = ThreadId::new("grandparent");
    let blocker_root = ThreadId::new("blocker-root");
    let parent = ThreadId::new("grandparent/parent");
    rt.attach_thread(AttachThreadSpec::new(
        grandparent.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        blocker_root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut parent_spec = AttachThreadSpec::new(parent.clone(), PersistenceMode::Durable);
    parent_spec.parent_thread_id = Some(grandparent.clone());
    rt.attach_thread(parent_spec).unwrap();

    // 1. Start parent -> calls spawn_agent(mode: fresh, persistence_mode: durable) -> CreateThread in flight!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-parent"),
        parent.clone(),
        "spawn durable child",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_parent = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == parent => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .unwrap();

    rt.ingest_result(OperationResult::model_ok(
        m_parent.runtime_incarnation,
        m_parent.operation_id,
        parent.clone(),
        m_parent.run_id,
        m_parent.step_id,
        m_parent.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_spawn_orphan"),
            name: TOOL_SPAWN_AGENT.to_string(),
            arguments: json!({
                "mode": "fresh",
                "persistence_mode": "durable",
                "task": "never should run after parent close"
            }),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let create_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CreateThread emitted for durable child");
    let child = create_op.thread_id.clone();
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::PendingCreate
    );
    if let Some(p2) = s2.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(25)).unwrap();
    }

    // 2. Have grandparent call wait_agents([child]) (releases main slot), then fill sole main slot with blocker_root!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-gp"),
        grandparent.clone(),
        "wait on grandchild",
    )))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let m_gp = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == grandparent => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    if let Some(p3) = s3.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p3.runtime_incarnation,
            p3.operation_id,
            p3.thread_id,
            p3.batch.checkpoint_id,
        ))
        .unwrap();
    }
    rt.ingest_result(OperationResult::model_ok(
        m_gp.runtime_incarnation,
        m_gp.operation_id,
        grandparent.clone(),
        m_gp.run_id,
        m_gp.step_id,
        m_gp.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_wait_gc"),
            name: TOOL_WAIT_AGENTS.to_string(),
            arguments: json!({"targets": [child.as_str()], "mode": "all"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&grandparent).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    if let Some(p4) = s4.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p4.runtime_incarnation,
            p4.operation_id,
            p4.thread_id,
            p4.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(45)).unwrap();
    }

    // Fill sole main slot with blocker_root.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-blocker"),
        blocker_root.clone(),
        "hold main slot",
    )))
    .unwrap();
    let _s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // 3. Close parent while child's CreateThread is STILL in flight!
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-parent-orphan"),
        thread_id: parent.clone(),
    }))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();

    // CRITICAL: Must NOT emit Cancel for CreateThread, child MUST enter OrphanCleanupPending,
    // grandparent MUST remain in WaitingAgents (OrphanCleanupPending is NOT wakeable!).
    assert!(
        !s6.operations.iter().any(|op| matches!(
            op,
            Operation::Cancel(c) if c.target_operation_id == create_op.operation_id
        )),
        "must NEVER Cancel in-flight durable CreateThread — retain tracking in OrphanCleanupPending!"
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt.inspect_thread(&grandparent).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-orphan"),
            child.clone(),
            "must fail on OrphanCleanupPending",
        ))),
        Err(CoreError::ThreadClosed {
            status: ThreadStatus::OrphanCleanupPending,
            ..
        })
    ));

    // Parent's final PersistCommitBatch commits -> parent becomes Closed, while child stays OrphanCleanupPending!
    let p_parent_close = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("parent final PersistCommitBatch");
    assert!(
        !p_parent_close
            .batch
            .dirty_cuts
            .iter()
            .any(|c| c.thread_id == child),
        "OrphanCleanupPending child must never appear in PersistCommitBatch dirty_cuts"
    );
    rt.ingest_result(OperationResult::persist_ok(
        p_parent_close.runtime_incarnation,
        p_parent_close.operation_id,
        p_parent_close.thread_id,
        p_parent_close.batch.checkpoint_id,
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(70)).unwrap();
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(
        s7.events.iter().any(
            |e| e.thread_id == parent && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
        )
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );

    // 4. CROSS-TICK (later tick after parent is already Closed!): CreateThread succeeds!
    // Runtime MUST NOT ignore it as Late; it MUST emit Operation::DeleteThread and stay OrphanCleanupPending!
    rt.ingest_result(OperationResult::create_thread_ok(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child.clone(),
    ))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert!(
        !s8.events.iter().any(|e| matches!(
            e.payload,
            RuntimeEventPayload::IgnoredOperationResult { .. }
        )),
        "CreateThread success for OrphanCleanupPending must NEVER be ignored as Late"
    );
    assert!(
        !s8.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::ThreadSpawned { .. })),
        "orphan must NOT emit ThreadSpawned"
    );
    assert!(
        !s8.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == child)),
        "orphan opening_task must NEVER start"
    );
    let delete_op = s8
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == child => Some(d.clone()),
            _ => None,
        })
        .expect("cross-tick CreateThread(Ok) on OrphanCleanupPending MUST emit DeleteThread");
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        rt.inspect_thread(&grandparent).unwrap().status,
        ThreadStatus::WaitingAgents,
        "grandparent must wait until DeleteThread completes and child settles to Closed"
    );

    // Duplicate CreateThread(Ok) arriving afterwards IS safely ignored as Duplicate.
    rt.ingest_result(OperationResult::create_thread_ok(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child.clone(),
    ))
    .unwrap();
    let s8_dup = rt.step(LogicalTime::from_millis(85)).unwrap();
    assert!(s8_dup.events.iter().any(|e| matches!(
        e.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_id,
            reason: IgnoredResultReason::Duplicate,
            ..
        } if operation_id == create_op.operation_id
    )));

    // 5. DeleteThread succeeds -> child converges to Closed, emits ThreadClosed, and wakes grandparent
    //    into AwaitingSlot (because blocker_root holds the sole main run slot)!
    rt.ingest_result(OperationResult::delete_thread_ok(
        delete_op.runtime_incarnation,
        delete_op.operation_id,
        child.clone(),
    ))
    .unwrap();
    let s9 = rt.step(LogicalTime::from_millis(90)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(
        s9.events
            .iter()
            .any(|e| e.thread_id == child && matches!(e.payload, RuntimeEventPayload::ThreadClosed))
    );
    assert!(s9.events.iter().any(|e| {
        e.thread_id == grandparent
            && matches!(
                &e.payload,
                RuntimeEventPayload::WaitCompleted { result, .. }
                    if result.status == WaitOutcomeStatus::Completed
                        && result.snapshots.len() == 1
                        && result.snapshots[0].thread_id == child
                        && result.snapshots[0].status == ThreadStatus::Closed
            )
    }));
    let gp_view = rt.inspect_thread(&grandparent).unwrap();
    assert_eq!(gp_view.status, ThreadStatus::Running);
    assert_eq!(
        gp_view.run_phase,
        Some(RunPhase::AwaitingSlot),
        "grandparent woken into full main slot pool must queue cleanly in AwaitingSlot"
    );
}

#[test]
fn cross_tick_fork_thread_success_triggers_delete_thread_and_create_or_fork_failure_converges_closed_without_delete()
 {
    let mut cfg = collab_config("cross-tick-fork-and-err");
    cfg.max_active_main_runs = 4;
    cfg.max_active_sub_runs = 4;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();

    // Parent A: Durable ForkThread succeeds cross-tick after parent close -> MUST emit DeleteThread!
    // Parent B: Durable ForkThread fails cross-tick after parent close -> Closed directly, ZERO DeleteThread!
    // Parent C: Durable CreateThread fails cross-tick after parent close -> Closed directly, ZERO DeleteThread!
    let p_a = ThreadId::new("parent-a");
    let p_b = ThreadId::new("parent-b");
    let p_c = ThreadId::new("parent-c");
    for p in [&p_a, &p_b, &p_c] {
        rt.attach_thread(AttachThreadSpec::new(p.clone(), PersistenceMode::Durable))
            .unwrap();
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("prompt-{p}")),
            p.clone(),
            "seed history",
        )))
        .unwrap();
    }
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let persist1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        persist1.runtime_incarnation,
        persist1.operation_id,
        persist1.thread_id,
        persist1.batch.checkpoint_id,
    ))
    .unwrap();

    let find_model = |ops: &[Operation], tid: &ThreadId| {
        ops.iter()
            .find_map(|op| match op {
                Operation::RunModel(m) if &m.thread_id == tid => Some(m.clone()),
                _ => None,
            })
            .unwrap()
    };
    let ma = find_model(&s1.operations, &p_a);
    let mb = find_model(&s1.operations, &p_b);
    let mc = find_model(&s1.operations, &p_c);

    // Feed spawn calls: Fork for A and B, Fresh for C.
    for (m, mode) in [(&ma, "fork"), (&mb, "fork"), (&mc, "fresh")] {
        rt.ingest_result(OperationResult::model_ok(
            m.runtime_incarnation,
            m.operation_id,
            m.thread_id.clone(),
            m.run_id,
            m.step_id,
            m.attempt,
            false,
            assistant_tool_calls(vec![ToolCall {
                call_id: ToolCallId::new(format!("call-{}", m.thread_id)),
                name: TOOL_SPAWN_AGENT.to_string(),
                arguments: json!({"mode": mode, "persistence_mode": "durable"}),
                extra: BTreeMap::new(),
            }]),
        ))
        .unwrap();
    }
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let fork_a = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::ForkThread(f) if f.source_thread_id == p_a => Some(f.clone()),
            _ => None,
        })
        .expect("ForkThread for parent-a");
    let fork_b = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::ForkThread(f) if f.source_thread_id == p_b => Some(f.clone()),
            _ => None,
        })
        .expect("ForkThread for parent-b");
    let create_c = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) if c.parent_thread_id.as_ref() == Some(&p_c) => {
                Some(c.clone())
            }
            _ => None,
        })
        .expect("CreateThread for parent-c");

    if let Some(p2) = s2.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(25)).unwrap();
    }

    // Close all 3 parents while ForkThread/CreateThread ops are still in flight!
    for p in [&p_a, &p_b, &p_c] {
        rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new(format!("close-{p}")),
            thread_id: p.clone(),
        }))
        .unwrap();
    }
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&fork_a.thread_id).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        rt.inspect_thread(&fork_b.thread_id).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        rt.inspect_thread(&create_c.thread_id).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    if let Some(p3) = s3.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p3.runtime_incarnation,
            p3.operation_id,
            p3.thread_id,
            p3.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(35)).unwrap();
    }

    // Cross-tick results: fork_a Ok, fork_b Err, create_c Err!
    rt.ingest_result(OperationResult::fork_thread_ok(
        fork_a.runtime_incarnation,
        fork_a.operation_id,
        fork_a.thread_id.clone(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::fork_thread_err(
        fork_b.runtime_incarnation,
        fork_b.operation_id,
        fork_b.thread_id.clone(),
        OperationError::storage(StorageFailureKind::Transient, "disk busy"),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::create_thread_err(
        create_c.runtime_incarnation,
        create_c.operation_id,
        create_c.thread_id.clone(),
        OperationError::storage(StorageFailureKind::PersistenceFailed, "disk full"),
    ))
    .unwrap();

    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();

    // ONLY fork_a gets Operation::DeleteThread; fork_b and create_c settle directly to Closed!
    let deletes: Vec<_> = s4
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::DeleteThread(d) => Some(d.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(deletes.len(), 1);
    assert_eq!(deletes[0].thread_id, fork_a.thread_id);
    assert_eq!(
        rt.inspect_thread(&fork_a.thread_id).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(
        rt.inspect_thread(&fork_b.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&create_c.thread_id).unwrap().status,
        ThreadStatus::Closed
    );

    // Complete DeleteThread for fork_a -> converges to Closed!
    rt.ingest_result(OperationResult::delete_thread_ok(
        deletes[0].runtime_incarnation,
        deletes[0].operation_id,
        fork_a.thread_id.clone(),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&fork_a.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(s5.events.iter().any(|e| {
        e.thread_id == fork_a.thread_id && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
    }));
}

#[test]
fn direct_close_on_pending_create_child_settles_surviving_parent_spawn_without_deadlock_and_retries_transient_delete()
 {
    let mut cfg = collab_config("direct-close-pending-create");
    cfg.max_persist_retries = 1;
    cfg.persist_retry_initial_backoff_ms = Some(50);
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "spawn durable child",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .unwrap();

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_spawn"),
            name: TOOL_SPAWN_AGENT.to_string(),
            arguments: json!({"mode": "fresh", "persistence_mode": "durable"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let create_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) => Some(c.clone()),
            _ => None,
        })
        .unwrap();
    let child = create_op.thread_id.clone();
    if let Some(p2) = s2.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(25)).unwrap();
    }

    // Close ONLY child directly while parent is alive and awaiting PendingChildCreate!
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-child-direct"),
        thread_id: child.clone(),
    }))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();

    // Child enters OrphanCleanupPending, AND surviving parent's spawn_agent settles with error & advances to next RunModel (zero deadlock!).
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert!(
        s3.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == root)),
        "surviving parent must NOT deadlock in PendingChildCreate when child is closed directly"
    );
    let root_view = rt.inspect_thread(&root).unwrap();
    let (res_val, is_err, res_extra) = find_tool_result_block(&root_view.transcript, "c_spawn");
    assert!(is_err);
    assert_eq!(res_val["code"], "thread_closed");
    assert_eq!(res_extra["side_effect_status"], "unknown");

    // Later CreateThread(Ok) arrives -> emits DeleteThread #1.
    rt.ingest_result(OperationResult::create_thread_ok(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child.clone(),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let del1 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == child => Some(d.clone()),
            _ => None,
        })
        .expect("DeleteThread attempt 1");

    // DeleteThread #1 fails transiently -> bounded retry scheduled at next_wakeup = 40 + 50 (or 50 + 50 = 100)!
    rt.ingest_result(OperationResult::delete_thread_err(
        del1.runtime_incarnation,
        del1.operation_id,
        child.clone(),
        OperationError::storage(StorageFailureKind::Transient, "sqlite busy"),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::OrphanCleanupPending
    );
    assert_eq!(s5.next_wakeup, Some(LogicalTime::from_millis(100)));

    // At retry_at (100ms), DeleteThread #2 is emitted -> succeeds -> child converges to Closed!
    let s6 = rt.step(LogicalTime::from_millis(100)).unwrap();
    let del2 = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == child => Some(d.clone()),
            _ => None,
        })
        .expect("DeleteThread retry attempt 2");
    assert_ne!(del2.operation_id, del1.operation_id);

    rt.ingest_result(OperationResult::delete_thread_ok(
        del2.runtime_incarnation,
        del2.operation_id,
        child.clone(),
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(110)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(s7.events.iter().any(|e| {
        e.thread_id == child && matches!(e.payload, RuntimeEventPayload::ThreadClosed)
    }));
}

// ---------------------------------------------------------------------------
// Slice 3: Same-tick CreateThread / ForkThread + CloseThread Collisions & Ancestor Waiter Wakeup
// ---------------------------------------------------------------------------

#[test]
fn same_tick_create_and_fork_success_colliding_with_parent_close_emit_delete_thread_and_wake_surviving_ancestor_waiter()
 {
    let mut cfg = collab_config("same-tick-create-fork-close");
    cfg.max_active_main_runs = 4;
    cfg.max_active_sub_runs = 4;
    cfg.max_depth = 3;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let gp_create = ThreadId::new("gp-create");
    let p_create = ThreadId::new("gp-create/parent");
    let gp_fork = ThreadId::new("gp-fork");
    let p_fork = ThreadId::new("gp-fork/parent");
    let gp_err = ThreadId::new("gp-err");
    let p_err = ThreadId::new("gp-err/parent");

    for (gp, p) in [
        (&gp_create, &p_create),
        (&gp_fork, &p_fork),
        (&gp_err, &p_err),
    ] {
        rt.attach_thread(AttachThreadSpec::new(gp.clone(), PersistenceMode::Durable))
            .unwrap();
        let mut p_spec = AttachThreadSpec::new(p.clone(), PersistenceMode::Durable);
        p_spec.parent_thread_id = Some(gp.clone());
        rt.attach_thread(p_spec).unwrap();

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("prompt-{p}")),
            p.clone(),
            "seed then spawn",
        )))
        .unwrap();
    }

    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    if let Some(p1) = s1.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id,
            p1.batch.checkpoint_id,
        ))
        .unwrap();
    }

    let find_model = |ops: &[Operation], tid: &ThreadId| {
        ops.iter()
            .find_map(|op| match op {
                Operation::RunModel(m) if &m.thread_id == tid => Some(m.clone()),
                _ => None,
            })
            .unwrap()
    };
    let m_c = find_model(&s1.operations, &p_create);
    let m_f = find_model(&s1.operations, &p_fork);
    let m_e = find_model(&s1.operations, &p_err);

    for (m, mode) in [(&m_c, "fresh"), (&m_f, "fork"), (&m_e, "fresh")] {
        rt.ingest_result(OperationResult::model_ok(
            m.runtime_incarnation,
            m.operation_id,
            m.thread_id.clone(),
            m.run_id,
            m.step_id,
            m.attempt,
            false,
            assistant_tool_calls(vec![ToolCall {
                call_id: ToolCallId::new(format!("spawn-{}", m.thread_id)),
                name: TOOL_SPAWN_AGENT.to_string(),
                arguments: json!({"mode": mode, "persistence_mode": "durable"}),
                extra: BTreeMap::new(),
            }]),
        ))
        .unwrap();
    }

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let create_ok_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) if c.parent_thread_id.as_ref() == Some(&p_create) => {
                Some(c.clone())
            }
            _ => None,
        })
        .expect("CreateThread for p_create");
    let fork_ok_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::ForkThread(f) if f.source_thread_id == p_fork => Some(f.clone()),
            _ => None,
        })
        .expect("ForkThread for p_fork");
    let create_err_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) if c.parent_thread_id.as_ref() == Some(&p_err) => {
                Some(c.clone())
            }
            _ => None,
        })
        .expect("CreateThread for p_err");

    if let Some(p2) = s2.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(25)).unwrap();
    }

    // Surviving grandparents enter WaitingAgents waiting on their PendingCreate descendants!
    // gp_create waits on [child_c], gp_fork waits on [p_fork, child_f] (WaitMode::All), gp_err waits on [child_e].
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-gp-create"),
        thread_id: gp_create.clone(),
        targets: vec![create_ok_op.thread_id.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-gp-fork"),
        thread_id: gp_fork.clone(),
        targets: vec![p_fork.clone(), fork_ok_op.thread_id.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-gp-err"),
        thread_id: gp_err.clone(),
        targets: vec![create_err_op.thread_id.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    if let Some(p3) = s3.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p3.runtime_incarnation,
            p3.operation_id,
            p3.thread_id,
            p3.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(35)).unwrap();
    }
    assert_eq!(
        rt.inspect_thread(&gp_create).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert_eq!(
        rt.inspect_thread(&gp_fork).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert_eq!(
        rt.inspect_thread(&gp_err).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // SAME-TICK COLLISION: deliberately ingest CreateThread/ForkThread results BEFORE CloseThread commands!
    // Phase 4 MUST apply CloseThread FIRST (transitioning children to OrphanCleanupPending),
    // then process CreateThread(Ok)/ForkThread(Ok) -> emit DeleteThread immediately in the same tick!
    rt.ingest_result(OperationResult::create_thread_ok(
        create_ok_op.runtime_incarnation,
        create_ok_op.operation_id,
        create_ok_op.thread_id.clone(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::fork_thread_ok(
        fork_ok_op.runtime_incarnation,
        fork_ok_op.operation_id,
        fork_ok_op.thread_id.clone(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::create_thread_err(
        create_err_op.runtime_incarnation,
        create_err_op.operation_id,
        create_err_op.thread_id.clone(),
        OperationError::storage(StorageFailureKind::PersistenceFailed, "disk error"),
    ))
    .unwrap();
    for (cid, p) in [
        ("close-pc", &p_create),
        ("close-pf", &p_fork),
        ("close-pe", &p_err),
    ] {
        rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new(cid),
            thread_id: p.clone(),
        }))
        .unwrap();
    }

    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();

    // 1. Both CreateThread(Ok) and ForkThread(Ok) triggered DeleteThread in the SAME tick!
    let del_create = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == create_ok_op.thread_id => Some(d.clone()),
            _ => None,
        })
        .expect("same-tick CreateThread(Ok) + CloseThread MUST emit DeleteThread");
    let del_fork = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == fork_ok_op.thread_id => Some(d.clone()),
            _ => None,
        })
        .expect("same-tick ForkThread(Ok) + CloseThread MUST emit DeleteThread");
    assert!(
        !s4.operations.iter().any(|op| matches!(
            op,
            Operation::DeleteThread(d) if d.thread_id == create_err_op.thread_id
        )),
        "same-tick CreateThread(Err) + CloseThread must NOT emit DeleteThread"
    );

    // 2. gp_err wakes IMMEDIATELY (create failed -> child Closed directly),
    //    while gp_create & gp_fork stay WaitingAgents until DeleteThread & Closing Persist complete!
    assert_eq!(
        rt.inspect_thread(&create_err_op.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&gp_err).unwrap().status,
        ThreadStatus::Idle,
        "gp_err must wake immediately when failed creation converges directly to Closed"
    );
    assert!(s4.events.iter().any(|e| {
        e.thread_id == gp_err
            && matches!(
                &e.payload,
                RuntimeEventPayload::WaitCompleted { result, .. }
                    if result.status == WaitOutcomeStatus::Completed
                        && result.snapshots[0].thread_id == create_err_op.thread_id
                        && result.snapshots[0].status == ThreadStatus::Closed
            )
    }));
    assert_eq!(
        rt.inspect_thread(&gp_create).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert_eq!(
        rt.inspect_thread(&gp_fork).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // 3. Complete final PersistCommitBatch for closing parents FIRST:
    //    p_fork becomes Closed, but gp_fork waits on [p_fork, fork_child] so gp_fork STILL waits!
    let p_close = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("closing parents PersistCommitBatch");
    rt.ingest_result(OperationResult::persist_ok(
        p_close.runtime_incarnation,
        p_close.operation_id,
        p_close.thread_id,
        p_close.batch.checkpoint_id,
    ))
    .unwrap();
    let _s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&p_fork).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&gp_fork).unwrap().status,
        ThreadStatus::WaitingAgents,
        "WaitMode::All on [p_fork, fork_child] must NOT wake until fork_child DeleteThread finishes"
    );

    // 4. Complete DeleteThread for both orphans -> BOTH gp_create and gp_fork wake cleanly!
    rt.ingest_result(OperationResult::delete_thread_ok(
        del_create.runtime_incarnation,
        del_create.operation_id,
        create_ok_op.thread_id.clone(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::delete_thread_ok(
        del_fork.runtime_incarnation,
        del_fork.operation_id,
        fork_ok_op.thread_id.clone(),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();

    assert_eq!(
        rt.inspect_thread(&create_ok_op.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&fork_ok_op.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&gp_create).unwrap().status,
        ThreadStatus::Idle
    );
    assert_eq!(
        rt.inspect_thread(&gp_fork).unwrap().status,
        ThreadStatus::Idle
    );
    assert!(s6.events.iter().any(|e| {
        e.thread_id == gp_create
            && matches!(
                &e.payload,
                RuntimeEventPayload::WaitCompleted { result, .. }
                    if result.status == WaitOutcomeStatus::Completed
                        && result.snapshots[0].thread_id == create_ok_op.thread_id
                        && result.snapshots[0].status == ThreadStatus::Closed
            )
    }));
    assert!(s6.events.iter().any(|e| {
        e.thread_id == gp_fork
            && matches!(
                &e.payload,
                RuntimeEventPayload::WaitCompleted { result, .. }
                    if result.status == WaitOutcomeStatus::Completed
                        && result.snapshots.len() == 2
                        && result.snapshots[0].thread_id == p_fork
                        && result.snapshots[0].status == ThreadStatus::Closed
                        && result.snapshots[1].thread_id == fork_ok_op.thread_id
                        && result.snapshots[1].status == ThreadStatus::Closed
            )
    }));
}

// ---------------------------------------------------------------------------
// Slice 4: Bounded Closing Persistence Fallback & DeleteThread Edge Convergence
// ---------------------------------------------------------------------------

#[test]
fn closing_persist_retry_exhaustion_converges_to_closed_parent_before_child_and_preserves_uncommitted_watermarks()
 {
    let mut cfg = collab_config("closing-persist-exhaustion");
    cfg.max_persist_retries = 2;
    cfg.persist_retry_initial_backoff_ms = Some(50);
    cfg.persist_retry_max_backoff_ms = Some(500);

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let gp = ThreadId::new("gp");
    let parent = ThreadId::new("z-parent");
    let child = ThreadId::new("a-child");

    rt.attach_thread(AttachThreadSpec::new(
        gp.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut p_spec = AttachThreadSpec::new(parent.clone(), PersistenceMode::Durable);
    p_spec.parent_thread_id = Some(gp.clone());
    rt.attach_thread(p_spec).unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Durable);
    c_spec.parent_thread_id = Some(parent.clone());
    rt.attach_thread(c_spec).unwrap();

    // Make both Durable threads dirty via Prompt, then hold PersistCommitBatch attempt 1.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-parent"),
        parent.clone(),
        "dirty parent",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child"),
        child.clone(),
        "dirty child",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let persist1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("initial PersistCommitBatch");

    // Surviving grandparent waits on [parent, child].
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-gp"),
        thread_id: gp.clone(),
        targets: vec![parent.clone(), child.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    let _s1b = rt.step(LogicalTime::from_millis(15)).unwrap();
    assert_eq!(
        rt.inspect_thread(&gp).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // Close parent -> both parent and child enter Closing!
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-z"),
        thread_id: parent.clone(),
    }))
    .unwrap();
    let _s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closing
    );

    // Fail persist attempt 1 (transient) -> schedules retry 1 at 25 + 50 = 75ms.
    rt.ingest_result(OperationResult::persist_err(
        persist1.runtime_incarnation,
        persist1.operation_id,
        persist1.thread_id,
        persist1.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "disk busy #1"),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(25)).unwrap();
    assert_eq!(s3.next_wakeup, Some(LogicalTime::from_millis(75)));
    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closing
    );

    // Attempt 2 at 75ms -> fail transiently -> retry 2 at 80 + 100 = 180ms.
    let s4 = rt.step(LogicalTime::from_millis(75)).unwrap();
    let persist2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("retry PersistCommitBatch #2");
    rt.ingest_result(OperationResult::persist_err(
        persist2.runtime_incarnation,
        persist2.operation_id,
        persist2.thread_id,
        persist2.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "disk busy #2"),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert_eq!(s5.next_wakeup, Some(LogicalTime::from_millis(180)));

    // Attempt 3 at 180ms -> fail transiently -> exceeds max_persist_retries (2)!
    // Both Closing threads MUST converge to Closed in strict parent-before-child order!
    let s6 = rt.step(LogicalTime::from_millis(180)).unwrap();
    let persist3 = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("retry PersistCommitBatch #3");
    rt.ingest_result(OperationResult::persist_err(
        persist3.runtime_incarnation,
        persist3.operation_id,
        persist3.thread_id,
        persist3.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "disk busy #3"),
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(190)).unwrap();

    assert_eq!(
        rt.inspect_thread(&parent).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Closed
    );
    let closed_order: Vec<ThreadId> = s7
        .events
        .iter()
        .filter(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed))
        .map(|e| e.thread_id.clone())
        .collect();
    assert_eq!(
        closed_order,
        vec![parent.clone(), child.clone()],
        "Closing convergence on persist exhaustion MUST emit ThreadClosed parent-before-child"
    );

    // Grandparent wakes up cleanly!
    assert_eq!(rt.inspect_thread(&gp).unwrap().status, ThreadStatus::Idle);
    assert!(s7.events.iter().any(|e| {
        e.thread_id == gp && matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. })
    }));

    // Uncommitted watermarks remain HONESTLY exposed (leaf_id != persisted_watermark, dirty cuts present),
    // and next step does NOT loop emitting infinite PersistCommitBatch retries!
    let p_view = rt.inspect_thread(&parent).unwrap();
    assert!(p_view.leaf_id.is_some());
    assert_eq!(p_view.persisted_watermark, None);
    let c_view = rt.inspect_thread(&child).unwrap();
    assert!(c_view.leaf_id.is_some());
    assert_eq!(c_view.persisted_watermark, None);
    assert_eq!(rt.uncommitted_dirty_cuts().len(), 2);

    let s8 = rt.step(LogicalTime::from_millis(500)).unwrap();
    assert!(s8.operations.is_empty());
    assert_eq!(s8.next_wakeup, None);
}

#[test]
fn closing_persist_timeout_ms_and_converge_closing_threads_bound_hung_persist_and_honestly_preserve_watermarks()
 {
    // Part A: RuntimeConfig::closing_persist_timeout_ms converges Closing -> Closed at exact now == deadline
    // even if PersistCommitBatch is hung, while honestly updating persisted_watermark if hung persist finishes later.
    let mut cfg = RuntimeConfig::new(SessionId::new("closing-deadline-bound"));
    cfg.closing_persist_timeout_ms = Some(200);
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "dirty prompt",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let hung_persist = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("hung PersistCommitBatch");

    // Close root at t=20 -> enters Closing with closing_deadline = 220ms.
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cl-timeout"),
        thread_id: root.clone(),
    }))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(220)));

    // At t=219 (1ms before deadline), still Closing.
    let _s3 = rt.step(LogicalTime::from_millis(219)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Closing
    );

    // At exact t=220 (now == deadline), converges to Closed while preserving uncommitted watermark!
    let s4 = rt.step(LogicalTime::from_millis(220)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        s4.events
            .iter()
            .filter(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed))
            .count(),
        1
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().persisted_watermark, None);
    assert_eq!(rt.uncommitted_dirty_cuts().len(), 1);

    // If hung persist eventually completes Ok later at t=250, watermark updates honestly with ZERO duplicate ThreadClosed!
    rt.ingest_result(OperationResult::persist_ok(
        hung_persist.runtime_incarnation,
        hung_persist.operation_id,
        hung_persist.thread_id,
        hung_persist.batch.checkpoint_id,
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(250)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().persisted_watermark,
        rt.inspect_thread(&root).unwrap().leaf_id
    );
    assert!(rt.uncommitted_dirty_cuts().is_empty());
    assert!(
        !s5.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed)),
        "late persist ack on already-Closed thread must NOT emit duplicate ThreadClosed"
    );

    // Part B: RuntimeCommand::ConvergeClosingThreads driven via ingest_command + step(logical_time)
    // converges Closing threads parent-before-child on forced shutdown!
    let cfg_b = RuntimeConfig::new(SessionId::new("converge-closing-forced"));
    let mut rt_b = Runtime::new(cfg_b, LogicalTime::from_millis(0)).unwrap();
    let gp = ThreadId::new("gp");
    let z_parent = ThreadId::new("z-parent");
    let a_child = ThreadId::new("a-child");
    rt_b.attach_thread(AttachThreadSpec::new(
        gp.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut zp_spec = AttachThreadSpec::new(z_parent.clone(), PersistenceMode::Durable);
    zp_spec.parent_thread_id = Some(gp.clone());
    rt_b.attach_thread(zp_spec).unwrap();
    let mut ac_spec = AttachThreadSpec::new(a_child.clone(), PersistenceMode::Durable);
    ac_spec.parent_thread_id = Some(z_parent.clone());
    rt_b.attach_thread(ac_spec).unwrap();

    rt_b.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-zp"),
        z_parent.clone(),
        "uncommitted parent",
    )))
    .unwrap();
    rt_b.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-ac"),
        a_child.clone(),
        "uncommitted child",
    )))
    .unwrap();
    let _b1 = rt_b.step(LogicalTime::from_millis(10)).unwrap();
    rt_b.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-gp-b"),
        thread_id: gp.clone(),
        targets: vec![z_parent.clone(), a_child.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    let _b2 = rt_b.step(LogicalTime::from_millis(15)).unwrap();
    rt_b.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cl-zp"),
        thread_id: z_parent.clone(),
    }))
    .unwrap();
    let _b3 = rt_b.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt_b.inspect_thread(&z_parent).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(
        rt_b.inspect_thread(&a_child).unwrap().status,
        ThreadStatus::Closing
    );

    // Buffering ConvergeClosingThreads does NOT advance state until step(logical_time)!
    rt_b.ingest_command(RuntimeCommand::ConvergeClosingThreads(
        agentkit_runtime_core::ConvergeClosingThreadsCommand {
            command_id: CommandId::new("converge-forced"),
        },
    ))
    .unwrap();
    assert_eq!(
        rt_b.inspect_thread(&z_parent).unwrap().status,
        ThreadStatus::Closing,
        "ingest_command must only buffer without advancing state"
    );

    // Non-monotonic time rejected cleanly by sole step() entry with zero state mutation!
    assert!(matches!(
        rt_b.step(LogicalTime::from_millis(19)),
        Err(CoreError::NonMonotonicTime { .. })
    ));
    assert_eq!(
        rt_b.inspect_thread(&z_parent).unwrap().status,
        ThreadStatus::Closing
    );

    let b4 = rt_b.step(LogicalTime::from_millis(25)).unwrap();
    let closed_ids: Vec<ThreadId> = b4
        .events
        .iter()
        .filter(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed))
        .map(|e| e.thread_id.clone())
        .collect();
    assert_eq!(closed_ids, vec![z_parent.clone(), a_child.clone()]);
    assert_eq!(
        rt_b.inspect_thread(&z_parent).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt_b.inspect_thread(&a_child).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(rt_b.inspect_thread(&gp).unwrap().status, ThreadStatus::Idle);
    assert_eq!(rt_b.uncommitted_dirty_cuts().len(), 2);
}

#[test]
fn delete_thread_not_found_retry_exhaustion_and_stale_owner_epoch_all_converge_cleanly() {
    let mut cfg = collab_config("delete-thread-edges");
    cfg.max_persist_retries = 0; // 0 retries: first transient failure converges immediately!
    cfg.max_active_main_runs = 4;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let p_nf = ThreadId::new("p-not-found");
    let p_ex = ThreadId::new("p-exhausted");
    let p_fe = ThreadId::new("p-fenced");

    for p in [&p_nf, &p_ex, &p_fe] {
        rt.attach_thread(AttachThreadSpec::new(p.clone(), PersistenceMode::Durable))
            .unwrap();
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("pr-{p}")),
            p.clone(),
            "spawn durable",
        )))
        .unwrap();
    }
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    if let Some(p1) = s1.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id,
            p1.batch.checkpoint_id,
        ))
        .unwrap();
    }
    for op in &s1.operations {
        if let Operation::RunModel(m) = op {
            rt.ingest_result(OperationResult::model_ok(
                m.runtime_incarnation,
                m.operation_id,
                m.thread_id.clone(),
                m.run_id,
                m.step_id,
                m.attempt,
                false,
                assistant_tool_calls(vec![ToolCall {
                    call_id: ToolCallId::new(format!("sp-{}", m.thread_id)),
                    name: TOOL_SPAWN_AGENT.to_string(),
                    arguments: json!({"mode": "fresh", "persistence_mode": "durable"}),
                    extra: BTreeMap::new(),
                }]),
            ))
            .unwrap();
        }
    }
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let find_create = |parent: &ThreadId| {
        s2.operations
            .iter()
            .find_map(|op| match op {
                Operation::CreateThread(c) if c.parent_thread_id.as_ref() == Some(parent) => {
                    Some(c.clone())
                }
                _ => None,
            })
            .unwrap()
    };
    let c_nf = find_create(&p_nf);
    let c_ex = find_create(&p_ex);
    let c_fe = find_create(&p_fe);

    // Close all 3 parents -> children enter OrphanCleanupPending; then feed CreateThread(Ok) on next tick.
    for p in [&p_nf, &p_ex, &p_fe] {
        rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new(format!("cl-{p}")),
            thread_id: p.clone(),
        }))
        .unwrap();
    }
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    if let Some(p3) = s3.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p3.runtime_incarnation,
            p3.operation_id,
            p3.thread_id,
            p3.batch.checkpoint_id,
        ))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(35)).unwrap();
    }

    for c in [&c_nf, &c_ex, &c_fe] {
        rt.ingest_result(OperationResult::create_thread_ok(
            c.runtime_incarnation,
            c.operation_id,
            c.thread_id.clone(),
        ))
        .unwrap();
    }
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let find_del = |tid: &ThreadId| {
        s4.operations
            .iter()
            .find_map(|op| match op {
                Operation::DeleteThread(d) if &d.thread_id == tid => Some(d.clone()),
                _ => None,
            })
            .unwrap()
    };
    let d_nf = find_del(&c_nf.thread_id);
    let d_ex = find_del(&c_ex.thread_id);
    let d_fe = find_del(&c_fe.thread_id);

    // 1. NotFound -> idempotently Closed; Transient past cap (max_persist_retries=0) -> bounded Closed!
    rt.ingest_result(OperationResult::delete_thread_err(
        d_nf.runtime_incarnation,
        d_nf.operation_id,
        c_nf.thread_id.clone(),
        OperationError::storage(StorageFailureKind::NotFound, "already deleted"),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::delete_thread_err(
        d_ex.runtime_incarnation,
        d_ex.operation_id,
        c_ex.thread_id.clone(),
        OperationError::storage(StorageFailureKind::Transient, "disk error"),
    ))
    .unwrap();
    let _s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&c_nf.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        rt.inspect_thread(&c_ex.thread_id).unwrap().status,
        ThreadStatus::Closed
    );

    // 2. StaleOwnerEpoch on DeleteThread -> OwnerFenced + converges remaining OrphanCleanupPending -> Closed!
    rt.ingest_result(OperationResult::delete_thread_err(
        d_fe.runtime_incarnation,
        d_fe.operation_id,
        c_fe.thread_id.clone(),
        OperationError::storage(StorageFailureKind::StaleOwnerEpoch, "fenced lease"),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();
    assert!(rt.inspect_graph().owner_fenced);
    assert!(
        s6.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::OwnerFenced { .. }))
    );
    assert_eq!(
        rt.inspect_thread(&c_fe.thread_id).unwrap().status,
        ThreadStatus::Closed
    );
}
