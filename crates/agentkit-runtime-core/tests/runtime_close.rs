use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CloseAgentArgs, CloseThreadCommand, CommandId,
    ContentBlock, CoreError, LogicalTime, MessageRole, ModelResponse, Operation, OperationResult,
    PromptCommand, ResolveApprovalCommand, RunOutcome, RunPhase, Runtime, RuntimeCommand,
    RuntimeConfig, RuntimeEventPayload, SessionId, SetSystemPromptCommand, TOOL_CLOSE_AGENT,
    ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolAuthorizationMode, ToolCall, ToolCallId,
    ToolSpec, TranscriptEntry, TranscriptEntryKind, WaitCommand, WaitMode,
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
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let mut child_spec = AttachThreadSpec::new(child.clone());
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

    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.attach_thread(AttachThreadSpec::new(other_root.clone()))
        .unwrap();
    for (tid, parent) in [
        (&child_a, &root),
        (&grandchild, &child_a),
        (&child_b, &root),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone());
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

    // Root runs a mixed batch: [read_file, close_agent(child_a), read_file] — MUST execute
    // strictly sequentially!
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
fn external_close_thread_enforces_parent_before_child_across_three_levels_and_cancels_in_flight_runs()
 {
    let mut cfg = collab_config("close-thread-pbc");
    cfg.max_active_main_runs = 2;
    cfg.max_active_sub_runs = 4;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();

    // Deliberately choose lexicographically inverted IDs ("z-parent" > "m-child" > "a-grandchild")
    // to prove parent-before-child ordering comes from graph depth, not accidental string sorting!
    let parent = ThreadId::new("z-parent");
    let child = ThreadId::new("m-child");
    let grandchild = ThreadId::new("a-grandchild");

    rt.attach_thread(AttachThreadSpec::new(parent.clone()))
        .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone());
    c_spec.parent_thread_id = Some(parent.clone());
    rt.attach_thread(c_spec).unwrap();
    let mut gc_spec = AttachThreadSpec::new(grandchild.clone());
    gc_spec.parent_thread_id = Some(child.clone());
    rt.attach_thread(gc_spec).unwrap();

    // Start active runs on all 3 threads.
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
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let auth_p = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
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
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let req_app = s3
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

    // Buffer same-tick SetSystemPrompt on child/grandchild plus a ResolveApproval(parent)
    // alongside CloseThread(parent). Closing stops admission first: the SetSystemPrompts MUST be
    // rejected without mutating the closing threads, and the late approval resolution MUST be
    // rejected because the close already tore down the approval.
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-child"), child.clone(), "child prompt v1"),
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-gc"), grandchild.clone(), "gc prompt v1"),
    ))
    .unwrap();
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

    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();

    // 1. Closing lands the whole subtree in Closed inside the SAME step, strictly
    //    parent-before-child in both RunSettled and ThreadClosed event order.
    let settled_order: Vec<ThreadId> = s4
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
    let closed_order: Vec<ThreadId> = s4
        .events
        .iter()
        .filter(|e| matches!(e.payload, RuntimeEventPayload::ThreadClosed))
        .map(|e| e.thread_id.clone())
        .collect();
    assert_eq!(
        closed_order,
        vec![parent.clone(), child.clone(), grandchild.clone()],
        "ThreadClosed must fire strictly parent-before-child"
    );

    let cancel_targets: Vec<(ThreadId, agentkit_runtime_core::OperationId)> = s4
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
        "in-flight RunModel operations must be Cancelled parent-before-child"
    );

    // 2. Same-tick SetSystemPrompt on child/grandchild MUST NOT have mutated closed threads:
    //    each command is rejected with ThreadClosed.
    assert_eq!(rt.inspect_thread(&child).unwrap().system_prompt, None);
    assert_eq!(rt.inspect_thread(&grandchild).unwrap().system_prompt, None);
    for cmd_id in ["sp-child", "sp-gc"] {
        assert!(
            s4.command_outcomes.iter().any(|outcome| matches!(
                outcome,
                agentkit_runtime_core::CommandOutcome::Rejected {
                    command_id,
                    error: CoreError::ThreadClosed { .. },
                } if command_id.as_str() == cmd_id
            )),
            "SetSystemPrompt `{cmd_id}` on a same-step-closed thread must be Rejected"
        );
    }
    assert!(
        s4.command_outcomes.iter().any(|outcome| matches!(
            outcome,
            agentkit_runtime_core::CommandOutcome::Admitted { command_id, .. }
                if command_id.as_str() == "close-parent"
        )),
        "CloseThread itself must be Admitted"
    );
    assert!(
        s4.events.iter().any(|e| matches!(
            e.payload,
            RuntimeEventPayload::ApprovalResolutionRejected { .. }
        )),
        "late ResolveApproval after same-step close must be rejected"
    );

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

    // 4. All three threads are Closed and their aborted runs recorded an explicit outcome.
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
