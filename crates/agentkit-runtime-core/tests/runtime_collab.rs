use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, AttachThreadSpec, CanonicalMessage, CloseThreadCommand,
    CommandId, ContentBlock, CoreError, FollowUpCommand, LogicalTime, MessageRole,
    ModelFailureKind, ModelResponse, Operation, OperationError, OperationKind, OperationResult,
    PersistenceMode, PromptCommand, ResolveApprovalCommand, RunOutcome, RunPhase, Runtime,
    RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId, SideEffectStatus, SpawnMode,
    SteerCommand, StorageFailureKind, ThreadId, ThreadStatus, ToolAuthorizationDecision,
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

fn collab_config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("sess-collab"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    cfg.tools = vec![read_tool_spec()];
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
fn collab_tools_disabled_blocks_spawn_and_wait_without_emitting_authorize_or_run_tool() {
    let mut cfg = RuntimeConfig::new(SessionId::new("sess-collab-off"));
    cfg.enable_collab_tools = false;
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    cfg.tools = vec![read_tool_spec()];

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "try spawn while disabled",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert!(
        !m1.tools
            .iter()
            .any(|t| t.name == "spawn_agent" || t.name == "wait_agents"),
        "disabled collab tools must not be exposed in RunModelOperation.tools"
    );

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
                call_id: ToolCallId::new("c_spawn"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_wait"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root/child-1"]}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert!(
        !s2.operations
            .iter()
            .any(|op| matches!(op, Operation::AuthorizeTool(_) | Operation::RunTool(_))),
        "collab tools must never emit AuthorizeTool or RunTool when disabled: {:?}",
        s2.operations
    );
    assert!(
        s2.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(_))),
        "batch should settle immediately with paired errors and dispatch next RunModel"
    );

    let view = rt.inspect_thread(&root).unwrap();
    let (spawn_content, spawn_err, spawn_extra) =
        find_tool_result_block(&view.transcript, "c_spawn");
    assert!(spawn_err);
    assert_eq!(spawn_content["code"], "collab_tools_disabled");
    assert_eq!(spawn_extra["side_effect_status"], "none");

    let (wait_content, wait_err, wait_extra) = find_tool_result_block(&view.transcript, "c_wait");
    assert!(wait_err);
    assert_eq!(wait_content["code"], "collab_tools_disabled");
    assert_eq!(wait_extra["side_effect_status"], "none");
}

#[test]
fn mixed_batch_with_collab_tool_runs_strictly_sequentially_and_never_emits_run_tool() {
    let mut rt = Runtime::new(collab_config(), LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read then spawn then read",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    assert!(
        m1.tools
            .iter()
            .any(|t| t.name == "spawn_agent" && t.sequential)
    );
    assert!(
        m1.tools
            .iter()
            .any(|t| t.name == "wait_agents" && t.sequential)
    );

    // Mixed batch: [shared read_file, built-in spawn_agent, shared read_file]
    // Must run strictly sequentially: call 0 finishes before call 1 spawns, call 1 finishes before call 2 authorizes!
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
                call_id: ToolCallId::new("c_read_1"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_spawn"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh", "persistence_mode": "ephemeral"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_read_2"),
                name: "read_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    // Only call 0 (c_read_1) should be dispatched! No child spawned yet, no c_read_2 authorized yet.
    assert_eq!(s2.operations.len(), 1);
    let auth1 = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool for c_read_1, got {other:?}"),
    };
    assert_eq!(auth1.call_id, ToolCallId::new("c_read_1"));
    assert_eq!(rt.inspect_graph().threads.len(), 1);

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
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let run1 = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool for c_read_1, got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().threads.len(), 1);

    // Finish call 0 -> call 1 (spawn_agent) executes in-core without AuthorizeTool/RunTool,
    // and then call 2 (c_read_2) immediately emits AuthorizeTool!
    rt.ingest_result(OperationResult::tool_ok(
        run1.runtime_incarnation,
        run1.operation_id,
        root.clone(),
        run1.run_id,
        run1.step_id,
        run1.call_id,
        json!({"content": "fn a() {}"}),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(rt.inspect_graph().threads.len(), 2);
    assert!(
        !s4.operations.iter().any(|op| matches!(
            op,
            Operation::RunTool(r) if r.tool_name == "spawn_agent"
        )),
        "spawn_agent must never be emitted as RunTool"
    );
    assert!(
        !s4.operations.iter().any(|op| matches!(
            op,
            Operation::AuthorizeTool(a) if a.tool_name == "spawn_agent"
        )),
        "spawn_agent must never be emitted as AuthorizeTool"
    );
    let auth2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .expect("call 2 c_read_2 should now authorize after spawn_agent completed");
    assert_eq!(auth2.call_id, ToolCallId::new("c_read_2"));
}

#[test]
fn ephemeral_fresh_and_fork_spawn_zero_storage_ops_atomic_fork_seed_and_no_thread_id_reuse() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    // Manually attach `root/child-1` first to verify spawn_agent skips colliding IDs cleanly.
    let mut preattached =
        AttachThreadSpec::new(ThreadId::new("root/child-1"), PersistenceMode::Ephemeral);
    preattached.parent_thread_id = Some(root.clone());
    rt.attach_thread(preattached).unwrap();

    // Step 1 on root: complete a full atomic assistant+tool group [User, Assistant(ToolUse), Tool(ToolResult)]
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "inspect and fork",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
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
            call_id: ToolCallId::new("c_read"),
            name: "read_file".to_string(),
            arguments: json!({"path": "lib.rs"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let rt_op = match &s2.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        rt_op.runtime_incarnation,
        rt_op.operation_id,
        root.clone(),
        rt_op.run_id,
        rt_op.step_id,
        rt_op.call_id,
        json!({"text": "pub fn ok() {}"}),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let m2 = match &s3.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };

    // Step 2 on root: spawn one Ephemeral Fork child and one Ephemeral Fresh child in one batch.
    // The parent transcript at this point ends with the in-progress Assistant(ToolUse c_fork, c_fresh)
    // which MUST NOT leak into the forked child!
    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("c_fork"),
                name: "spawn_agent".to_string(),
                arguments: json!({
                    "mode": "fork",
                    "persistence_mode": "ephemeral",
                    "task": "continue from fork"
                }),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_fresh"),
                name: "spawn_agent".to_string(),
                arguments: json!({
                    "mode": "fresh",
                    "persistence_mode": "ephemeral"
                }),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();

    // ZERO storage ops emitted for Ephemeral children!
    assert!(
        !s4.operations.iter().any(|op| matches!(
            op,
            Operation::CreateThread(_)
                | Operation::ForkThread(_)
                | Operation::PersistCommitBatch(_)
        )),
        "ephemeral spawn must emit zero storage operations, got {:?}",
        s4.operations
    );

    let root_view = rt.inspect_thread(&root).unwrap();
    let (fork_res, fork_err, _) = find_tool_result_block(&root_view.transcript, "c_fork");
    assert!(!fork_err, "fork spawn should succeed: {fork_res:?}");
    let fork_tid = ThreadId::new(fork_res["thread_id"].as_str().unwrap());
    // Must skip pre-attached `root/child-1`!
    assert_eq!(fork_tid, ThreadId::new("root/child-2"));

    let (fresh_res, fresh_err, _) = find_tool_result_block(&root_view.transcript, "c_fresh");
    assert!(!fresh_err, "fresh spawn should succeed: {fresh_res:?}");
    let fresh_tid = ThreadId::new(fresh_res["thread_id"].as_str().unwrap());
    assert_eq!(fresh_tid, ThreadId::new("root/child-3"));

    // Verify Fork seed contains exact complete atomic assistant+tool group [User, Assistant(c_read), Tool(c_read)]
    // plus the child's own opening task User message, and ZERO dangling ToolUse(c_fork / c_fresh)!
    let fork_view = rt.inspect_thread(&fork_tid).unwrap();
    assert_eq!(fork_view.persistence_mode, PersistenceMode::Ephemeral);
    assert_eq!(fork_view.status, ThreadStatus::Running);
    let fork_roles: Vec<MessageRole> = fork_view
        .transcript
        .iter()
        .filter_map(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => Some(message.role),
            _ => None,
        })
        .collect();
    assert_eq!(
        fork_roles,
        vec![
            MessageRole::User,      // original root prompt
            MessageRole::Assistant, // atomic group: ToolUse(c_read)
            MessageRole::Tool,      // atomic group: ToolResult(c_read)
            MessageRole::User,      // child opening task ("continue from fork")
        ]
    );
    // Double-check no dangling ToolUse exists in fork_view!
    let fork_tool_uses: Vec<&str> = fork_view
        .transcript
        .iter()
        .filter_map(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => Some(&message.content),
            _ => None,
        })
        .flatten()
        .filter_map(|b| match b {
            ContentBlock::ToolUse { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(fork_tool_uses, vec!["c_read"]);

    // Verify Fresh child has zero inherited entries and is Idle (no opening task).
    let fresh_view = rt.inspect_thread(&fresh_tid).unwrap();
    assert_eq!(fresh_view.persistence_mode, PersistenceMode::Ephemeral);
    assert_eq!(fresh_view.status, ThreadStatus::Idle);
    assert!(fresh_view.transcript.is_empty());

    // Attempting to reuse any spawned ThreadId in the same Session fails with DuplicateThreadId.
    assert_eq!(
        rt.attach_thread(AttachThreadSpec::new(
            fork_tid.clone(),
            PersistenceMode::Ephemeral
        ))
        .unwrap_err(),
        CoreError::DuplicateThreadId {
            thread_id: fork_tid
        }
    );
}

#[test]
fn spawn_quotas_enforce_max_depth_and_max_children_per_parent() {
    let mut cfg = collab_config();
    cfg.max_depth = 1;
    cfg.max_children_per_parent = 2;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    // Root (depth 0) spawns 3 children in a batch -> first 2 succeed, 3rd hits max_children_exceeded!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn 3",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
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
                call_id: ToolCallId::new("s1"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh", "task": "child 1 work"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s2"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("s3"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();

    let root_view = rt.inspect_thread(&root).unwrap();
    let (r1, e1, _) = find_tool_result_block(&root_view.transcript, "s1");
    let (r2, e2, _) = find_tool_result_block(&root_view.transcript, "s2");
    let (r3, e3, extra3) = find_tool_result_block(&root_view.transcript, "s3");
    assert!(!e1, "first child should succeed: {r1:?}");
    assert!(!e2, "second child should succeed: {r2:?}");
    assert!(e3, "third child should hit max_children_per_parent");
    assert_eq!(r3["code"], "max_children_exceeded");
    assert_eq!(extra3["side_effect_status"], "none");

    // Now depth-1 child (`root/child-1`) attempts to spawn a depth-2 grandchild -> hits max_depth_exceeded!
    let child1 = ThreadId::new(r1["thread_id"].as_str().unwrap());
    let child_m1 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child1 => Some(m.clone()),
            _ => None,
        })
        .expect("child1 should have started its opening task RunModel");

    rt.ingest_result(OperationResult::model_ok(
        child_m1.runtime_incarnation,
        child_m1.operation_id,
        child1.clone(),
        child_m1.run_id,
        child_m1.step_id,
        child_m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("grand"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fresh"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let _s3 = rt.step(LogicalTime::from_millis(30)).unwrap();

    let child1_view = rt.inspect_thread(&child1).unwrap();
    let (rg, eg, extrag) = find_tool_result_block(&child1_view.transcript, "grand");
    assert!(eg, "depth-2 spawn must fail when max_depth == 1");
    assert_eq!(rg["code"], "max_depth_exceeded");
    assert_eq!(extrag["side_effect_status"], "none");
    assert_eq!(rt.inspect_graph().threads.len(), 3);
}

#[test]
fn require_approval_for_spawn_routes_through_waiting_approval_and_resolve_approval() {
    let mut cfg = collab_config();
    cfg.require_approval_for_spawn = true;
    cfg.default_approval_timeout_ms = Some(5_000);

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "spawn with approval",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Two spawn_agent calls in a sequential batch: first denied, second approved.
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
                call_id: ToolCallId::new("c_deny"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh", "task": "denied child"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_ok"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fresh", "task": "approved child"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    assert_eq!(rt.inspect_graph().threads.len(), 1);
    assert!(
        !s2.operations
            .iter()
            .any(|op| matches!(op, Operation::AuthorizeTool(_) | Operation::RunTool(_)))
    );
    let req1 = match &s2.operations[0] {
        Operation::RequestApproval(r) => r.clone(),
        other => panic!("expected RequestApproval for c_deny, got {other:?}"),
    };
    assert_eq!(req1.call_id, ToolCallId::new("c_deny"));
    assert_eq!(req1.tool_name, "spawn_agent");

    // Deny call 0 -> call 1 immediately requests approval; zero children created yet!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("deny-1"),
        thread_id: root.clone(),
        runtime_incarnation: req1.runtime_incarnation,
        operation_id: req1.operation_id,
        call_id: req1.call_id,
        args_hash: req1.args_hash,
        policy_version: req1.policy_version,
        decision: ApprovalDecision::Deny,
        reason: Some("not needed".to_string()),
    }))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(rt.inspect_graph().threads.len(), 1);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    let req2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(r) => Some(r.clone()),
            _ => None,
        })
        .expect("expected RequestApproval for c_ok");
    assert_eq!(req2.call_id, ToolCallId::new("c_ok"));

    // Approve call 1 -> child is spawned (never via RunTool) and starts its opening task!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-2"),
        thread_id: root.clone(),
        runtime_incarnation: req2.runtime_incarnation,
        operation_id: req2.operation_id,
        call_id: req2.call_id,
        args_hash: req2.args_hash,
        policy_version: req2.policy_version,
        decision: ApprovalDecision::Approve,
        reason: Some("go ahead".to_string()),
    }))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert!(
        !s4.operations
            .iter()
            .any(|op| matches!(op, Operation::RunTool(_)))
    );
    assert_eq!(rt.inspect_graph().threads.len(), 2);

    let root_view = rt.inspect_thread(&root).unwrap();
    let (deny_res, deny_err, _) = find_tool_result_block(&root_view.transcript, "c_deny");
    assert!(deny_err);
    assert_eq!(deny_res["code"], "approval_denied");
    let (ok_res, ok_err, _) = find_tool_result_block(&root_view.transcript, "c_ok");
    assert!(!ok_err, "approved spawn should succeed: {ok_res:?}");
    let child_tid = ThreadId::new(ok_res["thread_id"].as_str().unwrap());
    assert_eq!(
        rt.inspect_thread(&child_tid).unwrap().status,
        ThreadStatus::Running
    );
    assert!(
        s4.events.iter().any(|e| matches!(
            &e.payload,
            RuntimeEventPayload::ThreadSpawned {
                child_thread_id,
                mode: SpawnMode::Fresh,
                persistence_mode: PersistenceMode::Ephemeral,
                ..
            } if child_thread_id == &child_tid
        )),
        "expected ThreadSpawned event"
    );
}

#[test]
fn durable_fresh_spawn_pending_create_admits_single_prompt_and_rejects_second_or_steer_followup() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn durable fresh child without opening task",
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

    // Model calls spawn_agent(durable, fresh) with NO opening task.
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_spawn_durable"),
            name: "spawn_agent".to_string(),
            arguments: json!({
                "mode": "fresh",
                "persistence_mode": "durable"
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
        .expect("durable fresh spawn must emit Operation::CreateThread");
    let child_id = create_op.thread_id.clone();
    assert_eq!(create_op.parent_thread_id, Some(root.clone()));
    assert_eq!(
        rt.inspect_thread(&child_id).unwrap().status,
        ThreadStatus::PendingCreate
    );

    // PendingCreate MUST reject Steer and FollowUp.
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("s-pc"),
            child_id.clone(),
            "no steer",
        )))
        .unwrap_err(),
        CoreError::InvalidStateForCommand {
            thread_id: child_id.clone(),
            status: ThreadStatus::PendingCreate,
            command: "steer".to_string(),
        }
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
            CommandId::new("f-pc"),
            child_id.clone(),
            "no followup",
        )))
        .unwrap_err(),
        CoreError::InvalidStateForCommand {
            thread_id: child_id.clone(),
            status: ThreadStatus::PendingCreate,
            command: "follow_up".to_string(),
        }
    );

    // PendingCreate with NO opening task and empty queue ADMITS first Prompt!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child-1"),
        child_id.clone(),
        "queued during PendingCreate",
    )))
    .expect("first Prompt on PendingCreate without opening task must be admitted");

    // Second Prompt in the same tick is rejected with ThreadBusy(PendingCreate).
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-child-2-same-tick"),
            child_id.clone(),
            "second prompt",
        )))
        .unwrap_err(),
        CoreError::ThreadBusy {
            thread_id: child_id.clone(),
            status: ThreadStatus::PendingCreate,
        }
    );

    // Step to commit queued prompt into pending_create; child stays PendingCreate; second Prompt still rejected!
    let _s3 = rt.step(LogicalTime::from_millis(25)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child_id).unwrap().status,
        ThreadStatus::PendingCreate
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-child-2"),
            child_id.clone(),
            "second prompt after step",
        )))
        .unwrap_err(),
        CoreError::ThreadBusy {
            thread_id: child_id.clone(),
            status: ThreadStatus::PendingCreate,
        }
    );

    // Complete CreateThread -> child hydrates and immediately starts queued Prompt's Run!
    rt.ingest_result(OperationResult::create_thread_ok(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child_id.clone(),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(30)).unwrap();

    assert_eq!(
        rt.inspect_thread(&child_id).unwrap().status,
        ThreadStatus::Running
    );
    assert!(
        s4.events.iter().any(|e| e.thread_id == child_id
            && e.command_id == Some(CommandId::new("p-child-1"))
            && matches!(e.payload, RuntimeEventPayload::RunStarted { .. })),
        "queued Prompt must start Run immediately when CreateThread succeeds"
    );
    assert!(
        s4.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == child_id)),
        "child must dispatch RunModel for queued Prompt"
    );
    assert!(
        s4.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == root)),
        "parent must advance to next RunModel after CreateThread completes spawn_agent"
    );
}

#[test]
fn durable_fork_waits_for_parent_wal_keeps_atomic_group_and_pending_create_with_task_rejects_prompt()
 {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    // Prompt root, DO NOT ack initial PersistCommitBatch yet!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "fork me durably",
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

    // Model returns spawn_agent(durable, fork, task: "child work") BEFORE p1 has committed!
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_fork_dur"),
            name: "spawn_agent".to_string(),
            arguments: json!({
                "mode": "fork",
                "persistence_mode": "durable",
                "task": "child work"
            }),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();

    // MUST NOT emit ForkThread before parent's WAL commits!
    assert!(
        !s2.operations
            .iter()
            .any(|op| matches!(op, Operation::ForkThread(_))),
        "ForkThread must wait for parent WAL commit when parent has not been persisted yet"
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitingWal)
    );

    // Ack parent's initial PersistCommitBatch -> ForkThread is now emitted with safe atomic prefix!
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let fork_op = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::ForkThread(f) => Some(f.clone()),
            _ => None,
        })
        .expect("ForkThread must emit once parent WAL commits");
    assert_eq!(fork_op.source_thread_id, root);
    assert_eq!(fork_op.parent_thread_id, Some(root.clone()));
    // Seed entries must contain ONLY the User prompt (NOT the in-progress Assistant ToolUse!).
    assert_eq!(fork_op.seed_entries.len(), 1);
    assert!(matches!(
        &fork_op.seed_entries[0].kind,
        TranscriptEntryKind::Message { message } if message.role == MessageRole::User
    ));

    // PendingCreate WITH an opening task MUST reject external Prompt!
    let child_id = fork_op.thread_id.clone();
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-reject"),
            child_id.clone(),
            "should be busy",
        )))
        .unwrap_err(),
        CoreError::ThreadBusy {
            thread_id: child_id.clone(),
            status: ThreadStatus::PendingCreate,
        }
    );

    // Complete ForkThread -> child hydrates with seed + starts opening task!
    rt.ingest_result(OperationResult::fork_thread_ok(
        fork_op.runtime_incarnation,
        fork_op.operation_id,
        child_id.clone(),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let child_view = rt.inspect_thread(&child_id).unwrap();
    assert_eq!(child_view.status, ThreadStatus::Running);
    assert_eq!(child_view.transcript.len(), 2); // seed User + opening task User
    assert_eq!(
        child_view.persisted_watermark,
        Some(fork_op.seed_entries[0].entry_id)
    );
    assert!(
        s4.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == child_id))
    );
}

#[test]
fn durable_create_failure_and_same_tick_prompt_collision_settle_terminally_and_forbid_id_reuse() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn durable that fails",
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

    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_fail"),
            name: "spawn_agent".to_string(),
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
    let child_id = create_op.thread_id.clone();

    // Same-tick collision: admit Prompt on PendingCreate AND feed CreateThread(Err) in same tick!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-collide"),
        child_id.clone(),
        "same tick prompt",
    )))
    .unwrap();
    rt.ingest_result(OperationResult::create_thread_err(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child_id.clone(),
        OperationError::storage(StorageFailureKind::PersistenceFailed, "disk full"),
    ))
    .unwrap();

    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child_id).unwrap().status,
        ThreadStatus::Closed
    );

    // Accepted Prompt MUST reach an explicit terminal RunSettled outcome (never dangle)!
    assert!(
        s3.events.iter().any(|e| e.thread_id == child_id
            && e.command_id == Some(CommandId::new("p-collide"))
            && matches!(
                e.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )),
        "accepted Prompt colliding with CreateThread failure must settle terminally: {:?}",
        s3.events
    );

    // Parent's spawn_agent tool result receives machine-readable error.
    let root_view = rt.inspect_thread(&root).unwrap();
    let (res, is_err, _) = find_tool_result_block(&root_view.transcript, "c_fail");
    assert!(is_err);
    assert_eq!(res["code"], "persistence_failed");

    // Failed child ThreadId MUST NOT be reusable within the Session!
    assert_eq!(
        rt.attach_thread(AttachThreadSpec::new(
            child_id.clone(),
            PersistenceMode::Durable
        ))
        .unwrap_err(),
        CoreError::DuplicateThreadId {
            thread_id: child_id
        }
    );
}

#[test]
fn abort_during_pending_create_settles_queued_prompt_as_aborted_and_hydrates_idle() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn durable fresh",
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
            name: "spawn_agent".to_string(),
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
    let child_id = create_op.thread_id.clone();

    // Queue Prompt during PendingCreate, then Abort child before CreateThread returns.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-queued"),
        child_id.clone(),
        "cancel me",
    )))
    .unwrap();
    let _s3 = rt.step(LogicalTime::from_millis(25)).unwrap();

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("a-child"),
        thread_id: child_id.clone(),
        reason: Some("changed mind".to_string()),
    }))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert!(
        s4.events.iter().any(|e| e.thread_id == child_id
            && e.command_id == Some(CommandId::new("p-queued"))
            && matches!(
                &e.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            )),
        "aborting PendingCreate must settle queued Prompt as Aborted"
    );
    // Must NOT emit Cancel for CreateThread (keep tracking disk op cleanly).
    assert!(!s4.operations.iter().any(|op| matches!(
        op,
        Operation::Cancel(c) if c.target_operation_kind == OperationKind::CreateThread
    )));

    // When CreateThread subsequently finishes, child hydrates cleanly to Idle without starting cancelled prompt!
    rt.ingest_result(OperationResult::create_thread_ok(
        create_op.runtime_incarnation,
        create_op.operation_id,
        child_id.clone(),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child_id).unwrap().status,
        ThreadStatus::Idle
    );
    assert!(
        !s5.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == child_id))
    );
}

fn ask_user_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "ask_user".to_string(),
        read_only: true,
        sequential: true,
        interrupts_run: true,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn shell_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

#[test]
fn wait_validation_enforces_descendant_only_and_deduplicates_preserving_caller_order() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root_a = ThreadId::new("root-a");
    let root_b = ThreadId::new("root-b");
    let child_a = ThreadId::new("root-a/child-a");
    let child_b = ThreadId::new("root-a/child-b");
    let grandchild = ThreadId::new("root-a/child-a/grandchild");

    rt.attach_thread(AttachThreadSpec::new(
        root_a.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        root_b.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    for (tid, parent) in [
        (&child_a, &root_a),
        (&child_b, &root_a),
        (&grandchild, &child_a),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(parent.clone());
        rt.attach_thread(spec).unwrap();
    }

    // 1. Direct RuntimeCommand::Wait validation: empty / unknown / self / parent / sibling / unrelated root
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: CommandId::new("w-empty"),
            thread_id: root_a.clone(),
            targets: vec![],
            mode: WaitMode::All,
            timeout_ms: None,
        }))
        .unwrap_err(),
        CoreError::EmptyWaitTargets {
            thread_id: root_a.clone()
        }
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: CommandId::new("w-unknown"),
            thread_id: root_a.clone(),
            targets: vec![ThreadId::new("root-a/missing")],
            mode: WaitMode::All,
            timeout_ms: None,
        }))
        .unwrap_err(),
        CoreError::ThreadNotFound {
            thread_id: ThreadId::new("root-a/missing")
        }
    );
    for (waiter, bad_target) in [
        (&root_a, &root_a),   // self
        (&root_a, &root_b),   // unrelated root
        (&child_a, &root_a),  // parent
        (&child_a, &child_b), // sibling
    ] {
        assert_eq!(
            rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
                command_id: CommandId::new("w-nondesc"),
                thread_id: waiter.clone(),
                targets: vec![bad_target.clone()],
                mode: WaitMode::All,
                timeout_ms: None,
            }))
            .unwrap_err(),
            CoreError::NonDescendantWaitTarget {
                thread_id: waiter.clone(),
                target_thread_id: bad_target.clone(),
            }
        );
    }

    // 2. Deduplication preserving caller order: [child-b, child-a, child-b, grandchild, child-a]
    // -> [child-b, child-a, grandchild]! (All are Idle -> immediately returns ordered snapshot.)
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-dedup"),
        thread_id: root_a.clone(),
        targets: vec![
            child_b.clone(),
            child_a.clone(),
            child_b.clone(),
            grandchild.clone(),
            child_a.clone(),
        ],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let wait_res = s1
        .events
        .iter()
        .find_map(|e| match &e.payload {
            RuntimeEventPayload::WaitCompleted { result, .. } => Some(result.clone()),
            _ => None,
        })
        .expect("expected immediate WaitCompleted for Idle descendants");
    assert_eq!(wait_res.status, WaitOutcomeStatus::Completed);
    assert_eq!(
        wait_res.targets,
        vec![child_b.clone(), child_a.clone(), grandchild.clone()]
    );
    assert_eq!(
        wait_res
            .snapshots
            .iter()
            .map(|s| s.thread_id.clone())
            .collect::<Vec<_>>(),
        vec![child_b.clone(), child_a.clone(), grandchild.clone()]
    );
    assert_eq!(
        rt.inspect_thread(&root_a).unwrap().status,
        ThreadStatus::Idle
    );

    // 3. Built-in wait_agents tool call shares exact same validation & caller-order dedup!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-wait-tool"),
        root_a.clone(),
        "test wait_agents validation",
    )))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m1 = match &s2.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root_a.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("w_empty"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": []}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("w_unknown"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root-a/nope"]}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("w_nondesc"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root-b"]}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("w_dedup_ok"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root-a/child-b", "root-a/child-a", "root-a/child-b"]}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let _s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let view = rt.inspect_thread(&root_a).unwrap();

    let (c1, e1, _) = find_tool_result_block(&view.transcript, "w_empty");
    assert!(e1);
    assert_eq!(c1["code"], "empty_wait_targets");

    let (c2, e2, _) = find_tool_result_block(&view.transcript, "w_unknown");
    assert!(e2);
    assert_eq!(c2["code"], "thread_not_found");

    let (c3, e3, _) = find_tool_result_block(&view.transcript, "w_nondesc");
    assert!(e3);
    assert_eq!(c3["code"], "non_descendant_wait_target");

    let (c4, e4, _) = find_tool_result_block(&view.transcript, "w_dedup_ok");
    assert!(!e4, "valid dedup wait should succeed: {c4:?}");
    assert_eq!(c4["targets"], json!(["root-a/child-b", "root-a/child-a"]));
    assert_eq!(
        c4["snapshots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["thread_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["root-a/child-b", "root-a/child-a"]
    );
}

#[test]
fn wait_wakeable_status_boundaries_never_wake_on_waiting_approval_or_awaiting_slot() {
    let mut cfg = collab_config();
    cfg.max_active_sub_runs = 1; // Tight sub pool to exercise Running(AwaitingSlot)!
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    cfg.tools = vec![shell_tool_spec(), ask_user_tool_spec()];

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let c_appr = ThreadId::new("root/child-appr");
    let c_busy = ThreadId::new("root/child-busy");
    let c_input = ThreadId::new("root/child-input");
    let c_err = ThreadId::new("root/child-err");
    let c_close = ThreadId::new("root/child-close");

    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    for tid in [&c_appr, &c_busy, &c_input, &c_err, &c_close] {
        let mut spec = AttachThreadSpec::new(tid.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(root.clone());
        rt.attach_thread(spec).unwrap();
    }

    // 1. Start c_appr, drive it into WaitingApproval, and let c_busy occupy the sole sub slot!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-appr"),
        c_appr.clone(),
        "need approval",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_appr = match &s1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Parent starts waiting on c_appr while c_appr is Running!
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-appr"),
        thread_id: root.clone(),
        targets: vec![c_appr.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(15)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // c_appr calls shell -> AuthorizeTool -> RequireApproval -> WaitingApproval!
    rt.ingest_result(OperationResult::model_ok(
        m_appr.runtime_incarnation,
        m_appr.operation_id,
        c_appr.clone(),
        m_appr.run_id,
        m_appr.step_id,
        m_appr.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("sh1"),
            name: "shell".to_string(),
            arguments: json!({"cmd": "ls"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let auth = match &s2.operations[0] {
        Operation::AuthorizeTool(a) => a.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        c_appr.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id,
        ToolAuthorizationDecision::require_approval(json!({"cmd": "ls"}), "pol-v1").unwrap(),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let req_appr = match &s3.operations[0] {
        Operation::RequestApproval(r) => r.clone(),
        other => panic!("expected RequestApproval, got {other:?}"),
    };

    // CRITICAL ASSERTION 1: c_appr is now WaitingApproval, and parent MUST NOT have woken!
    assert_eq!(
        rt.inspect_thread(&c_appr).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents,
        "WaitingApproval child must NEVER falsely wake parent WaitingAgents!"
    );

    // Now start c_busy so it occupies the sole sub slot (max_active_sub_runs == 1)!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-busy"),
        c_busy.clone(),
        "hold sub slot",
    )))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let m_busy = match &s4.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on c_busy, got {other:?}"),
    };
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);

    // Approve c_appr while sub slot pool is FULL -> c_appr enters Running(AwaitingSlot)!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("ok-appr"),
        thread_id: c_appr.clone(),
        runtime_incarnation: req_appr.runtime_incarnation,
        operation_id: req_appr.operation_id,
        call_id: req_appr.call_id,
        args_hash: req_appr.args_hash,
        policy_version: req_appr.policy_version,
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .unwrap();
    let _s5 = rt.step(LogicalTime::from_millis(50)).unwrap();

    // CRITICAL ASSERTION 2: c_appr is Running(AwaitingSlot), and parent MUST STILL NOT wake!
    let c_appr_view = rt.inspect_thread(&c_appr).unwrap();
    assert_eq!(c_appr_view.status, ThreadStatus::Running);
    assert_eq!(c_appr_view.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents,
        "Running(AwaitingSlot) child must NEVER falsely wake parent WaitingAgents!"
    );

    // Finish c_busy -> c_appr gets sub slot -> runs shell -> finishes model -> Idle -> WAKES parent!
    rt.ingest_result(OperationResult::model_ok(
        m_busy.runtime_incarnation,
        m_busy.operation_id,
        c_busy.clone(),
        m_busy.run_id,
        m_busy.step_id,
        m_busy.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "busy done")),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();
    let run_sh = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(t) if t.thread_id == c_appr => Some(t.clone()),
            _ => None,
        })
        .expect("c_appr should acquire sub slot and emit RunTool");
    rt.ingest_result(OperationResult::tool_ok(
        run_sh.runtime_incarnation,
        run_sh.operation_id,
        c_appr.clone(),
        run_sh.run_id,
        run_sh.step_id,
        run_sh.call_id,
        json!({"out": "ok"}),
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(70)).unwrap();
    let m_appr2 = match &s7.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel step 2 on c_appr, got {other:?}"),
    };
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    rt.ingest_result(OperationResult::model_ok(
        m_appr2.runtime_incarnation,
        m_appr2.operation_id,
        c_appr.clone(),
        m_appr2.run_id,
        m_appr2.step_id,
        m_appr2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "appr done")),
    ))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(s8.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.status == WaitOutcomeStatus::Completed
                && result.snapshots[0].status == ThreadStatus::Idle
                && result.snapshots[0].final_text.as_deref() == Some("appr done")
    )));

    // 2. Wake on WaitingInput (RunInterruptingTool `ask_user` clean completion)!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-input"),
        c_input.clone(),
        "ask user",
    )))
    .unwrap();
    let s9 = rt.step(LogicalTime::from_millis(90)).unwrap();
    let m_in = match &s9.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-input"),
        thread_id: root.clone(),
        targets: vec![c_input.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(95)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    rt.ingest_result(OperationResult::model_ok(
        m_in.runtime_incarnation,
        m_in.operation_id,
        c_input.clone(),
        m_in.run_id,
        m_in.step_id,
        m_in.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("ask1"),
            name: "ask_user".to_string(),
            arguments: json!({"question": "which env?"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s10 = rt.step(LogicalTime::from_millis(100)).unwrap();
    let auth_in = match &s10.operations[0] {
        Operation::AuthorizeTool(a) => a.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_in.runtime_incarnation,
        auth_in.operation_id,
        c_input.clone(),
        auth_in.run_id,
        auth_in.step_id,
        auth_in.call_id,
        ToolAuthorizationDecision::allow(json!({"question": "which env?"})).unwrap(),
    ))
    .unwrap();
    let s11 = rt.step(LogicalTime::from_millis(110)).unwrap();
    let run_ask = match &s11.operations[0] {
        Operation::RunTool(t) => t.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };
    rt.ingest_result(OperationResult::tool_ok(
        run_ask.runtime_incarnation,
        run_ask.operation_id,
        c_input.clone(),
        run_ask.run_id,
        run_ask.step_id,
        run_ask.call_id,
        json!({"prompted": true}),
    ))
    .unwrap();
    let s12 = rt.step(LogicalTime::from_millis(120)).unwrap();
    assert_eq!(
        rt.inspect_thread(&c_input).unwrap().status,
        ThreadStatus::WaitingInput
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(s12.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.snapshots[0].status == ThreadStatus::WaitingInput
    )));

    // 3. Wake on Errored (fatal model failure)!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-err"),
        c_err.clone(),
        "fail fatally",
    )))
    .unwrap();
    let s13 = rt.step(LogicalTime::from_millis(130)).unwrap();
    let m_err = match &s13.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-err"),
        thread_id: root.clone(),
        targets: vec![c_err.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(135)).unwrap();
    rt.ingest_result(OperationResult::model_err(
        m_err.runtime_incarnation,
        m_err.operation_id,
        c_err.clone(),
        m_err.run_id,
        m_err.step_id,
        m_err.attempt,
        false,
        OperationError::model(ModelFailureKind::Authentication, "bad key"),
    ))
    .unwrap();
    let s14 = rt.step(LogicalTime::from_millis(140)).unwrap();
    assert_eq!(
        rt.inspect_thread(&c_err).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(s14.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.snapshots[0].status == ThreadStatus::Errored
    )));

    // 4. Wake on Closed!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-close"),
        c_close.clone(),
        "will close",
    )))
    .unwrap();
    rt.step(LogicalTime::from_millis(150)).unwrap();
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-close"),
        thread_id: root.clone(),
        targets: vec![c_close.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(155)).unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-c"),
        thread_id: c_close.clone(),
    }))
    .unwrap();
    let s15 = rt.step(LogicalTime::from_millis(160)).unwrap();
    assert_eq!(
        rt.inspect_thread(&c_close).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(s15.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.snapshots[0].status == ThreadStatus::Closed
    )));
}

#[test]
fn waiting_agents_releases_slot_prevents_sub_deadlock_and_resumes_through_awaiting_slot_when_pool_full()
 {
    let mut cfg = collab_config();
    cfg.max_active_main_runs = 1;
    cfg.max_active_sub_runs = 1;
    cfg.max_depth = 2;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root1 = ThreadId::new("root-1");
    let root2 = ThreadId::new("root-2");
    rt.attach_thread(AttachThreadSpec::new(
        root1.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        root2.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    // Start root1 -> spawns child1 -> root1 calls wait_agents([child1]) (releases main slot!).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-r1"),
        root1.clone(),
        "delegate to child",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let mr1 = match &s1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on root1, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        mr1.runtime_incarnation,
        mr1.operation_id,
        root1.clone(),
        mr1.run_id,
        mr1.step_id,
        mr1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("sp1"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fresh", "task": "spawn grandchild"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let child1 = ThreadId::new("root-1/child-1");
    let mr1_2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root1 => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let mc1 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child1 => Some(m.clone()),
            _ => None,
        })
        .unwrap();

    // Queue root2 while root1 holds sole main slot -> root2 waits in AwaitingSlot.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-r2"),
        root2.clone(),
        "second root",
    )))
    .unwrap();
    rt.step(LogicalTime::from_millis(25)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root2).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );

    // root1 calls wait_agents([child1]) -> releases main slot -> root2 immediately acquires main slot!
    rt.ingest_result(OperationResult::model_ok(
        mr1_2.runtime_incarnation,
        mr1_2.operation_id,
        root1.clone(),
        mr1_2.run_id,
        mr1_2.step_id,
        mr1_2.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("w1"),
            name: "wait_agents".to_string(),
            arguments: json!({"targets": ["root-1/child-1"]}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root1).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    let mr2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root2 => Some(m.clone()),
            _ => None,
        })
        .expect("root2 must acquire main slot released by root1 entering WaitingAgents");
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // child1 spawns grandchild (depth 2) AND waits on grandchild in a single sequential batch!
    // Even though max_active_sub_runs == 1, child1 releases the sub slot when entering WaitingAgents
    // so grandchild runs without deadlocking!
    rt.ingest_result(OperationResult::model_ok(
        mc1.runtime_incarnation,
        mc1.operation_id,
        child1.clone(),
        mc1.run_id,
        mc1.step_id,
        mc1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("sp_grand"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fresh", "task": "grandchild task"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let grandchild = ThreadId::new("root-1/child-1/child-2");
    assert_eq!(
        rt.inspect_thread(&grandchild).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    let mc1_2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child1 => Some(m.clone()),
            _ => None,
        })
        .unwrap();

    // child1 waits on grandchild -> releases sub slot -> grandchild IMMEDIATELY acquires sub slot!
    rt.ingest_result(OperationResult::model_ok(
        mc1_2.runtime_incarnation,
        mc1_2.operation_id,
        child1.clone(),
        mc1_2.run_id,
        mc1_2.step_id,
        mc1_2.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("w_grand"),
            name: "wait_agents".to_string(),
            arguments: json!({"targets": ["root-1/child-1/child-2"]}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&child1).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    let mg = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == grandchild => Some(m.clone()),
            _ => None,
        })
        .expect("grandchild must acquire sub slot released by child1 entering WaitingAgents");

    // Finish grandchild -> wakes child1 -> child1 finishes -> wakes root1 into FULL main pool!
    rt.ingest_result(OperationResult::model_ok(
        mg.runtime_incarnation,
        mg.operation_id,
        grandchild.clone(),
        mg.run_id,
        mg.step_id,
        mg.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "grandchild result",
        )),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();
    let mc1_3 = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child1 => Some(m.clone()),
            _ => None,
        })
        .expect("child1 must resume after grandchild completes");

    rt.ingest_result(OperationResult::model_ok(
        mc1_3.runtime_incarnation,
        mc1_3.operation_id,
        child1.clone(),
        mc1_3.run_id,
        mc1_3.step_id,
        mc1_3.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "child aggregated grandchild",
        )),
    ))
    .unwrap();
    let _s7 = rt.step(LogicalTime::from_millis(70)).unwrap();

    // root2 STILL holds the sole main slot -> root1 wakes into Running(AwaitingSlot)!
    let r1_view = rt.inspect_thread(&root1).unwrap();
    assert_eq!(r1_view.status, ThreadStatus::Running);
    assert_eq!(r1_view.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(rt.inspect_graph().active_main_runs, 1);

    // Finish root2 -> root1 acquires main slot and dispatches RunModel with child1's WaitResult!
    rt.ingest_result(OperationResult::model_ok(
        mr2.runtime_incarnation,
        mr2.operation_id,
        root2.clone(),
        mr2.run_id,
        mr2.step_id,
        mr2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "root2 done")),
    ))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert!(
        s8.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(m) if m.thread_id == root1)),
        "root1 must resume from AwaitingSlot once root2 releases main slot"
    );
}

#[test]
fn wait_any_vs_all_semantics_and_caller_order() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let ca = ThreadId::new("root/child-a");
    let cb = ThreadId::new("root/child-b");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    for tid in [&ca, &cb] {
        let mut spec = AttachThreadSpec::new(tid.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(root.clone());
        rt.attach_thread(spec).unwrap();
    }

    // Start both children running.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa"),
        ca.clone(),
        "run a",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pb"),
        cb.clone(),
        "run b",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let ma = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == ca => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    let mb = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == cb => Some(m.clone()),
            _ => None,
        })
        .unwrap();

    // Wait(Any) on [cb, ca, cb] -> finishes when ca finishes first, preserving caller order [cb, ca]!
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-any"),
        thread_id: root.clone(),
        targets: vec![cb.clone(), ca.clone(), cb.clone()],
        mode: WaitMode::Any,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(15)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    rt.ingest_result(OperationResult::model_ok(
        ma.runtime_incarnation,
        ma.operation_id,
        ca.clone(),
        ma.run_id,
        ma.step_id,
        ma.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "a ready")),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let any_res = s2
        .events
        .iter()
        .find_map(|e| match &e.payload {
            RuntimeEventPayload::WaitCompleted { result, .. } => Some(result.clone()),
            _ => None,
        })
        .expect("Any wait should wake when ca settles");
    assert_eq!(any_res.mode, WaitMode::Any);
    assert_eq!(any_res.targets, vec![cb.clone(), ca.clone()]);
    assert_eq!(any_res.completed_targets, vec![ca.clone()]);
    assert_eq!(any_res.snapshots[0].thread_id, cb);
    assert!(!any_res.snapshots[0].ready);
    assert_eq!(any_res.snapshots[1].thread_id, ca);
    assert!(any_res.snapshots[1].ready);
    assert_eq!(
        rt.inspect_thread(&cb).unwrap().status,
        ThreadStatus::Running
    );

    // Restart ca, then Wait(All) on [cb, ca] -> stays WaitingAgents when cb finishes, wakes when ca finishes!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("pa2"),
        ca.clone(),
        "run a2",
    )))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let ma2 = match &s3.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on ca, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-all"),
        thread_id: root.clone(),
        targets: vec![cb.clone(), ca.clone()],
        mode: WaitMode::All,
        timeout_ms: None,
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(35)).unwrap();

    // Finish cb first -> All wait MUST remain WaitingAgents!
    rt.ingest_result(OperationResult::model_ok(
        mb.runtime_incarnation,
        mb.operation_id,
        cb.clone(),
        mb.run_id,
        mb.step_id,
        mb.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "b done")),
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert!(
        !s4.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
    );

    // Finish ca -> All wait wakes with [cb, ca] in exact caller order!
    rt.ingest_result(OperationResult::model_ok(
        ma2.runtime_incarnation,
        ma2.operation_id,
        ca.clone(),
        ma2.run_id,
        ma2.step_id,
        ma2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "a2 done")),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    let all_res = s5
        .events
        .iter()
        .find_map(|e| match &e.payload {
            RuntimeEventPayload::WaitCompleted { result, .. } => Some(result.clone()),
            _ => None,
        })
        .expect("All wait should wake once both settle");
    assert_eq!(all_res.mode, WaitMode::All);
    assert_eq!(all_res.targets, vec![cb.clone(), ca.clone()]);
    assert_eq!(all_res.completed_targets, vec![cb.clone(), ca.clone()]);
    assert_eq!(all_res.snapshots[0].final_text.as_deref(), Some("b done"));
    assert_eq!(all_res.snapshots[1].final_text.as_deref(), Some("a2 done"));
}

#[test]
fn wait_timeout_never_aborts_children_avoids_duplicate_results_and_honors_suppress_parent_notify() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let c_before = ThreadId::new("root/child-before");
    let c_after_notify = ThreadId::new("root/child-after-notify");
    let c_after_suppress = ThreadId::new("root/child-after-suppress");
    let c_same_tick = ThreadId::new("root/child-same-tick");

    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    for (tid, suppress) in [
        (&c_before, false),
        (&c_after_notify, false),
        (&c_after_suppress, true),
        (&c_same_tick, false),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone(), PersistenceMode::Ephemeral);
        spec.parent_thread_id = Some(root.clone());
        spec.suppress_parent_notify = Some(suppress);
        rt.attach_thread(spec).unwrap();
    }

    // --- Case A: Child finishes BEFORE timeout -> 1 WaitCompleted, zero duplicate at deadline ---
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-bef"),
        c_before.clone(),
        "fast",
    )))
    .unwrap();
    let sa1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_bef = match &sa1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-bef"),
        thread_id: root.clone(),
        targets: vec![c_before.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(100), // deadline = 120
    }))
    .unwrap();
    let sa2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(sa2.next_wakeup, Some(LogicalTime::from_millis(120)));

    rt.ingest_result(OperationResult::model_ok(
        m_bef.runtime_incarnation,
        m_bef.operation_id,
        c_before.clone(),
        m_bef.run_id,
        m_bef.step_id,
        m_bef.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "fast done")),
    ))
    .unwrap();
    let sa3 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        sa3.events
            .iter()
            .filter(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
            .count(),
        1
    );
    assert!(
        !sa3.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::SubagentCompleted { .. }))
    );
    // Stepping past original deadline 120 must NOT emit a duplicate WaitCompleted!
    let sa4 = rt.step(LogicalTime::from_millis(120)).unwrap();
    assert!(
        !sa4.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
    );

    // --- Case B: Timeout BEFORE child settles (suppress_parent_notify = false -> deliver!) ---
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-notify"),
        c_after_notify.clone(),
        "slow notify",
    )))
    .unwrap();
    let sb1 = rt.step(LogicalTime::from_millis(200)).unwrap();
    let m_notify = match &sb1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-notify"),
        thread_id: root.clone(),
        targets: vec![c_after_notify.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(100), // deadline = 310
    }))
    .unwrap();
    let sb2 = rt.step(LogicalTime::from_millis(210)).unwrap();
    assert_eq!(sb2.next_wakeup, Some(LogicalTime::from_millis(310)));

    // Exact deadline now == 310 -> settles ONLY waiter, NEVER aborts child!
    let sb3 = rt.step(LogicalTime::from_millis(310)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert_eq!(
        rt.inspect_thread(&c_after_notify).unwrap().status,
        ThreadStatus::Running,
        "wait_timeout must NEVER abort child"
    );
    assert!(
        !sb3.operations
            .iter()
            .any(|op| matches!(op, Operation::Cancel(_))),
        "wait_timeout must emit zero Cancel ops for children"
    );
    assert!(sb3.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. }
            if result.status == WaitOutcomeStatus::TimedOut && result.timed_out
    )));

    // Child eventually settles at t = 400 -> ZERO duplicate WaitCompleted, AND delivers SubagentCompleted!
    rt.ingest_result(OperationResult::model_ok(
        m_notify.runtime_incarnation,
        m_notify.operation_id,
        c_after_notify.clone(),
        m_notify.run_id,
        m_notify.step_id,
        m_notify.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "late result payload",
        )),
    ))
    .unwrap();
    let sb4 = rt.step(LogicalTime::from_millis(400)).unwrap();
    assert!(
        !sb4.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. })),
        "late child completion after timeout must NEVER emit duplicate WaitResult"
    );
    assert!(
        sb4.events.iter().any(|e| e.thread_id == root
            && matches!(
                &e.payload,
                RuntimeEventPayload::SubagentCompleted {
                    child_thread_id,
                    child_status: ThreadStatus::Idle,
                    final_text,
                    ..
                } if child_thread_id == &c_after_notify
                    && final_text.as_deref() == Some("late result payload")
            )),
        "child settling after timeout with suppress_parent_notify=false must deliver SubagentCompleted"
    );
    assert_eq!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_child_notices
            .len(),
        1
    );

    // Next Prompt on root injects the queued ChildNotice into RunModel messages!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root-check-notice"),
        root.clone(),
        "did you hear from child?",
    )))
    .unwrap();
    let sb5 = rt.step(LogicalTime::from_millis(410)).unwrap();
    let root_m = match &sb5.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on root, got {other:?}"),
    };
    assert!(
        root_m.messages.iter().any(|msg| {
            msg.extra.get("notification_type") == Some(&json!("subagent_completed"))
                && msg.extra.get("child_thread_id") == Some(&json!(c_after_notify.as_str()))
        }),
        "queued ChildNotice must be injected into parent's next RunModel: {:?}",
        root_m.messages
    );
    assert!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_child_notices
            .is_empty()
    );
    // Settle root back to Idle.
    rt.ingest_result(OperationResult::model_ok(
        root_m.runtime_incarnation,
        root_m.operation_id,
        root.clone(),
        root_m.run_id,
        root_m.step_id,
        root_m.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "got it")),
    ))
    .unwrap();
    rt.step(LogicalTime::from_millis(420)).unwrap();

    // --- Case C: Timeout BEFORE child settles (suppress_parent_notify = true -> suppress!) ---
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-sup"),
        c_after_suppress.clone(),
        "slow suppressed",
    )))
    .unwrap();
    let sc1 = rt.step(LogicalTime::from_millis(500)).unwrap();
    let m_sup = match &sc1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-sup"),
        thread_id: root.clone(),
        targets: vec![c_after_suppress.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(50), // deadline = 560
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(510)).unwrap();
    let sc2 = rt.step(LogicalTime::from_millis(560)).unwrap();
    assert!(sc2.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::WaitCompleted { result, .. } if result.timed_out
    )));

    rt.ingest_result(OperationResult::model_ok(
        m_sup.runtime_incarnation,
        m_sup.operation_id,
        c_after_suppress.clone(),
        m_sup.run_id,
        m_sup.step_id,
        m_sup.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "quiet")),
    ))
    .unwrap();
    let sc3 = rt.step(LogicalTime::from_millis(600)).unwrap();
    assert!(
        !sc3.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
    );
    assert!(
        !sc3.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::SubagentCompleted { .. })),
        "suppress_parent_notify=true must suppress SubagentCompleted"
    );
    assert!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_child_notices
            .is_empty()
    );

    // --- Case D: Exact same-tick collision (now == wait_deadline AND child ModelResult arrive together!) ---
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-same"),
        c_same_tick.clone(),
        "same tick",
    )))
    .unwrap();
    let sd1 = rt.step(LogicalTime::from_millis(700)).unwrap();
    let m_same = match &sd1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-same"),
        thread_id: root.clone(),
        targets: vec![c_same_tick.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(50), // deadline = 760
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(710)).unwrap();

    rt.ingest_result(OperationResult::model_ok(
        m_same.runtime_incarnation,
        m_same.operation_id,
        c_same_tick.clone(),
        m_same.run_id,
        m_same.step_id,
        m_same.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "same tick finish",
        )),
    ))
    .unwrap();
    let sd2 = rt.step(LogicalTime::from_millis(760)).unwrap();
    assert_eq!(
        sd2.events
            .iter()
            .filter(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
            .count(),
        1,
        "exact same-tick timeout + child completion must emit EXACTLY ONE WaitCompleted"
    );
    assert!(sd2.events.iter().any(|e| e.thread_id == root
        && matches!(
            &e.payload,
            RuntimeEventPayload::SubagentCompleted { child_thread_id, .. }
                if child_thread_id == &c_same_tick
        )));
}

#[test]
fn steer_during_waiting_agents_synthesizes_interrupted_by_steer_with_original_call_id_and_preserves_child()
 {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Ephemeral);
    c_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(c_spec).unwrap();

    // Start child running so wait_agents will block.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child"),
        child.clone(),
        "long child job",
    )))
    .unwrap();
    let sc = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_child = match &sc.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on child, got {other:?}"),
    };

    // Start root Run with mixed sequential batch: [read_file, wait_agents, read_file_2].
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "read then wait then read again",
    )))
    .unwrap();
    let sr1 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m_root1 = match &sr1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on root, got {other:?}"),
    };
    let root_run_id = m_root1.run_id;

    rt.ingest_result(OperationResult::model_ok(
        m_root1.runtime_incarnation,
        m_root1.operation_id,
        root.clone(),
        m_root1.run_id,
        m_root1.step_id,
        m_root1.attempt,
        false,
        assistant_tool_calls(vec![
            ToolCall {
                call_id: ToolCallId::new("call_read_before"),
                name: "read_file".to_string(),
                arguments: json!({"path": "before.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call_wait_orig"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root/child-1"], "mode": "all"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call_read_after"),
                name: "read_file".to_string(),
                arguments: json!({"path": "after.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    // Mixed batch MUST run strictly sequentially: only call_read_before starts first!
    let sr2 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(sr2.operations.len(), 1);
    let rt_before = match &sr2.operations[0] {
        Operation::RunTool(t) => t.clone(),
        other => panic!("expected RunTool for call_read_before, got {other:?}"),
    };
    assert_eq!(rt_before.call_id, ToolCallId::new("call_read_before"));

    // Finish call_read_before -> wait_agents executes -> root enters WaitingAgents!
    rt.ingest_result(OperationResult::tool_ok(
        rt_before.runtime_incarnation,
        rt_before.operation_id,
        root.clone(),
        rt_before.run_id,
        rt_before.step_id,
        rt_before.call_id,
        json!({"ok": "before"}),
    ))
    .unwrap();
    let sr3 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert!(
        !sr3.operations
            .iter()
            .any(|op| matches!(op, Operation::RunTool(_))),
        "call_read_after must NOT run while wait_agents is waiting"
    );

    // Send Steer during WaitingAgents!
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-takeover"),
        root.clone(),
        "stop waiting and answer now",
    )))
    .unwrap();
    let sr4 = rt.step(LogicalTime::from_millis(50)).unwrap();

    // Child MUST NOT be aborted!
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Running
    );
    assert!(
        !sr4.operations
            .iter()
            .any(|op| matches!(op, Operation::Cancel(_))),
        "Steer during WaitingAgents must NOT abort children"
    );

    // Parent immediately exits WaitingAgents, commits all 3 paired ToolResults in order,
    // injects Steer, and dispatches next RunModel reusing the same RunId!
    let root_view = rt.inspect_thread(&root).unwrap();
    assert_eq!(root_view.status, ThreadStatus::Running);
    assert!(root_view.active_wait.is_none());

    let (r_before, e_before, _) = find_tool_result_block(&root_view.transcript, "call_read_before");
    assert!(!e_before);
    assert_eq!(r_before["ok"], "before");

    let (r_wait, e_wait, extra_wait) =
        find_tool_result_block(&root_view.transcript, "call_wait_orig");
    assert!(e_wait);
    assert_eq!(r_wait["code"], "interrupted_by_steer");
    assert_eq!(extra_wait["error_code"], "interrupted_by_steer");
    assert_eq!(extra_wait["side_effect_status"], "none");

    let (r_after, e_after, extra_after) =
        find_tool_result_block(&root_view.transcript, "call_read_after");
    assert!(e_after);
    assert_eq!(r_after["code"], "skipped_by_steer");
    assert_eq!(extra_after["side_effect_status"], "none");

    let m_root2 = sr4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .expect("Steer must immediately dispatch next RunModel");
    assert_eq!(m_root2.run_id, root_run_id);
    assert!(
        m_root2.messages.last().is_some_and(|msg| {
            msg.role == MessageRole::User
                && msg.content == vec![ContentBlock::text("stop waiting and answer now")]
        }),
        "Steer text must be injected into next RunModel"
    );

    // When child subsequently settles, zero duplicate WaitCompleted and normal SubagentCompleted fires!
    rt.ingest_result(OperationResult::model_ok(
        m_child.runtime_incarnation,
        m_child.operation_id,
        child.clone(),
        m_child.run_id,
        m_child.step_id,
        m_child.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "child finished later",
        )),
    ))
    .unwrap();
    let sr5 = rt.step(LogicalTime::from_millis(60)).unwrap();
    assert!(
        !sr5.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
    );
    assert!(sr5.events.iter().any(|e| e.thread_id == root
        && matches!(
            &e.payload,
            RuntimeEventPayload::SubagentCompleted { child_thread_id, .. }
                if child_thread_id == &child
        )));
}

#[test]
fn abort_during_waiting_agents_releases_waiter_without_dangling_ref_or_aborting_children() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Ephemeral);
    c_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(c_spec).unwrap();

    // Start child running.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child"),
        child.clone(),
        "run",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_child = match &s1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on child, got {other:?}"),
    };

    // 1. Abort during wait_agents tool call!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "wait on child",
    )))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m_root = match &s2.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel on root, got {other:?}"),
    };
    rt.ingest_result(OperationResult::model_ok(
        m_root.runtime_incarnation,
        m_root.operation_id,
        root.clone(),
        m_root.run_id,
        m_root.step_id,
        m_root.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("call_wait_abort"),
            name: "wait_agents".to_string(),
            arguments: json!({"targets": ["root/child-1"]}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert!(rt.inspect_thread(&root).unwrap().active_wait.is_some());

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-tool-wait"),
        thread_id: root.clone(),
        reason: Some("cancel parent wait".to_string()),
    }))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(rt.inspect_thread(&root).unwrap().active_wait.is_none());
    assert_eq!(
        rt.inspect_thread(&child).unwrap().status,
        ThreadStatus::Running,
        "Aborting waiting parent must NOT abort child"
    );
    assert!(s3.events.iter().any(|e| e.thread_id == root
        && matches!(
            &e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Aborted {
                    side_effect_status: SideEffectStatus::None,
                    ..
                }
            }
        )));

    // 2. Abort during standalone RuntimeCommand::Wait!
    rt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("w-cmd"),
        thread_id: root.clone(),
        targets: vec![child.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(1_000),
    }))
    .unwrap();
    rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-cmd-wait"),
        thread_id: root.clone(),
        reason: Some("cancel cmd wait".to_string()),
    }))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(60)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(rt.inspect_thread(&root).unwrap().active_wait.is_none());
    assert_eq!(
        s4.next_wakeup, None,
        "released wait must not leave stale wakeup timer"
    );

    // Child finishes later -> zero duplicate WaitCompleted!
    rt.ingest_result(OperationResult::model_ok(
        m_child.runtime_incarnation,
        m_child.operation_id,
        child.clone(),
        m_child.run_id,
        m_child.step_id,
        m_child.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done")),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(70)).unwrap();
    assert!(
        !s5.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::WaitCompleted { .. }))
    );
}

#[test]
fn mixed_spawn_and_wait_batch_runs_strictly_in_order_and_fork_never_dangles_incomplete_tool_group()
{
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let pre_child = ThreadId::new("root/existing-child");

    // Attach root with a pre-existing incomplete assistant tool group (c_done paired, c_dangling unpaired!)
    // so we prove Fork strips the entire incomplete group and keeps ONLY the earlier complete prefix!
    let mut root_spec = AttachThreadSpec::new(root.clone(), PersistenceMode::Durable);
    root_spec.initial_entries = vec![
        TranscriptEntry {
            entry_id: agentkit_runtime_core::EntryId(1),
            parent_entry_id: None,
            logical_time: LogicalTime::from_millis(1),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage::text(MessageRole::User, "safe prefix msg"),
            },
        },
        TranscriptEntry {
            entry_id: agentkit_runtime_core::EntryId(2),
            parent_entry_id: Some(agentkit_runtime_core::EntryId(1)),
            logical_time: LogicalTime::from_millis(2),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::Assistant,
                    content: vec![
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("c_done"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "a"}),
                            extra: BTreeMap::new(),
                        },
                        ContentBlock::ToolUse {
                            call_id: ToolCallId::new("c_dangling"),
                            name: "read_file".to_string(),
                            arguments: json!({"path": "b"}),
                            extra: BTreeMap::new(),
                        },
                    ],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
        TranscriptEntry {
            entry_id: agentkit_runtime_core::EntryId(3),
            parent_entry_id: Some(agentkit_runtime_core::EntryId(2)),
            logical_time: LogicalTime::from_millis(3),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage {
                    role: MessageRole::Tool,
                    content: vec![ContentBlock::ToolResult {
                        call_id: ToolCallId::new("c_done"),
                        content: json!({"ok": true}),
                        is_error: false,
                        extra: BTreeMap::new(),
                    }],
                    provider_metadata: BTreeMap::new(),
                    extra: BTreeMap::new(),
                },
            },
        },
    ];
    root_spec.persisted_watermark = Some(agentkit_runtime_core::EntryId(3));
    rt.attach_thread(root_spec).unwrap();

    let mut existing_spec = AttachThreadSpec::new(pre_child.clone(), PersistenceMode::Ephemeral);
    existing_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(existing_spec).unwrap();

    // Start pre_child running so wait_agents will block after spawn_agent completes.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-pre"),
        pre_child.clone(),
        "run pre",
    )))
    .unwrap();
    let _ = rt.step(LogicalTime::from_millis(10)).unwrap();

    // Root issues mixed batch [spawn_agent(durable, fork), wait_agents([pre_child])].
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn then wait",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .unwrap();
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
                call_id: ToolCallId::new("c_sp"),
                name: "spawn_agent".to_string(),
                arguments: json!({"mode": "fork", "persistence_mode": "durable"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_wt"),
                name: "wait_agents".to_string(),
                arguments: json!({"targets": ["root/existing-child"]}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();

    // Step: call 0 (spawn_agent) emits ForkThread; call 1 (wait_agents) MUST NOT start yet!
    let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running,
        "wait_agents must NOT execute before preceding spawn_agent completes"
    );
    let fork_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::ForkThread(f) => Some(f.clone()),
            _ => None,
        })
        .expect("expected ForkThread");
    // Fork seed MUST strip the incomplete group (entries 2 & 3) and keep ONLY EntryId(1)!
    assert_eq!(fork_op.seed_entries.len(), 1);
    assert_eq!(
        fork_op.seed_entries[0].entry_id,
        agentkit_runtime_core::EntryId(1)
    );

    // Once ForkThread completes -> call 1 (wait_agents) immediately runs and enters WaitingAgents!
    rt.ingest_result(OperationResult::fork_thread_ok(
        fork_op.runtime_incarnation,
        fork_op.operation_id,
        fork_op.thread_id,
    ))
    .unwrap();
    let _s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );
}

#[test]
fn durable_spawn_approval_enforces_wal_barrier_and_create_stale_epoch_fences_runtime() {
    let mut cfg = collab_config();
    cfg.require_approval_for_spawn = true;
    cfg.max_active_main_runs = 1;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "spawn durable with approval",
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
            call_id: ToolCallId::new("c_sp_dur"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fresh", "persistence_mode": "durable"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();

    // WAL barrier: MUST emit PersistCommitBatch with ApprovalRequested BEFORE RequestApproval!
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert!(
        !s2.operations
            .iter()
            .any(|op| matches!(op, Operation::RequestApproval(_))),
        "Durable spawn approval must NOT emit RequestApproval before WAL ack"
    );
    let p2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("expected WAL PersistCommitBatch for ApprovalRequested");
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .unwrap();

    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let req = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(r) => Some(r.clone()),
            _ => None,
        })
        .expect("RequestApproval must emit after WAL ack");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Approve spawn -> emits CreateThread!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-dur"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id,
        args_hash: req.args_hash,
        policy_version: req.policy_version,
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let create_op = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CreateThread(c) => Some(c.clone()),
            _ => None,
        })
        .expect("approved durable spawn must emit CreateThread");

    // StaleOwnerEpoch on CreateThread MUST immediately fence the Runtime!
    rt.ingest_result(OperationResult::create_thread_err(
        create_op.runtime_incarnation,
        create_op.operation_id,
        create_op.thread_id,
        OperationError::storage(StorageFailureKind::StaleOwnerEpoch, "epoch fenced"),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert!(rt.inspect_graph().owner_fenced);
    assert!(
        s5.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::OwnerFenced { .. }))
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-after-fence"),
            root,
            "blocked",
        )))
        .unwrap_err(),
        CoreError::OwnerFenced
    );
}

#[test]
fn followup_during_waiting_agents_does_not_interrupt_wait_and_continues_same_run() {
    let mut cfg = collab_config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;

    let mut rt = Runtime::new(cfg, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    let mut c_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Ephemeral);
    c_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(c_spec).unwrap();

    // Start child running.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-child"),
        child.clone(),
        "work",
    )))
    .unwrap();
    let sc = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m_child = match &sc.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Start root and enter WaitingAgents via wait_agents.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "wait",
    )))
    .unwrap();
    let sr1 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let m_root1 = match &sr1.operations[0] {
        Operation::RunModel(m) => m.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };
    let run_id = m_root1.run_id;
    rt.ingest_result(OperationResult::model_ok(
        m_root1.runtime_incarnation,
        m_root1.operation_id,
        root.clone(),
        m_root1.run_id,
        m_root1.step_id,
        m_root1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("w1"),
            name: "wait_agents".to_string(),
            arguments: json!({"targets": ["root/child-1"]}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // FollowUp during WaitingAgents MUST NOT interrupt wait!
    rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        CommandId::new("fu-1"),
        root.clone(),
        "and format as markdown",
    )))
    .unwrap();
    let sf = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert!(
        sf.events
            .iter()
            .any(|e| matches!(e.payload, RuntimeEventPayload::FollowUpQueued))
    );

    // Child finishes -> wait resolves -> root step 2 returns text -> FollowUp continues SAME RunId!
    rt.ingest_result(OperationResult::model_ok(
        m_child.runtime_incarnation,
        m_child.operation_id,
        child.clone(),
        m_child.run_id,
        m_child.step_id,
        m_child.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "child ok")),
    ))
    .unwrap();
    let sr2 = rt.step(LogicalTime::from_millis(50)).unwrap();
    let m_root2 = sr2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::model_ok(
        m_root2.runtime_incarnation,
        m_root2.operation_id,
        root.clone(),
        m_root2.run_id,
        m_root2.step_id,
        m_root2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "summary")),
    ))
    .unwrap();
    let sr3 = rt.step(LogicalTime::from_millis(60)).unwrap();
    let m_root3 = sr3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root => Some(m.clone()),
            _ => None,
        })
        .expect("FollowUp should trigger continuation step on same RunId");
    assert_eq!(m_root3.run_id, run_id);
}
