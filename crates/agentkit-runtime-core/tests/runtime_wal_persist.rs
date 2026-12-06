use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, ApprovalDecision, ApprovalRejectionAction, ApprovalResolutionOutcome,
    AttachThreadSpec, CanonicalMessage, CloseThreadCommand, ColdThreadSpec, CommandId,
    ContentBlock, CoreError, EntryId, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationError, OperationErrorKind, OperationKind, OperationResult, PersistenceMode,
    PromptCommand, ResolveApprovalCommand, RunOutcome, RunPhase, Runtime, RuntimeCommand,
    RuntimeConfig, RuntimeEventPayload, SessionId, SetSystemPromptCommand, SideEffectStatus,
    SteerCommand, StorageFailureKind, SystemPrompt, ThreadId, ThreadStatus,
    ToolAuthorizationDecision, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind, jcs_sha256_value_hex,
};
use serde_json::json;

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

fn write_shared_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn write_seq_tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("2.0".to_string()),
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

#[test]
fn durable_non_read_only_run_tool_waits_for_wal_commit_with_assistant_and_tool_started_even_with_prior_persist_in_flight()
 {
    let mut config = RuntimeConfig::new(SessionId::new("wal-non-ro-tool"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![write_seq_tool_spec("write_file")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach");

    // Tick 1: Prompt -> RunModel MUST NOT block on pre-dispatch WAL barrier!
    // Both RunModel and PersistCommitBatch(user_msg) are emitted together.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "write output.txt",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunModel must dispatch immediately without waiting for WAL");
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("PersistCommitBatch for user prompt");
    assert_eq!(p1.batch.dirty_cuts.len(), 1);
    assert_eq!(p1.batch.dirty_cuts[0].entries.len(), 1);

    // Tick 2: ModelResult arrives WHILE p1 (user prompt persist) is STILL IN FLIGHT!
    let call_id = ToolCallId::new("call_write_wal");
    let args = json!({"path": "output.txt", "content": "hello"});
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: call_id.clone(),
            name: "write_file".to_string(),
            arguments: args.clone(),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    assert!(
        !s2.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "MUST NEVER emit non-read_only RunTool before WAL commit ack! ops={:?}",
        s2.operations
    );
    // Because p1 is still in flight, no second PersistCommitBatch is emitted yet.
    assert!(s2.operations.is_empty());
    let view_waiting = rt.inspect_thread(&root).unwrap();
    assert_eq!(view_waiting.status, ThreadStatus::Running);
    assert_eq!(view_waiting.run_phase, Some(RunPhase::AwaitingWal));

    // Tick 3: Earlier p1 (user prompt only) acks!
    // Barrier MUST NOT release prematurely because assistant_message + tool_started are NOT committed yet!
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id.clone(),
        p1.batch.checkpoint_id,
    ))
    .expect("p1 ok");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert!(
        !s3.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "Earlier persist ack (user prompt only) MUST NOT release tool_started WAL barrier!"
    );
    let p2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("PersistCommitBatch carrying assistant_message + tool_started");
    assert_eq!(p2.batch.dirty_cuts.len(), 1);
    let cut_entries = &p2.batch.dirty_cuts[0].entries;
    assert_eq!(cut_entries.len(), 2);
    assert!(matches!(
        &cut_entries[0].kind,
        TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant
    ));
    let expected_hash = jcs_sha256_value_hex(&args).unwrap();
    assert!(matches!(
        &cut_entries[1].kind,
        TranscriptEntryKind::ToolStarted {
            call_index: 0,
            call_id: cid,
            tool_name,
            args_hash,
            read_only: false,
            ..
        } if cid == &call_id && tool_name == "write_file" && args_hash == &expected_hash
    ));

    // Tick 4: WAL PersistCommitBatch p2 acks -> RunTool MUST emit IMMEDIATELY!
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id.clone(),
        p2.batch.checkpoint_id,
    ))
    .expect("p2 ok");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let run_tool = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool must emit immediately once WAL commit acks");
    assert_eq!(run_tool.call_id, call_id);
    assert!(!run_tool.read_only);
    assert_eq!(run_tool.canonical_arguments, args);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitTools)
    );
}

#[test]
fn durable_approval_and_post_approve_non_read_only_tool_both_enforce_wal_barriers() {
    let mut config = RuntimeConfig::new(SessionId::new("wal-approval-barrier"));
    config.tools = vec![write_seq_tool_spec("shell")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach");

    // Step 1: Prompt -> RunModel + Persist(user).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run shell",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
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

    // Step 2: Model calls shell -> AuthorizeTool emitted (no WAL barrier before AuthorizeTool).
    let call_id = ToolCallId::new("call_shell");
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: call_id.clone(),
            name: "shell".to_string(),
            arguments: json!({"cmd": "cargo test"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth_op = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::AuthorizeTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("AuthorizeTool");
    let p2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("safe-point PersistCommitBatch for assistant message");
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .unwrap();

    // Step 3: AuthorizeTool returns RequireApproval -> MUST emit PersistCommitBatch(approval_requested)
    // and MUST NOT emit Operation::RequestApproval before ack!
    let canonical = json!({"cmd": "cargo test --locked"});
    let decision = ToolAuthorizationDecision::require_approval(canonical.clone(), "pol-v3")
        .unwrap()
        .with_target_scope("shell:/repo")
        .with_approval_timeout_ms(5_000);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        decision,
    ))
    .unwrap();

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    assert!(
        !s3.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RequestApproval),
        "MUST NEVER emit RequestApproval before approval_requested WAL commit ack! ops={:?}",
        s3.operations
    );
    assert!(
        !s3.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::ApprovalRequested { .. })),
        "ApprovalRequested event must wait until WAL commit ack"
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitingWal)
    );

    let p3 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("WAL PersistCommitBatch containing approval_requested");
    assert_eq!(p3.batch.dirty_cuts.len(), 1);
    let logged_approval_op_id = match &p3.batch.dirty_cuts[0].entries[0].kind {
        TranscriptEntryKind::ApprovalRequested {
            operation_id,
            call_id: cid,
            policy_version,
            ..
        } => {
            assert_eq!(cid, &call_id);
            assert_eq!(policy_version, "pol-v3");
            *operation_id
        }
        other => panic!("expected ApprovalRequested transcript entry, got {other:?}"),
    };

    // Step 4: WAL p3 acks -> RequestApproval emits IMMEDIATELY with the exact persisted operation_id!
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id,
        p3.batch.checkpoint_id,
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let req_op = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RequestApproval(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RequestApproval emitted immediately after WAL ack");
    assert_eq!(req_op.operation_id, logged_approval_op_id);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Step 5: Human approves via ResolveApproval -> MUST emit PersistCommitBatch(approval_resolved + tool_started)
    // and MUST NOT emit RunTool before ack!
    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("approve-1"),
        thread_id: root.clone(),
        runtime_incarnation: req_op.runtime_incarnation,
        operation_id: req_op.operation_id,
        call_id: req_op.call_id.clone(),
        args_hash: req_op.args_hash.clone(),
        policy_version: req_op.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: Some("looks safe".to_string()),
    }))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    assert!(
        !s5.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "MUST NEVER emit non-read_only RunTool after ResolveApproval before WAL ack! ops={:?}",
        s5.operations
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitingWal)
    );

    let p4 = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("WAL PersistCommitBatch containing approval_resolved + tool_started");
    assert_eq!(p4.batch.dirty_cuts.len(), 1);
    let entries4 = &p4.batch.dirty_cuts[0].entries;
    assert_eq!(entries4.len(), 2);
    assert!(matches!(
        &entries4[0].kind,
        TranscriptEntryKind::ApprovalResolved {
            operation_id,
            call_id: cid,
            outcome: ApprovalResolutionOutcome::Approved,
            ..
        } if *operation_id == req_op.operation_id && cid == &call_id
    ));
    assert!(matches!(
        &entries4[1].kind,
        TranscriptEntryKind::ToolStarted {
            call_id: cid,
            read_only: false,
            ..
        } if cid == &call_id
    ));

    // Step 6: WAL p4 acks -> RunTool emits IMMEDIATELY with frozen canonical arguments!
    rt.ingest_result(OperationResult::persist_ok(
        p4.runtime_incarnation,
        p4.operation_id,
        p4.thread_id,
        p4.batch.checkpoint_id,
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).expect("s6");
    let run_tool = s6
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunTool emitted immediately after post-approve WAL ack");
    assert_eq!(run_tool.call_id, call_id);
    assert_eq!(run_tool.canonical_arguments, canonical);
}

#[test]
fn durable_read_only_tools_and_run_model_do_not_block_on_pre_dispatch_wal_while_mixed_shared_batch_gates_only_non_ro_and_approvals()
 {
    let mut config = RuntimeConfig::new(SessionId::new("wal-ro-vs-non-ro"));
    config.tools = vec![
        read_tool_spec("read_file"),
        write_shared_tool_spec("append_log"),
    ];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach");

    // Prompt -> RunModel dispatched immediately in same tick as PersistCommitBatch.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "read and append",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .expect("RunModel must not block on WAL");
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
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

    // Shared batch: c0 = read_file (read_only, Allow), c1 = append_log (non-read_only, Allow),
    // c2 = read_file (read_only, RequireApproval).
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
                call_id: ToolCallId::new("c0_ro"),
                name: "read_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c1_write"),
                name: "append_log".to_string(),
                arguments: json!({"line": "x"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2_appr"),
                name: "read_file".to_string(),
                arguments: json!({"path": "secret.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth_ops: Vec<_> = s2
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(auth_ops.len(), 3);
    let p2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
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

    // Return AuthorizeTool decisions for all 3 in one tick!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[0].runtime_incarnation,
        auth_ops[0].operation_id,
        root.clone(),
        auth_ops[0].run_id,
        auth_ops[0].step_id,
        auth_ops[0].call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"path": "a.rs"})).unwrap(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[1].runtime_incarnation,
        auth_ops[1].operation_id,
        root.clone(),
        auth_ops[1].run_id,
        auth_ops[1].step_id,
        auth_ops[1].call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"line": "x"})).unwrap(),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[2].runtime_incarnation,
        auth_ops[2].operation_id,
        root.clone(),
        auth_ops[2].run_id,
        auth_ops[2].step_id,
        auth_ops[2].call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"path": "secret.rs"}), "pol-1").unwrap(),
    ))
    .unwrap();

    // Step 3:
    // - c0_ro (read_only Allow) MUST emit RunTool IMMEDIATELY without blocking on WAL!
    // - c1_write (non-read_only Allow) MUST NOT emit RunTool yet!
    // - c2_appr (RequireApproval, even on read_only tool!) MUST NOT emit RequestApproval yet!
    // - ONE coalesced PersistCommitBatch contains [ToolStarted(c1_write), ApprovalRequested(c2_appr)]!
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run_tools_s3: Vec<_> = s3
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(run_tools_s3.len(), 1);
    assert_eq!(run_tools_s3[0].call_id, ToolCallId::new("c0_ro"));
    assert!(run_tools_s3[0].read_only);
    assert!(
        !s3.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RequestApproval),
        "RequestApproval must wait for WAL ack even on read_only tool"
    );
    let p3 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("coalesced WAL batch");
    assert_eq!(p3.batch.dirty_cuts[0].entries.len(), 2);

    // Step 4: WAL p3 acks -> BOTH RunTool(c1_write) AND RequestApproval(c2_appr) emit immediately!
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id,
        p3.batch.checkpoint_id,
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    assert!(s4.operations.iter().any(|op| matches!(
        op,
        Operation::RunTool(t) if t.call_id == ToolCallId::new("c1_write") && !t.read_only
    )));
    assert!(s4.operations.iter().any(|op| matches!(
        op,
        Operation::RequestApproval(r) if r.call_id == ToolCallId::new("c2_appr")
    )));
}

#[test]
fn ephemeral_thread_emits_zero_persist_and_zero_load_operations_across_full_lifecycle() {
    let mut config = RuntimeConfig::new(SessionId::new("ephemeral-zero-persist"));
    config.tools = vec![write_seq_tool_spec("shell")];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("ephemeral-root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let assert_zero_storage_ops = |ops: &[Operation], label: &str| {
        for op in ops {
            assert!(
                !matches!(
                    op.kind(),
                    OperationKind::PersistCommitBatch | OperationKind::LoadThread
                ),
                "Ephemeral thread MUST emit zero PersistCommitBatch/LoadThread at `{label}`, got {op:?}"
            );
        }
    };

    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp1"), root.clone(), "ephemeral sys"),
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run shell",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    assert_zero_storage_ops(&s1.operations, "prompt");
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
            arguments: json!({"cmd": "echo hi"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_zero_storage_ops(&s2.operations, "authorize");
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
        auth.call_id.clone(),
        ToolAuthorizationDecision::require_approval(json!({"cmd": "echo hi"}), "pol-1").unwrap(),
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_zero_storage_ops(&s3.operations, "request_approval");
    let req = match &s3.operations[0] {
        Operation::RequestApproval(op) => op.clone(),
        other => panic!("expected RequestApproval immediately for Ephemeral, got {other:?}"),
    };

    rt.ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
        command_id: CommandId::new("app1"),
        thread_id: root.clone(),
        runtime_incarnation: req.runtime_incarnation,
        operation_id: req.operation_id,
        call_id: req.call_id.clone(),
        args_hash: req.args_hash.clone(),
        policy_version: req.policy_version.clone(),
        decision: ApprovalDecision::Approve,
        reason: None,
    }))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert_zero_storage_ops(&s4.operations, "run_tool");
    let tool = match &s4.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool immediately for Ephemeral, got {other:?}"),
    };

    rt.ingest_result(OperationResult::tool_ok(
        tool.runtime_incarnation,
        tool.operation_id,
        root.clone(),
        tool.run_id,
        tool.step_id,
        tool.call_id.clone(),
        json!({"ok": true}),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert_zero_storage_ops(&s5.operations, "model_step_2");
    let m2 = match &s5.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel step 2, got {other:?}"),
    };

    rt.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "all done")),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(60)).unwrap();
    assert_zero_storage_ops(&s6.operations, "settled");
    assert!(s6.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Settled { .. }
        }
    )));

    // Second run aborted -> still zero storage ops and zero uncommitted dirty cuts.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2"),
        root.clone(),
        "abort me",
    )))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(70)).unwrap();
    assert_zero_storage_ops(&s7.operations, "p2");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("ab1"),
        thread_id: root.clone(),
        reason: Some("cancel".to_string()),
    }))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(80)).unwrap();
    assert_zero_storage_ops(&s8.operations, "abort");
    assert!(rt.uncommitted_dirty_cuts().is_empty());
}

#[test]
fn transient_persist_failure_pauses_affected_durable_thread_retries_via_next_wakeup_and_does_not_block_ephemeral_sibling()
 {
    let mut config = RuntimeConfig::new(SessionId::new("persist-retry-backoff"));
    config.tools = vec![
        read_tool_spec("read_file"),
        write_seq_tool_spec("write_file"),
    ];
    config.max_persist_retries = 2;
    config.persist_retry_initial_backoff_ms = Some(100);
    config.persist_retry_max_backoff_ms = Some(1_000);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let durable = ThreadId::new("durable");
    let ephemeral = ThreadId::new("ephemeral");
    rt.attach_thread(AttachThreadSpec::new(
        durable.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        ephemeral.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    // Prompt durable thread -> RunModel + PersistCommitBatch #1.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-dur"),
        durable.clone(),
        "do durable work",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(100)).unwrap();
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();

    // Persist #1 fails transiently at t=120 -> backoff retry #1 scheduled at t=220 (100ms).
    // Simultaneously, m1 completes with a tool call! Because durable thread is paused by
    // transient persist failure, Runtime MUST NOT advance durable (no AuthorizeTool emitted!).
    rt.ingest_result(OperationResult::persist_err(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id.clone(),
        p1.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "sqlite busy"),
    ))
    .unwrap();
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        durable.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_paused"),
            name: "read_file".to_string(),
            arguments: json!({"path": "a.rs"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(120)).unwrap();
    assert!(
        s2.operations.is_empty(),
        "affected durable thread must pause advancement and wait for backoff, got {:?}",
        s2.operations
    );
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(220)));
    assert!(s2.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::PersistRetryScheduled {
            failed_attempt: 1,
            next_attempt: 2,
            retry_at,
            failure_kind: StorageFailureKind::Transient,
            ..
        } if retry_at == LogicalTime::from_millis(220)
    )));

    // Meanwhile at t=150 (before retry_at=220), Ephemeral sibling thread MUST advance normally!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-eph"),
        ephemeral.clone(),
        "fast ephemeral",
    )))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(150)).unwrap();
    assert_eq!(s3.operations.len(), 1);
    assert!(matches!(
        &s3.operations[0],
        Operation::RunModel(op) if op.thread_id == ephemeral
    ));
    assert_eq!(s3.next_wakeup, Some(LogicalTime::from_millis(220)));

    // One ms before deadline (t=219): still no persist retry emitted!
    let s4 = rt.step(LogicalTime::from_millis(219)).unwrap();
    assert!(s4.operations.is_empty());
    assert_eq!(s4.next_wakeup, Some(LogicalTime::from_millis(220)));

    // Exact deadline (t=220): retry #1 (attempt 2) PersistCommitBatch MUST emit with BOTH
    // user prompt and assistant message entries!
    let s5 = rt.step(LogicalTime::from_millis(220)).unwrap();
    let p2 = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("retry #1 PersistCommitBatch at exact next_wakeup");
    assert_eq!(p2.batch.dirty_cuts[0].entries.len(), 2);
    // Durable thread stays paused until p2 actually succeeds!
    assert!(
        !s5.operations
            .iter()
            .any(|op| op.kind() == OperationKind::AuthorizeTool)
    );

    // Retry #1 ALSO fails transiently at t=230 -> exponential backoff 200ms -> retry #2 at t=430!
    rt.ingest_result(OperationResult::persist_err(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id.clone(),
        p2.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "disk busy again"),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(230)).unwrap();
    assert!(s6.operations.is_empty());
    assert_eq!(s6.next_wakeup, Some(LogicalTime::from_millis(430)));

    // At t=430 -> retry #2 (attempt 3) emits and SUCCEEDS at t=440 -> durable thread unpauses
    // and IMMEDIATELY emits AuthorizeTool(c_paused)!
    let s7 = rt.step(LogicalTime::from_millis(430)).unwrap();
    let p3 = s7
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("retry #2 PersistCommitBatch");
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id.clone(),
        p3.batch.checkpoint_id,
    ))
    .unwrap();
    let s8 = rt.step(LogicalTime::from_millis(440)).unwrap();
    assert!(s8.operations.iter().any(|op| matches!(
        op,
        Operation::AuthorizeTool(a) if a.thread_id == durable && a.call_id == ToolCallId::new("c_paused")
    )));
    assert!(rt.uncommitted_dirty_cuts().is_empty());
}

#[test]
fn abort_and_close_thread_penetrate_during_persist_retry_backoff_and_closing_converges_on_exhaustion()
 {
    let mut config = RuntimeConfig::new(SessionId::new("persist-retry-penetration"));
    config.max_persist_retries = 1;
    config.persist_retry_initial_backoff_ms = Some(100);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let t_abort = ThreadId::new("t-abort");
    let t_close = ThreadId::new("t-close");
    rt.attach_thread(AttachThreadSpec::new(
        t_abort.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        t_close.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    // Start both Durable threads -> coalesced PersistCommitBatch #1 covers both.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-abort"),
        t_abort.clone(),
        "will abort during retry",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-close"),
        t_close.clone(),
        "will close during retry",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(p1.batch.dirty_cuts.len(), 2);

    // Fail p1 transiently -> both threads enter backoff until t=120.
    rt.ingest_result(OperationResult::persist_err(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "busy"),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(120)));

    // During retry backoff (t=50): Abort penetrates on t_abort, CloseThread penetrates on t_close!
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("ab-1"),
        thread_id: t_abort.clone(),
        reason: Some("user aborted during backoff".to_string()),
    }))
    .expect("Abort MUST be admitted during persist retry backoff");
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cl-1"),
        thread_id: t_close.clone(),
    }))
    .expect("CloseThread MUST be admitted during persist retry backoff");

    let s3 = rt.step(LogicalTime::from_millis(50)).unwrap();
    // Both runs immediately settle as Aborted and cancel their in-flight RunModel ops!
    assert_eq!(
        s3.operations
            .iter()
            .filter(|op| op.kind() == OperationKind::Cancel)
            .count(),
        2
    );
    assert!(s3.events.iter().any(|ev| {
        ev.thread_id == t_abort
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted { .. }
                }
            )
    }));
    assert!(s3.events.iter().any(|ev| {
        ev.thread_id == t_close
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted { .. }
                }
            )
    }));
    assert_eq!(
        rt.inspect_thread(&t_abort).unwrap().status,
        ThreadStatus::Idle
    );
    assert_eq!(
        rt.inspect_thread(&t_close).unwrap().status,
        ThreadStatus::Closing
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // Commands on Closing t_close are rejected immediately with ThreadClosed.
    let err = rt
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-after-close"),
            t_close.clone(),
            "rejected",
        )))
        .expect_err("Closing thread must reject Prompt");
    assert!(matches!(
        err,
        CoreError::ThreadClosed {
            status: ThreadStatus::Closing,
            ..
        }
    ));

    // At t=120 retry #1 fires and ALSO fails -> retries exhausted (max_persist_retries = 1)!
    let s4 = rt.step(LogicalTime::from_millis(120)).unwrap();
    let p2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::persist_err(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "still failing"),
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(130)).unwrap();
    assert_eq!(s5.next_wakeup, None);
    // t_close converges cleanly from Closing -> Closed (never stuck!), while preserving its DirtyCut!
    assert_eq!(
        rt.inspect_thread(&t_close).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(s5.events.iter().any(|ev| {
        ev.thread_id == t_close && matches!(ev.payload, RuntimeEventPayload::ThreadClosed)
    }));
    // Uncommitted DirtyCuts preserved for both threads!
    assert_eq!(rt.uncommitted_dirty_cuts().len(), 2);
}

#[test]
fn persist_retry_exhaustion_settles_active_run_as_persistence_failed_errored_stops_loop_and_preserves_dirty_cut()
 {
    let mut config = RuntimeConfig::new(SessionId::new("persist-exhaustion"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![write_seq_tool_spec("write_file")];
    config.max_persist_retries = 2;
    config.persist_retry_initial_backoff_ms = Some(50);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    // Prompt -> RunModel + Persist #1 (commit user prompt cleanly first).
    let cmd1 = CommandId::new("p1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd1.clone(),
        root.clone(),
        "write file",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) => Some(op.clone()),
            _ => None,
        })
        .unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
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

    // Model calls non-read_only write_file -> hits WAL barrier -> emits Persist #2 (attempt 1).
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_write"),
            name: "write_file".to_string(),
            arguments: json!({"path": "x.txt"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let mut current_persist = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(op) => Some(op.clone()),
            _ => None,
        })
        .expect("WAL persist attempt 1");
    assert!(
        !s2.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool)
    );

    // Fail attempt 1 (t=30 -> wakeup 80), fail attempt 2 (t=90 -> wakeup 190), fail attempt 3 (exhausts!).
    let mut t = 30u64;
    for expected_backoff in [50u64, 100u64] {
        rt.ingest_result(OperationResult::persist_err(
            current_persist.runtime_incarnation,
            current_persist.operation_id,
            current_persist.thread_id.clone(),
            current_persist.batch.checkpoint_id,
            OperationError::storage(StorageFailureKind::Transient, "disk full"),
        ))
        .unwrap();
        let fail_step = rt.step(LogicalTime::from_millis(t)).unwrap();
        assert_eq!(
            fail_step.next_wakeup,
            Some(LogicalTime::from_millis(t + expected_backoff))
        );
        t += expected_backoff;
        let retry_step = rt.step(LogicalTime::from_millis(t)).unwrap();
        current_persist = retry_step
            .operations
            .iter()
            .find_map(|op| match op {
                Operation::PersistCommitBatch(op) => Some(op.clone()),
                _ => None,
            })
            .expect("retry PersistCommitBatch");
        assert!(
            !retry_step
                .operations
                .iter()
                .any(|op| op.kind() == OperationKind::RunTool)
        );
        t += 10;
    }

    // Attempt 3 (final retry) fails -> MUST exhaust max_persist_retries=2!
    rt.ingest_result(OperationResult::persist_err(
        current_persist.runtime_incarnation,
        current_persist.operation_id,
        current_persist.thread_id.clone(),
        current_persist.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "disk full permanently"),
    ))
    .unwrap();
    let exhausted = rt.step(LogicalTime::from_millis(t)).unwrap();
    assert_eq!(
        exhausted.next_wakeup, None,
        "must not schedule further retries after exhaustion"
    );
    assert!(
        !exhausted
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::PersistCommitBatch),
        "must NOT enter infinite persist retry loop in same tick after exhaustion!"
    );
    assert!(
        !exhausted
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunTool),
        "non-read_only RunTool must NEVER have been emitted"
    );
    assert!(exhausted.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&cmd1)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { error }
                } if error.code == "persistence_failed"
                    && error.kind == OperationErrorKind::Storage {
                        failure_kind: StorageFailureKind::PersistenceFailed
                    }
                    && error.side_effect_status == SideEffectStatus::None
            )
    }));

    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Errored);
    assert_eq!(view.active_run_id, None);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);

    // Subsequent idle step MUST still emit zero PersistCommitBatch (no retry loop!),
    // while uncommitted_dirty_cuts() preserves all uncommitted entries for recovery/shutdown!
    let idle_step = rt.step(LogicalTime::from_millis(t + 1000)).unwrap();
    assert!(idle_step.operations.is_empty());
    assert_eq!(idle_step.next_wakeup, None);

    let cuts = rt.uncommitted_dirty_cuts();
    assert_eq!(cuts.len(), 1);
    assert_eq!(cuts[0].thread_id, root);
    assert_eq!(cuts[0].previous_watermark, view.persisted_watermark);
    assert!(!cuts[0].entries.is_empty());

    // Once storage recovers, a fresh Prompt on Errored thread resumes with a fresh retry budget!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-recover"),
        root.clone(),
        "try again",
    )))
    .expect("Errored thread admits fresh Prompt");
    let rec_step = rt.step(LogicalTime::from_millis(t + 2000)).unwrap();
    assert!(
        rec_step
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunModel)
    );
    let rec_persist = rec_step
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("fresh Prompt resets exhausted persist budget and flushes all uncommitted entries");
    assert_eq!(
        rec_persist.batch.dirty_cuts[0].previous_watermark,
        view.persisted_watermark
    );
}

#[test]
fn stale_owner_epoch_never_retries_fences_entire_runtime_cancels_active_work_and_rejects_all_mutations()
 {
    let mut config = RuntimeConfig::new(SessionId::new("owner-fenced-core"));
    config.max_persist_retries = 5; // Must NEVER retry on StaleOwnerEpoch despite retry budget!
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");

    let durable = ThreadId::new("durable");
    let ephemeral = ThreadId::new("ephemeral");
    rt.attach_thread(AttachThreadSpec::new(
        durable.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(
        ephemeral.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    // Start Durable thread -> emits RunModel + PersistCommitBatch.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        durable.clone(),
        "hello",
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

    // Same tick: StaleOwnerEpoch arrives on PersistCommitBatch AND a Prompt on ephemeral sibling
    // was buffered before step()! Runtime MUST fence immediately, NEVER retry, cancel active
    // RunModel, and NOT dispatch RunModel for the buffered ephemeral prompt!
    rt.ingest_result(OperationResult::persist_err(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
        OperationError::storage(
            StorageFailureKind::StaleOwnerEpoch,
            "lease superseded by epoch 5",
        ),
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-eph-same-tick"),
        ephemeral.clone(),
        "must not advance when runtime fences",
    )))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        s2.next_wakeup, None,
        "OwnerFenced must schedule zero wakeups"
    );
    assert!(
        !s2.operations
            .iter()
            .any(|op| op.kind() == OperationKind::PersistCommitBatch),
        "StaleOwnerEpoch MUST NEVER retry PersistCommitBatch"
    );
    assert!(
        !s2.operations
            .iter()
            .any(|op| op.kind() == OperationKind::RunModel),
        "OwnerFenced runtime must not dispatch new RunModel ops"
    );
    assert!(
        s2.operations.iter().any(|op| matches!(
            op,
            Operation::Cancel(c) if c.target_operation_id == m1.operation_id
        )),
        "OwnerFenced should cancel active in-flight operations"
    );
    assert!(s2.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::OwnerFenced { message } if message.contains("epoch 5")
    )));
    assert!(rt.inspect_graph().owner_fenced);
    assert!(rt.snapshot().owner_fenced);

    // Every mutating entry MUST reject with CoreError::OwnerFenced (zero guard bypasses).
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-after-fence"),
            ephemeral.clone(),
            "rejected",
        )))
        .expect_err("ingest_command must reject when OwnerFenced"),
        CoreError::OwnerFenced
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("cl-after-fence"),
            thread_id: durable.clone(),
        }))
        .expect_err("CloseThread must reject when OwnerFenced"),
        CoreError::OwnerFenced
    );
    assert_eq!(
        rt.attach_thread(AttachThreadSpec::new(
            ThreadId::new("new-thread"),
            PersistenceMode::Ephemeral,
        ))
        .expect_err("attach_thread must reject when OwnerFenced"),
        CoreError::OwnerFenced
    );
    assert_eq!(
        rt.register_cold_thread(ColdThreadSpec {
            thread_id: ThreadId::new("new-cold"),
            parent_thread_id: None,
            persisted_watermark: None,
            leaf_id: None,
        })
        .expect_err("register_cold_thread must reject when OwnerFenced"),
        CoreError::OwnerFenced
    );

    // Uncommitted DirtyCuts remain preserved for ShutdownReport / manual recovery.
    assert_eq!(rt.uncommitted_dirty_cuts().len(), 1);
    assert_eq!(rt.uncommitted_dirty_cuts()[0].thread_id, durable);

    // Later idle step remains fenced with zero ops and zero wakeups.
    let s3 = rt.step(LogicalTime::from_millis(500)).unwrap();
    assert!(s3.operations.is_empty());
    assert_eq!(s3.next_wakeup, None);
}

#[test]
fn cold_durable_thread_prompt_transitions_to_loading_emits_load_thread_hydrates_and_seamlessly_starts_run()
 {
    let config = RuntimeConfig::new(SessionId::new("cold-load-basic"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("cold-root");

    let cold_view = rt
        .register_cold_thread(ColdThreadSpec {
            thread_id: root.clone(),
            parent_thread_id: None,
            persisted_watermark: Some(EntryId(3)),
            leaf_id: Some(EntryId(3)),
        })
        .expect("register cold");
    assert_eq!(cold_view.status, ThreadStatus::Idle);
    assert!(!cold_view.loaded);
    assert!(cold_view.transcript.is_empty());

    // Submit Prompt on cold thread -> transitions to Loading + emits ONLY LoadThread
    // (ZERO RunModel, ZERO PersistCommitBatch, holds 0 active slots!).
    let prompt_cmd = CommandId::new("p-cold-1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        prompt_cmd.clone(),
        root.clone(),
        "continue from history",
    )))
    .expect("prompt admitted on cold Idle thread");

    let s1 = rt.step(LogicalTime::from_millis(100)).unwrap();
    assert_eq!(s1.operations.len(), 1);
    let load_op = match &s1.operations[0] {
        Operation::LoadThread(op) => op.clone(),
        other => panic!("expected Operation::LoadThread, got {other:?}"),
    };
    assert_eq!(load_op.thread_id, root);

    let loading_view = rt.inspect_thread(&root).unwrap();
    assert_eq!(loading_view.status, ThreadStatus::Loading);
    assert!(!loading_view.loaded);
    assert_eq!(rt.inspect_graph().active_main_runs, 0);
    assert!(rt.uncommitted_dirty_cuts().is_empty());

    // Second Prompt while Loading MUST be rejected as ThreadBusy(Loading)!
    let busy_err = rt
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-cold-dup"),
            root.clone(),
            "too soon",
        )))
        .expect_err("second prompt during Loading must fail");
    assert!(matches!(
        busy_err,
        CoreError::ThreadBusy {
            status: ThreadStatus::Loading,
            ..
        }
    ));

    // Hydrate historical entries (SystemPrompt v2 + prior User + prior Assistant) up to EntryId(3).
    let hydrated_sp = SystemPrompt::with_version("hydrated coding rules", 2);
    let historical_entries = vec![
        TranscriptEntry {
            entry_id: EntryId(1),
            parent_entry_id: None,
            logical_time: LogicalTime::from_millis(10),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::SystemPrompt {
                system_prompt: hydrated_sp.clone(),
            },
        },
        TranscriptEntry {
            entry_id: EntryId(2),
            parent_entry_id: Some(EntryId(1)),
            logical_time: LogicalTime::from_millis(20),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage::text(MessageRole::User, "prior question"),
            },
        },
        TranscriptEntry {
            entry_id: EntryId(3),
            parent_entry_id: Some(EntryId(2)),
            logical_time: LogicalTime::from_millis(30),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage::text(MessageRole::Assistant, "prior answer"),
            },
        },
    ];

    rt.ingest_result(OperationResult::load_thread_ok(
        load_op.runtime_incarnation,
        load_op.operation_id,
        root.clone(),
        historical_entries,
        Some(EntryId(3)),
        Some(EntryId(3)),
    ))
    .expect("ingest load_thread_ok");

    // Step 2: Seamlessly hydrates transcript + leaf_id + system_prompt AND starts the Run!
    let s2 = rt.step(LogicalTime::from_millis(120)).unwrap();
    assert!(s2.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::ThreadLoaded {
            entry_count: 3,
            leaf_id: Some(EntryId(3)),
            persisted_watermark: Some(EntryId(3)),
        }
    )));
    assert!(s2.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&prompt_cmd)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunStarted {
                    prompt_entry_id: EntryId(4)
                }
            )
    }));

    // RunModel MUST include hydrated SystemPrompt + prior User + prior Assistant + new User prompt!
    let m1 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .expect("RunModel seamlessly dispatched after cold LoadThread");
    assert_eq!(m1.system_prompt, Some(hydrated_sp));
    assert_eq!(m1.messages.len(), 4);
    assert_eq!(m1.messages[0].role, MessageRole::System);
    assert_eq!(
        m1.messages[1].content,
        vec![ContentBlock::text("prior question")]
    );
    assert_eq!(
        m1.messages[2].content,
        vec![ContentBlock::text("prior answer")]
    );
    assert_eq!(
        m1.messages[3].content,
        vec![ContentBlock::text("continue from history")]
    );

    // PersistCommitBatch MUST carry contiguous previous_watermark=EntryId(3) and new EntryId(4)
    // with parent_entry_id=Some(EntryId(3))!
    let p1 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("PersistCommitBatch for newly appended prompt entry");
    assert_eq!(p1.batch.dirty_cuts.len(), 1);
    assert_eq!(p1.batch.dirty_cuts[0].previous_watermark, Some(EntryId(3)));
    assert_eq!(p1.batch.dirty_cuts[0].new_watermark, Some(EntryId(4)));
    assert_eq!(p1.batch.dirty_cuts[0].entries.len(), 1);
    assert_eq!(p1.batch.dirty_cuts[0].entries[0].entry_id, EntryId(4));
    assert_eq!(
        p1.batch.dirty_cuts[0].entries[0].parent_entry_id,
        Some(EntryId(3))
    );

    let loaded_view = rt.inspect_thread(&root).unwrap();
    assert!(loaded_view.loaded);
    assert_eq!(loaded_view.status, ThreadStatus::Running);
    assert_eq!(loaded_view.leaf_id, Some(EntryId(4)));
    assert_eq!(loaded_view.persisted_watermark, Some(EntryId(3)));
    assert_eq!(loaded_view.entry_count, 4);
}

#[test]
fn cold_load_handles_full_slot_pool_load_failure_retry_and_abort_during_loading() {
    let mut config = RuntimeConfig::new(SessionId::new("cold-load-edge-cases"));
    config.max_active_main_runs = 1;
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");

    let hot = ThreadId::new("hot");
    let cold_queued = ThreadId::new("cold-queued");
    let cold_fail = ThreadId::new("cold-fail");
    let cold_abort = ThreadId::new("cold-abort");

    rt.attach_thread(AttachThreadSpec::new(
        hot.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();
    for tid in [&cold_queued, &cold_fail, &cold_abort] {
        rt.register_cold_thread(ColdThreadSpec {
            thread_id: tid.clone(),
            parent_thread_id: None,
            persisted_watermark: None,
            leaf_id: None,
        })
        .unwrap();
    }

    // Fill the sole main run slot with `hot`.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-hot"),
        hot.clone(),
        "occupy slot",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-cold-q"),
        cold_queued.clone(),
        "load while slot full",
    )))
    .unwrap();
    let cmd_fail = CommandId::new("p-cold-fail");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_fail.clone(),
        cold_fail.clone(),
        "load will fail",
    )))
    .unwrap();
    let cmd_abort = CommandId::new("p-cold-abort");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        cmd_abort.clone(),
        cold_abort.clone(),
        "abort while loading",
    )))
    .unwrap();

    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    let load_q = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == cold_queued => Some(l.clone()),
            _ => None,
        })
        .expect("LoadThread for cold_queued");
    let load_fail = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == cold_fail => Some(l.clone()),
            _ => None,
        })
        .expect("LoadThread for cold_fail");
    let load_abort = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == cold_abort => Some(l.clone()),
            _ => None,
        })
        .expect("LoadThread for cold_abort");

    // 1) cold_queued finishes LoadThread while slot pool is full -> hydrates cleanly and waits in AwaitingSlot!
    rt.ingest_result(OperationResult::load_thread_ok(
        load_q.runtime_incarnation,
        load_q.operation_id,
        cold_queued.clone(),
        Vec::new(),
        None,
        None,
    ))
    .unwrap();
    // 2) cold_fail fails LoadThread -> settles pending Prompt as Failed + transitions to Errored (loaded=false)!
    rt.ingest_result(OperationResult::load_thread_err(
        load_fail.runtime_incarnation,
        load_fail.operation_id,
        cold_fail.clone(),
        OperationError::storage(StorageFailureKind::NotFound, "thread missing"),
    ))
    .unwrap();
    // 3) cold_abort is Aborted while Loading -> cancels LoadThread + settles pending Prompt as Aborted(None)!
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("ab-load"),
        thread_id: cold_abort.clone(),
        reason: Some("cancelled load".to_string()),
    }))
    .unwrap();

    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let view_q = rt.inspect_thread(&cold_queued).unwrap();
    assert!(view_q.loaded);
    assert_eq!(view_q.status, ThreadStatus::Running);
    assert_eq!(view_q.run_phase, Some(RunPhase::AwaitingSlot));

    let view_fail = rt.inspect_thread(&cold_fail).unwrap();
    assert!(!view_fail.loaded);
    assert_eq!(view_fail.status, ThreadStatus::Errored);
    assert!(s2.events.iter().any(|ev| {
        ev.thread_id == cold_fail
            && ev.command_id.as_ref() == Some(&cmd_fail)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { .. }
                }
            )
    }));

    let view_abort = rt.inspect_thread(&cold_abort).unwrap();
    assert!(!view_abort.loaded);
    assert_eq!(view_abort.status, ThreadStatus::Idle);
    assert!(s2.operations.iter().any(|op| matches!(
        op,
        Operation::Cancel(c)
            if c.target_operation_id == load_abort.operation_id
                && c.target_operation_kind == OperationKind::LoadThread
    )));
    assert!(s2.events.iter().any(|ev| {
        ev.thread_id == cold_abort
            && ev.command_id.as_ref() == Some(&cmd_abort)
            && matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted {
                        side_effect_status: SideEffectStatus::None,
                        ..
                    }
                }
            )
    }));

    // Late LoadThread result for aborted cold_abort MUST be diagnostically ignored (not corrupt state)!
    rt.ingest_result(OperationResult::load_thread_ok(
        load_abort.runtime_incarnation,
        load_abort.operation_id,
        cold_abort.clone(),
        Vec::new(),
        None,
        None,
    ))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert!(s3.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_id,
            operation_kind: OperationKind::LoadThread,
            reason: IgnoredResultReason::Late,
            ..
        } if operation_id == load_abort.operation_id
    )));
    assert!(!rt.inspect_thread(&cold_abort).unwrap().loaded);
}

#[test]
fn max_persist_retries_zero_exhausts_immediately_and_close_during_backoff_converges_on_retry_success()
 {
    // Part A: max_persist_retries == 0 exhausts immediately on first transient failure (0 retries).
    let mut cfg0 = RuntimeConfig::new(SessionId::new("zero-persist-retries"));
    cfg0.max_persist_retries = 0;
    let mut rt0 = Runtime::new(cfg0, LogicalTime::from_millis(0)).unwrap();
    let r0 = ThreadId::new("root");
    rt0.attach_thread(AttachThreadSpec::new(r0.clone(), PersistenceMode::Durable))
        .unwrap();
    let p_cmd = CommandId::new("p0");
    rt0.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        p_cmd.clone(),
        r0.clone(),
        "fail immediately",
    )))
    .unwrap();
    let s1 = rt0.step(LogicalTime::from_millis(10)).unwrap();
    let p1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt0.ingest_result(OperationResult::persist_err(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "busy"),
    ))
    .unwrap();
    let s2 = rt0.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(s2.next_wakeup, None);
    assert!(s2.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&p_cmd)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Failed { error }
                } if error.code == "persistence_failed"
            )
    }));
    assert_eq!(
        rt0.inspect_thread(&r0).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(rt0.uncommitted_dirty_cuts().len(), 1);

    // Part B: CloseThread penetrates during backoff, transitions to Closing, and converges to
    // Closed cleanly when the scheduled persist retry succeeds!
    let mut cfg1 = RuntimeConfig::new(SessionId::new("close-converges-on-retry-ok"));
    cfg1.max_persist_retries = 2;
    cfg1.persist_retry_initial_backoff_ms = Some(50);
    let mut rt1 = Runtime::new(cfg1, LogicalTime::from_millis(0)).unwrap();
    let r1 = ThreadId::new("root");
    rt1.attach_thread(AttachThreadSpec::new(r1.clone(), PersistenceMode::Durable))
        .unwrap();
    rt1.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        r1.clone(),
        "close before retry succeeds",
    )))
    .unwrap();
    let b1 = rt1.step(LogicalTime::from_millis(10)).unwrap();
    let bp1 = b1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    rt1.ingest_result(OperationResult::persist_err(
        bp1.runtime_incarnation,
        bp1.operation_id,
        bp1.thread_id,
        bp1.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::Transient, "transient"),
    ))
    .unwrap();
    let b2 = rt1.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(b2.next_wakeup, Some(LogicalTime::from_millis(70)));

    rt1.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cl-ok"),
        thread_id: r1.clone(),
    }))
    .unwrap();
    let _b3 = rt1.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt1.inspect_thread(&r1).unwrap().status,
        ThreadStatus::Closing
    );

    let b4 = rt1.step(LogicalTime::from_millis(70)).unwrap();
    let bp2 = b4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("retry PersistCommitBatch emitted at wakeup");
    rt1.ingest_result(OperationResult::persist_ok(
        bp2.runtime_incarnation,
        bp2.operation_id,
        bp2.thread_id,
        bp2.batch.checkpoint_id,
    ))
    .unwrap();
    let b5 = rt1.step(LogicalTime::from_millis(80)).unwrap();
    assert_eq!(
        rt1.inspect_thread(&r1).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(
        b5.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::ThreadClosed))
    );
    assert!(rt1.uncommitted_dirty_cuts().is_empty());
}

#[test]
fn cold_load_retries_on_subsequent_prompt_after_load_failure_and_closes_cleanly_during_loading() {
    let config = RuntimeConfig::new(SessionId::new("cold-retry-and-close"));
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).unwrap();
    let t_retry = ThreadId::new("cold-retry");
    let t_close = ThreadId::new("cold-close");

    for tid in [&t_retry, &t_close] {
        rt.register_cold_thread(ColdThreadSpec {
            thread_id: tid.clone(),
            parent_thread_id: None,
            persisted_watermark: None,
            leaf_id: None,
        })
        .unwrap();
    }

    // SetSystemPrompt on unloaded cold thread MUST fail before hydration.
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::SetSystemPrompt(
            SetSystemPromptCommand::new(
                CommandId::new("sp-unloaded"),
                t_retry.clone(),
                "too early",
            )
        )),
        Err(CoreError::InvalidStateForCommand { .. })
    ));

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-fail-first"),
        t_retry.clone(),
        "first try",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-close-load"),
        t_close.clone(),
        "close me while loading",
    )))
    .unwrap();
    let s1 = rt.step(LogicalTime::from_millis(10)).unwrap();
    let l_retry1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == t_retry => Some(l.clone()),
            _ => None,
        })
        .unwrap();
    let l_close = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == t_close => Some(l.clone()),
            _ => None,
        })
        .unwrap();

    // First load fails on t_retry; CloseThread penetrates during Loading on t_close!
    rt.ingest_result(OperationResult::load_thread_err(
        l_retry1.runtime_incarnation,
        l_retry1.operation_id,
        t_retry.clone(),
        OperationError::storage(StorageFailureKind::Transient, "temp read err"),
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-loading"),
        thread_id: t_close.clone(),
    }))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&t_retry).unwrap().status,
        ThreadStatus::Errored
    );
    assert!(!rt.inspect_thread(&t_retry).unwrap().loaded);
    assert_eq!(
        rt.inspect_thread(&t_close).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(s2.operations.iter().any(|op| matches!(
        op,
        Operation::Cancel(c) if c.target_operation_id == l_close.operation_id
    )));

    // Second Prompt on Errored unloaded t_retry triggers a fresh LoadThread -> succeeds -> runs!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-retry-ok"),
        t_retry.clone(),
        "second try succeeds",
    )))
    .unwrap();
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    let l_retry2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::LoadThread(l) if l.thread_id == t_retry => Some(l.clone()),
            _ => None,
        })
        .expect("fresh LoadThread on retry prompt");
    rt.ingest_result(OperationResult::load_thread_ok(
        l_retry2.runtime_incarnation,
        l_retry2.operation_id,
        t_retry.clone(),
        Vec::new(),
        None,
        None,
    ))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(40)).unwrap();
    assert!(s4.operations.iter().any(|op| matches!(
        op,
        Operation::RunModel(m) if m.thread_id == t_retry
    )));
    assert!(rt.inspect_thread(&t_retry).unwrap().loaded);
}

#[test]
fn steer_during_awaiting_wal_skips_unstarted_tools_closes_approval_wal_and_same_tick_stale_epoch_blocks_steer()
 {
    // Part A: Steer during AwaitingWalForRunTool AND AwaitingWalForApproval.
    let mut config = RuntimeConfig::new(SessionId::new("cross-seam-steer-wal"));
    config.tools = vec![
        write_shared_tool_spec("write_a"),
        write_shared_tool_spec("shell_b"),
    ];

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run two mutating tools",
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

    // Model requests write_a (will Authorize -> Allow -> AwaitingWalForRunTool) and
    // shell_b (will Authorize -> RequireApproval -> AwaitingWalForApproval).
    let args_a = json!({"path": "/tmp/a"});
    let args_b = json!({"cmd": "rm -rf /tmp/x"});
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
                call_id: ToolCallId::new("c_a"),
                name: "write_a".to_string(),
                arguments: args_a.clone(),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c_b"),
                name: "shell_b".to_string(),
                arguments: args_b.clone(),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let s2 = rt.step(LogicalTime::from_millis(20)).unwrap();
    let p2 = s2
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
    let auth_ops: Vec<_> = s2
        .operations
        .iter()
        .filter_map(|op| match op {
            Operation::AuthorizeTool(a) => Some(a.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(auth_ops.len(), 2);

    // Authorize write_a -> Allow, shell_b -> RequireApproval.
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[0].runtime_incarnation,
        auth_ops[0].operation_id,
        root.clone(),
        auth_ops[0].run_id,
        auth_ops[0].step_id,
        auth_ops[0].call_id.clone(),
        ToolAuthorizationDecision::Allow {
            canonical_arguments: args_a.clone(),
            args_hash: jcs_sha256_value_hex(&args_a).unwrap(),
            target_scope: Some("fs:/tmp/a".to_string()),
            policy_version: Some("v1".to_string()),
            metadata: BTreeMap::new(),
        },
    ))
    .unwrap();
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_ops[1].runtime_incarnation,
        auth_ops[1].operation_id,
        root.clone(),
        auth_ops[1].run_id,
        auth_ops[1].step_id,
        auth_ops[1].call_id.clone(),
        ToolAuthorizationDecision::RequireApproval {
            canonical_arguments: args_b.clone(),
            args_hash: jcs_sha256_value_hex(&args_b).unwrap(),
            target_scope: Some("shell".to_string()),
            policy_version: "v1".to_string(),
            approval_timeout_ms: Some(10_000),
            on_reject: Some(ApprovalRejectionAction::ReturnToModel),
            metadata: BTreeMap::new(),
        },
    ))
    .unwrap();

    // Step emits PersistCommitBatch (with ToolStarted for c_a + ApprovalRequested for c_b)
    // and enters RunPhase::AwaitingWal WITHOUT emitting RunTool or RequestApproval!
    let s3 = rt.step(LogicalTime::from_millis(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitingWal)
    );
    assert!(!s3.operations.iter().any(|op| matches!(
        op.kind(),
        OperationKind::RunTool | OperationKind::RequestApproval
    )));
    let p3 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("WAL PersistCommitBatch");
    assert!(p3.batch.dirty_cuts[0].entries.iter().any(|e| matches!(
        &e.kind,
        TranscriptEntryKind::ToolStarted { call_id, .. } if call_id == &ToolCallId::new("c_a")
    )));
    assert!(p3.batch.dirty_cuts[0].entries.iter().any(|e| matches!(
        &e.kind,
        TranscriptEntryKind::ApprovalRequested { call_id, .. } if call_id == &ToolCallId::new("c_b")
    )));

    // Now BEFORE p3 acks, Steer arrives while both items are in AwaitingWal!
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-wal"),
        root.clone(),
        "actually stop and do something else",
    )))
    .unwrap();
    let s4 = rt.step(LogicalTime::from_millis(35)).unwrap();
    // Neither RunTool nor RequestApproval nor public ApprovalResolved event may be emitted!
    assert!(!s4.operations.iter().any(|op| matches!(
        op.kind(),
        OperationKind::RunTool | OperationKind::RequestApproval
    )));
    assert!(
        !s4.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::ApprovalResolved { .. })),
        "unemitted RequestApproval must NOT emit a public ApprovalResolved event on Steer"
    );
    // Both tools immediately settled as skipped_by_steer (SideEffectStatus::None) and next RunModel dispatched!
    let skipped_completions: Vec<_> = s4
        .events
        .iter()
        .filter(|ev| {
            matches!(
                &ev.payload,
                RuntimeEventPayload::ToolCallCompleted {
                    is_error: true,
                    side_effect_status: SideEffectStatus::None,
                    error_code: Some(code),
                    ..
                } if code == "skipped_by_steer"
            )
        })
        .collect();
    assert_eq!(skipped_completions.len(), 2);
    let m2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) => Some(m.clone()),
            _ => None,
        })
        .expect("next RunModel after steer");
    assert!(m2.messages.iter().any(|msg| {
        msg.role == MessageRole::User
            && matches!(&msg.content[0], ContentBlock::Text { text, .. } if text == "actually stop and do something else")
    }));

    // Ack p3 -> next PersistCommitBatch MUST contain ApprovalResolved(Steered) closing ApprovalRequested on disk!
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id,
        p3.batch.checkpoint_id,
    ))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(40)).unwrap();
    let p4 = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("subsequent PersistCommitBatch with ApprovalResolved(Steered) and tool results");
    assert!(p4.batch.dirty_cuts[0].entries.iter().any(|e| matches!(
        &e.kind,
        TranscriptEntryKind::ApprovalResolved {
            call_id,
            outcome: ApprovalResolutionOutcome::Steered,
            ..
        } if call_id == &ToolCallId::new("c_b")
    )));

    // Part B: Same-tick StaleOwnerEpoch on p4 MUST block a buffered Steer from mutating state!
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-blocked-by-fence"),
        root.clone(),
        "must not be queued when StaleOwnerEpoch fires in same tick",
    )))
    .unwrap();
    rt.ingest_result(OperationResult::persist_err(
        p4.runtime_incarnation,
        p4.operation_id,
        p4.thread_id,
        p4.batch.checkpoint_id,
        OperationError::storage(StorageFailureKind::StaleOwnerEpoch, "fenced"),
    ))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(50)).unwrap();
    assert!(rt.inspect_graph().owner_fenced);
    assert!(
        s6.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::OwnerFenced { .. }))
    );
    assert!(
        !s6.events
            .iter()
            .any(|ev| matches!(ev.payload, RuntimeEventPayload::SteerQueued)),
        "same-tick StaleOwnerEpoch MUST prevent buffered Steer from mutating state"
    );
}

#[test]
fn snapshot_only_persist_commits_clean_close_abort_fatal_model_err_compaction_failure_and_restore()
{
    let mut cfg = RuntimeConfig::new(SessionId::new("snapshot-only-transitions"));
    cfg.model_retry_policy.max_retries = 0;
    cfg.max_persist_retries = 1;
    cfg.compaction_policy.keep_recent_messages = 1;

    let mut rt = Runtime::new(cfg.clone(), LogicalTime::from_millis(0)).expect("runtime");
    let t_close = ThreadId::new("t-close");
    let t_abort = ThreadId::new("t-abort");
    let t_err = ThreadId::new("t-err");
    let t_comp = ThreadId::new("t-comp");
    for tid in [&t_close, &t_abort, &t_err, &t_comp] {
        rt.attach_thread(AttachThreadSpec::new(tid.clone(), PersistenceMode::Durable))
            .expect("attach");
    }

    // 1. Clean CloseThread on Durable thread with zero dirty entries -> snapshot-only PersistCommitBatch!
    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("cl-clean"),
        thread_id: t_close.clone(),
    }))
    .expect("close");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    assert_eq!(
        rt.inspect_thread(&t_close).unwrap().status,
        ThreadStatus::Closed
    );
    let p_close = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("clean CloseThread on Durable thread MUST emit snapshot-only PersistCommitBatch");
    assert!(p_close.batch.dirty_cuts.is_empty());
    assert_eq!(
        p_close
            .batch
            .snapshot
            .threads
            .iter()
            .find(|t| t.thread_id == t_close)
            .unwrap()
            .status,
        ThreadStatus::Closed
    );
    rt.ingest_result(OperationResult::persist_ok(
        p_close.runtime_incarnation,
        p_close.operation_id,
        p_close.thread_id,
        p_close.batch.checkpoint_id,
    ))
    .expect("ack close persist");
    let s1_ack = rt.step(LogicalTime::from_millis(15)).expect("s1_ack");
    assert!(s1_ack.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::CommitPersisted { checkpoint_id, .. }
            if checkpoint_id == p_close.batch.checkpoint_id
    )));

    // 2. Abort in AwaitModel after prompt already persisted -> snapshot-only PersistCommitBatch!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-abort"),
        t_abort.clone(),
        "abort me in await_model",
    )))
    .expect("prompt");
    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let p2 = s2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("prompt persist");
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .expect("p2 ok");
    rt.step(LogicalTime::from_millis(25)).expect("apply p2");
    assert!(rt.uncommitted_dirty_cuts().is_empty());

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("ab-1"),
        thread_id: t_abort.clone(),
        reason: Some("user cancelled".to_string()),
    }))
    .expect("abort");
    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let p_abort = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("transcript-clean Abort in AwaitModel MUST emit snapshot-only PersistCommitBatch");
    assert!(p_abort.batch.dirty_cuts.is_empty());
    let abort_snap = p_abort
        .batch
        .snapshot
        .threads
        .iter()
        .find(|t| t.thread_id == t_abort)
        .unwrap();
    assert_eq!(abort_snap.status, ThreadStatus::Idle);
    assert!(abort_snap.active_run.is_none());
    assert!(matches!(
        abort_snap.last_run_outcome,
        Some(RunOutcome::Aborted { .. })
    ));
    rt.ingest_result(OperationResult::persist_ok(
        p_abort.runtime_incarnation,
        p_abort.operation_id,
        p_abort.thread_id,
        p_abort.batch.checkpoint_id,
    ))
    .expect("ack abort persist");
    rt.step(LogicalTime::from_millis(35))
        .expect("apply abort persist");

    // 3. Fatal ModelErr in AwaitModel after prompt persisted -> snapshot-only PersistCommitBatch!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-err"),
        t_err.clone(),
        "fail fatally",
    )))
    .expect("prompt err");
    let s4 = rt.step(LogicalTime::from_millis(40)).expect("s4");
    let m_err = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == t_err => Some(m.clone()),
            _ => None,
        })
        .expect("m_err");
    let p4 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("p4");
    rt.ingest_result(OperationResult::persist_ok(
        p4.runtime_incarnation,
        p4.operation_id,
        p4.thread_id,
        p4.batch.checkpoint_id,
    ))
    .expect("p4 ok");
    rt.step(LogicalTime::from_millis(45)).expect("apply p4");

    rt.ingest_result(OperationResult::model_err(
        m_err.runtime_incarnation,
        m_err.operation_id,
        t_err.clone(),
        m_err.run_id,
        m_err.step_id,
        m_err.attempt,
        false,
        OperationError::model(
            agentkit_runtime_core::ModelFailureKind::Authentication,
            "bad key",
        ),
    ))
    .expect("fatal model err");
    let s5 = rt.step(LogicalTime::from_millis(50)).expect("s5");
    let p_err = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("fatal ModelErr in AwaitModel MUST emit snapshot-only PersistCommitBatch");
    assert!(p_err.batch.dirty_cuts.is_empty());
    let err_snap = p_err
        .batch
        .snapshot
        .threads
        .iter()
        .find(|t| t.thread_id == t_err)
        .unwrap();
    assert_eq!(err_snap.status, ThreadStatus::Errored);
    assert!(err_snap.active_run.is_none());
    assert!(matches!(
        err_snap.last_run_outcome,
        Some(RunOutcome::Failed { .. })
    ));
    rt.ingest_result(OperationResult::persist_ok(
        p_err.runtime_incarnation,
        p_err.operation_id,
        p_err.thread_id,
        p_err.batch.checkpoint_id,
    ))
    .expect("ack err persist");
    rt.step(LogicalTime::from_millis(55))
        .expect("apply err persist");

    // 4. Compacting failure (transcript-clean) -> snapshot-only PersistCommitBatch!
    // Seed 2 turns on t_comp and commit them first.
    for idx in 1..=2 {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("p-comp-{idx}")),
            t_comp.clone(),
            format!("turn {idx}"),
        )))
        .expect("prompt comp");
        let sc = rt
            .step(LogicalTime::from_millis(60 + idx * 20))
            .expect("sc");
        let mc = sc
            .operations
            .iter()
            .find_map(|op| match op {
                Operation::RunModel(m) if m.thread_id == t_comp => Some(m.clone()),
                _ => None,
            })
            .expect("mc");
        if let Some(pc) = sc.operations.iter().find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        }) {
            rt.ingest_result(OperationResult::persist_ok(
                pc.runtime_incarnation,
                pc.operation_id,
                pc.thread_id,
                pc.batch.checkpoint_id,
            ))
            .expect("pc ok");
        }
        rt.ingest_result(OperationResult::model_ok(
            mc.runtime_incarnation,
            mc.operation_id,
            t_comp.clone(),
            mc.run_id,
            mc.step_id,
            mc.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                format!("reply {idx}"),
            )),
        ))
        .expect("mc ok");
        let sc2 = rt
            .step(LogicalTime::from_millis(70 + idx * 20))
            .expect("sc2");
        if let Some(pc2) = sc2.operations.iter().find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        }) {
            rt.ingest_result(OperationResult::persist_ok(
                pc2.runtime_incarnation,
                pc2.operation_id,
                pc2.thread_id,
                pc2.batch.checkpoint_id,
            ))
            .expect("pc2 ok");
        }
        rt.step(LogicalTime::from_millis(75 + idx * 20))
            .expect("flush");
    }
    rt.ingest_command(RuntimeCommand::Compact(
        agentkit_runtime_core::CompactCommand {
            command_id: CommandId::new("cmp-1"),
            thread_id: t_comp.clone(),
        },
    ))
    .expect("compact");
    let sc_start = rt.step(LogicalTime::from_millis(130)).expect("sc_start");
    let cmp_op = sc_start
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext");
    if let Some(p_cmp_start) = sc_start.operations.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    }) {
        rt.ingest_result(OperationResult::persist_ok(
            p_cmp_start.runtime_incarnation,
            p_cmp_start.operation_id,
            p_cmp_start.thread_id,
            p_cmp_start.batch.checkpoint_id,
        ))
        .expect("ack compact start persist");
        rt.step(LogicalTime::from_millis(135)).expect("apply ack");
    }
    rt.ingest_result(OperationResult::compaction_err(
        cmp_op.runtime_incarnation,
        cmp_op.operation_id,
        t_comp.clone(),
        cmp_op.source_leaf_id,
        cmp_op.context_hash,
        OperationError::compaction_failed("summary endpoint 500"),
    ))
    .expect("comp err");
    let sc_fail = rt.step(LogicalTime::from_millis(140)).expect("sc_fail");
    let p_cmp_fail = sc_fail
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("Compacting failure MUST emit snapshot-only PersistCommitBatch");
    assert!(p_cmp_fail.batch.dirty_cuts.is_empty());
    assert_eq!(
        p_cmp_fail
            .batch
            .snapshot
            .threads
            .iter()
            .find(|t| t.thread_id == t_comp)
            .unwrap()
            .status,
        ThreadStatus::Errored
    );
    rt.ingest_result(OperationResult::persist_ok(
        p_cmp_fail.runtime_incarnation,
        p_cmp_fail.operation_id,
        p_cmp_fail.thread_id,
        p_cmp_fail.batch.checkpoint_id,
    ))
    .expect("ack cmp fail");
    rt.step(LogicalTime::from_millis(145)).expect("apply ack");

    // 5. Runtime::restore on Durable snapshot MUST immediately emit snapshot-only PersistCommitBatch
    //    persisting RuntimeIncarnation(2) & updated counters; whereas pure Ephemeral restore emits ZERO!
    let durable_snap = rt.snapshot();
    let mut transcripts = BTreeMap::new();
    for tid in [&t_close, &t_abort, &t_err, &t_comp] {
        transcripts.insert(tid.clone(), rt.inspect_thread(tid).unwrap().transcript);
    }
    let (_restored, restore_out) = Runtime::restore(
        cfg.clone(),
        durable_snap,
        transcripts,
        LogicalTime::from_millis(200),
        agentkit_runtime_core::RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore durable");
    let p_restore = restore_out
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("Runtime::restore with Durable threads MUST immediately emit PersistCommitBatch");
    assert!(p_restore.batch.dirty_cuts.is_empty());
    assert_eq!(
        p_restore.batch.snapshot.runtime_incarnation,
        agentkit_runtime_core::RuntimeIncarnation(2)
    );

    // Pure Ephemeral Runtime::restore MUST emit ZERO PersistCommitBatch!
    let mut eph_rt = Runtime::new(cfg.clone(), LogicalTime::from_millis(0)).expect("eph rt");
    let eph_tid = ThreadId::new("eph-only");
    eph_rt
        .attach_thread(AttachThreadSpec::new(
            eph_tid.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach eph");
    eph_rt
        .ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("eph-close"),
            thread_id: eph_tid,
        }))
        .expect("close eph");
    let eph_close_step = eph_rt.step(LogicalTime::from_millis(10)).expect("eph step");
    assert!(
        !eph_close_step
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::PersistCommitBatch),
        "Ephemeral-only CloseThread MUST emit zero PersistCommitBatch"
    );
    let (_eph_restored, eph_restore_out) = Runtime::restore(
        cfg,
        eph_rt.snapshot(),
        BTreeMap::new(),
        LogicalTime::from_millis(20),
        agentkit_runtime_core::RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore eph");
    assert!(
        !eph_restore_out
            .operations
            .iter()
            .any(|op| op.kind() == OperationKind::PersistCommitBatch),
        "Ephemeral-only Runtime::restore MUST emit zero PersistCommitBatch"
    );
}
