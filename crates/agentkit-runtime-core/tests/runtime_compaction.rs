use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, CanonicalMessage, CloseThreadCommand, CommandId,
    CompactCommand, CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock, CoreError,
    EntryId, IgnoredResultReason, LogicalTime, MessageRole, ModelFailureKind, ModelResponse,
    Operation, OperationError, OperationErrorKind, OperationId, OperationKind, OperationResult,
    PersistenceMode, PromptCommand, RestorePolicy, RunModelOperation, RunOutcome, RunPhase,
    Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, RuntimeIncarnation, SessionId,
    SetSystemPromptCommand, SideEffectStatus, SteerCommand, ThreadId, ThreadStatus, TokenUsage,
    ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec, TranscriptEntryKind,
    compute_compaction_context_hash,
};
use serde_json::json;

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

fn ack_all_persists(rt: &mut Runtime, ops: &[Operation]) -> bool {
    let mut acked = false;
    for op in ops {
        if let Operation::PersistCommitBatch(p) = op {
            rt.ingest_result(OperationResult::persist_ok(
                p.runtime_incarnation,
                p.operation_id,
                p.thread_id.clone(),
                p.batch.checkpoint_id,
            ))
            .expect("ingest persist ok");
            acked = true;
        }
    }
    acked
}

fn find_run_model(ops: &[Operation], thread_id: &ThreadId) -> RunModelOperation {
    ops.iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if &m.thread_id == thread_id => Some(m.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected RunModel for {thread_id}, got {ops:?}"))
}

#[test]
fn single_path_manual_compaction_preserves_pinned_system_prompt_and_complete_trailing_tool_group() {
    // 1. Single compaction path ONLY: dual `commit_compaction` command MUST NOT exist.
    assert!(
        serde_json::from_value::<RuntimeCommand>(json!({
            "kind": "commit_compaction",
            "command_id": "cmd-forbidden",
            "thread_id": "root",
            "summary": "nope"
        }))
        .is_err(),
        "CommitCompaction dual command entry must not exist"
    );

    let mut config = RuntimeConfig::new(SessionId::new("sess-compact-barrier"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![write_tool_spec("apply_patch")];
    // Intentionally set keep_recent_messages = 1 so a naive tail cut would split the
    // trailing 3-message atomic group [Assistant([c1, c2]), Tool(c1), Tool(c2)]!
    config.compaction_policy = CompactionPolicy::default()
        .with_auto_compact_on_overflow(false)
        .with_keep_recent_messages(1);

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach root");

    // Set SystemPrompt v1 then v2 so versioned pin is verified across Compaction.
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-1"), root.clone(), "System v1"),
    ))
    .expect("sp1");
    let s = rt.step(LogicalTime::from_millis(10)).expect("step sp1");
    ack_all_persists(&mut rt, &s.operations);

    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-2"), root.clone(), "System v2 pinned"),
    ))
    .expect("sp2");
    let s = rt.step(LogicalTime::from_millis(20)).expect("step sp2");
    ack_all_persists(&mut rt, &s.operations);

    // Turn 1: User -> Assistant text.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "old turn 1 user",
    )))
    .expect("p1");
    let s = rt.step(LogicalTime::from_millis(30)).expect("step p1");
    let m1 = find_run_model(&s.operations, &root);
    ack_all_persists(&mut rt, &s.operations);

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
            "old turn 1 reply",
        )),
    ))
    .expect("m1 ok");
    let s = rt.step(LogicalTime::from_millis(40)).expect("step m1");
    ack_all_persists(&mut rt, &s.operations);

    // Turn 2: User -> Assistant([ToolUse(c1), ToolUse(c2)]) -> WAL ToolStarted -> ToolResults -> Assistant final?
    // Actually end Turn 2 with a 2-tool atomic group followed by a final assistant message on Turn 2,
    // wait: let's test ending right on an atomic assistant-tool group (e.g. after interrupting tool or
    // we also test assistant reply after tool group with keep_recent_messages = 2)!
    // First: Turn 2 executes two write tools (producing WAL ToolStarted entries in transcript!)
    // and settles with a final assistant text; we'll test keep_recent_messages = 2 so the cut
    // lands right inside the tool group if naive, forcing atomic preservation of the whole group!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p2"),
        root.clone(),
        "old turn 2 user",
    )))
    .expect("p2");
    let s = rt.step(LogicalTime::from_millis(50)).expect("step p2");
    let m2 = find_run_model(&s.operations, &root);
    ack_all_persists(&mut rt, &s.operations);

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
                call_id: ToolCallId::new("c1"),
                name: "apply_patch".to_string(),
                arguments: json!({"path": "a.rs", "diff": "+1"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "apply_patch".to_string(),
                arguments: json!({"path": "b.rs", "diff": "+2"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("m2 tool calls");
    // Step emits WAL persist before non-read-only RunTool(c1).
    let s = rt.step(LogicalTime::from_millis(60)).expect("wal c1");
    assert!(ack_all_persists(&mut rt, &s.operations));
    let s = rt.step(LogicalTime::from_millis(70)).expect("run c1");
    let t1 = s
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("RunTool c1");
    rt.ingest_result(OperationResult::tool_ok(
        t1.runtime_incarnation,
        t1.operation_id,
        root.clone(),
        t1.run_id,
        t1.step_id,
        t1.call_id,
        json!({"ok": "patched a.rs"}),
    ))
    .expect("t1 ok");
    let s = rt.step(LogicalTime::from_millis(80)).expect("wal c2");
    assert!(ack_all_persists(&mut rt, &s.operations));
    let s = rt.step(LogicalTime::from_millis(90)).expect("run c2");
    let t2 = s
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("RunTool c2");
    rt.ingest_result(OperationResult::tool_ok(
        t2.runtime_incarnation,
        t2.operation_id,
        root.clone(),
        t2.run_id,
        t2.step_id,
        t2.call_id,
        json!({"ok": "patched b.rs"}),
    ))
    .expect("t2 ok");
    let s = rt.step(LogicalTime::from_millis(100)).expect("m3 dispatch");
    let _m3 = find_run_model(&s.operations, &root);
    ack_all_persists(&mut rt, &s.operations);

    // Abort m3? No, let's settle m3 with NO extra message? Actually let's Abort m3 so the
    // transcript ends RIGHT ON the trailing atomic assistant+tool group [Assistant([c1, c2]), Tool(c1), Tool(c2)]!
    rt.ingest_command(RuntimeCommand::Abort(agentkit_runtime_core::AbortCommand {
        command_id: CommandId::new("abort-m3"),
        thread_id: root.clone(),
        reason: Some("stop after tool group".to_string()),
    }))
    .expect("abort m3");
    let s = rt.step(LogicalTime::from_millis(110)).expect("step abort");
    ack_all_persists(&mut rt, &s.operations);
    let view_before = rt.inspect_thread(&root).expect("thread view");
    assert_eq!(view_before.status, ThreadStatus::Idle);
    let source_leaf_before = view_before.leaf_id.expect("non-empty leaf");
    let pinned_sp = view_before.system_prompt.clone().expect("pinned sp v2");
    assert_eq!(pinned_sp.version, 2);
    assert_eq!(pinned_sp.content, "System v2 pinned");

    // Locate the assistant entry starting the trailing [Assistant([c1, c2]), Tool(c1), Tool(c2)] group.
    let trailing_assistant_entry_id = view_before
        .transcript
        .iter()
        .find_map(|e| match &e.kind {
            TranscriptEntryKind::Message { message }
                if message.role == MessageRole::Assistant
                    && message
                        .content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::ToolUse { .. })) =>
            {
                Some(e.entry_id)
            }
            _ => None,
        })
        .expect("trailing assistant tool-use entry");

    // 2. Trigger Manual Compaction.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("cmd-compact-1"),
        thread_id: root.clone(),
    }))
    .expect("admit compact");
    let s_compact = rt
        .step(LogicalTime::from_millis(120))
        .expect("step compact");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    let compact_op = s_compact
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("expected Operation::CompactContext");

    assert_eq!(compact_op.thread_id, root);
    assert_eq!(compact_op.source_leaf_id, source_leaf_before);
    assert_eq!(compact_op.reason, CompactionReason::Manual);
    assert_eq!(compact_op.system_prompt.as_ref(), Some(&pinned_sp));
    // Even though keep_recent_messages == 1, the entire 3-message atomic assistant-tool group
    // starting at `trailing_assistant_entry_id` MUST be preserved intact!
    assert_eq!(
        compact_op.first_kept_entry_id,
        Some(trailing_assistant_entry_id)
    );
    // Compacted prefix contains strictly the 3 sanitized messages BEFORE the atomic group
    // (old turn 1 user, old turn 1 reply, old turn 2 user) — zero WAL entries, zero SystemPrompt duplication!
    assert_eq!(compact_op.messages.len(), 3);
    assert_eq!(compact_op.messages[0].role, MessageRole::User);
    assert_eq!(compact_op.messages[1].role, MessageRole::Assistant);
    assert_eq!(compact_op.messages[2].role, MessageRole::User);

    // Verify context_hash matches explicit RFC 8785 JCS SHA-256 computation.
    let expected_hash = compute_compaction_context_hash(
        compact_op.source_leaf_id,
        compact_op.first_kept_entry_id,
        compact_op.system_prompt.as_ref(),
        &compact_op.messages,
    )
    .expect("jcs context hash");
    assert_eq!(compact_op.context_hash, expected_hash);

    // Verify CompactionStarted event emitted.
    assert!(s_compact.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::CompactionStarted {
            operation_id,
            source_leaf_id,
            reason: CompactionReason::Manual,
            ..
        } if *operation_id == compact_op.operation_id && *source_leaf_id == source_leaf_before
    )));

    // 3. Deliver authoritative OperationResult::Compaction(Ok(summary)).
    rt.ingest_result(OperationResult::compaction_ok(
        compact_op.runtime_incarnation,
        compact_op.operation_id,
        root.clone(),
        compact_op.source_leaf_id,
        compact_op.context_hash.clone(),
        CompactionSummary::from_text("[compaction_summary] discussed turn 1 & started turn 2"),
    ))
    .expect("ingest compaction ok");
    let s_done = rt
        .step(LogicalTime::from_millis(130))
        .expect("step compaction done");

    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(s_done.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::CompactionCompleted {
            operation_id,
            source_leaf_id,
            first_kept_entry_id,
            reason: CompactionReason::Manual,
            ..
        } if *operation_id == compact_op.operation_id
            && *source_leaf_id == source_leaf_before
            && *first_kept_entry_id == Some(trailing_assistant_entry_id)
    )));
    // Compaction barrier entry must be appended to transcript and emitted in PersistCommitBatch.
    assert!(ack_all_persists(&mut rt, &s_done.operations));
    let view_after = rt.inspect_thread(&root).unwrap();
    assert!(matches!(
        view_after.transcript.last().map(|e| &e.kind),
        Some(TranscriptEntryKind::Compaction {
            source_leaf_id,
            first_kept_entry_id,
            pinned_system_prompt,
            ..
        }) if *source_leaf_id == source_leaf_before
            && *first_kept_entry_id == Some(trailing_assistant_entry_id)
            && pinned_system_prompt.as_ref() == Some(&pinned_sp)
    ));

    // 4. Start a new Prompt after Compaction and inspect exact model context projection!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p3"),
        root.clone(),
        "continue after compaction",
    )))
    .expect("p3");
    let s_p3 = rt.step(LogicalTime::from_millis(140)).expect("step p3");
    let m4 = find_run_model(&s_p3.operations, &root);

    assert_eq!(m4.system_prompt.as_ref(), Some(&pinned_sp));
    // Expected projected messages:
    // [0] System("System v2 pinned")
    // [1] Summary("[compaction_summary] discussed turn 1 & started turn 2")
    // [2] Assistant([ToolUse(c1), ToolUse(c2)])
    // [3] Tool(ToolResult(c1))
    // [4] Tool(ToolResult(c2))
    // [5] User("continue after compaction")
    assert_eq!(
        m4.messages.len(),
        6,
        "projected messages: {:?}",
        m4.messages
    );
    assert_eq!(m4.messages[0].role, MessageRole::System);
    assert_eq!(
        m4.messages[0].content[0],
        ContentBlock::text("System v2 pinned")
    );
    assert_eq!(
        m4.messages[1].content[0],
        ContentBlock::text("[compaction_summary] discussed turn 1 & started turn 2")
    );
    assert_eq!(m4.messages[2].role, MessageRole::Assistant);
    assert_eq!(m4.messages[2].content.len(), 2);
    assert_eq!(m4.messages[3].role, MessageRole::Tool);
    assert!(matches!(
        &m4.messages[3].content[0],
        ContentBlock::ToolResult { call_id, .. } if call_id == &ToolCallId::new("c1")
    ));
    assert_eq!(m4.messages[4].role, MessageRole::Tool);
    assert!(matches!(
        &m4.messages[4].content[0],
        ContentBlock::ToolResult { call_id, .. } if call_id == &ToolCallId::new("c2")
    ));
    assert_eq!(m4.messages[5].role, MessageRole::User);
    assert_eq!(
        m4.messages[5].content[0],
        ContentBlock::text("continue after compaction")
    );

    // Settle m4 and run a SECOND compaction to prove multi-compaction barrier composition
    // never duplicates preserved tail entries!
    ack_all_persists(&mut rt, &s_p3.operations);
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
            "turn 3 answer",
        )),
    ))
    .expect("m4 ok");
    let s = rt.step(LogicalTime::from_millis(150)).expect("step m4");
    ack_all_persists(&mut rt, &s.operations);

    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("cmd-compact-2"),
        thread_id: root.clone(),
    }))
    .expect("compact 2");
    let s_c2 = rt.step(LogicalTime::from_millis(160)).expect("step c2");
    let compact_op2 = s_c2
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("second CompactContext");

    // Second compaction's compacted prefix MUST include:
    // [summary_1, Assistant([c1, c2]), Tool(c1), Tool(c2), User("continue after compaction")]
    // while preserving [Assistant("turn 3 answer")] as its trailing 1-message tail!
    assert_eq!(compact_op2.messages.len(), 5);
    assert_eq!(
        compact_op2.messages[0].content[0],
        ContentBlock::text("[compaction_summary] discussed turn 1 & started turn 2")
    );
    assert_eq!(compact_op2.messages[1].role, MessageRole::Assistant);
    assert_eq!(compact_op2.messages[2].role, MessageRole::Tool);
    assert_eq!(compact_op2.messages[3].role, MessageRole::Tool);
    assert_eq!(
        compact_op2.messages[4].content[0],
        ContentBlock::text("continue after compaction")
    );

    rt.ingest_result(OperationResult::compaction_ok(
        compact_op2.runtime_incarnation,
        compact_op2.operation_id,
        root.clone(),
        compact_op2.source_leaf_id,
        compact_op2.context_hash.clone(),
        CompactionSummary::from_text("[compaction_summary_2] consolidated summary"),
    ))
    .expect("compact 2 ok");
    let s = rt
        .step(LogicalTime::from_millis(170))
        .expect("step c2 done");
    ack_all_persists(&mut rt, &s.operations);

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p4"),
        root.clone(),
        "final question",
    )))
    .expect("p4");
    let s_p4 = rt.step(LogicalTime::from_millis(180)).expect("step p4");
    let m5 = find_run_model(&s_p4.operations, &root);
    // [System(v2), Summary2, Assistant("turn 3 answer"), User("final question")]
    assert_eq!(m5.messages.len(), 4);
    assert_eq!(
        m5.messages[0].content[0],
        ContentBlock::text("System v2 pinned")
    );
    assert_eq!(
        m5.messages[1].content[0],
        ContentBlock::text("[compaction_summary_2] consolidated summary")
    );
    assert_eq!(
        m5.messages[2].content[0],
        ContentBlock::text("turn 3 answer")
    );
    assert_eq!(
        m5.messages[3].content[0],
        ContentBlock::text("final question")
    );
}

fn seed_two_turn_thread(rt: &mut Runtime, tid: &ThreadId, start_ms: u64) -> (u64, OperationId) {
    let mut now = start_ms;
    let mut last_model_op_id = OperationId(0);
    for idx in 1..=2 {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("seed-p-{tid}-{idx}")),
            tid.clone(),
            format!("user turn {idx}"),
        )))
        .expect("seed prompt");
        let s = rt.step(LogicalTime::from_millis(now)).expect("step prompt");
        let m = find_run_model(&s.operations, tid);
        last_model_op_id = m.operation_id;
        ack_all_persists(rt, &s.operations);
        now += 10;

        rt.ingest_result(OperationResult::model_ok(
            m.runtime_incarnation,
            m.operation_id,
            tid.clone(),
            m.run_id,
            m.step_id,
            m.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                format!("assistant reply {idx}"),
            )),
        ))
        .expect("seed model ok");
        let s = rt.step(LogicalTime::from_millis(now)).expect("step reply");
        ack_all_persists(rt, &s.operations);
        now += 10;
    }
    (now, last_model_op_id)
}

#[test]
fn stale_and_mismatched_compaction_results_are_rejected_or_ignored_without_branch_mutation() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-stale-compaction"));
    config.compaction_policy.keep_recent_messages = 1;
    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let (mut now, prior_model_op_id) = seed_two_turn_thread(&mut rt, &root, 10);
    let leaf_before = rt.inspect_thread(&root).unwrap().leaf_id.unwrap();
    let entry_count_before = rt.inspect_thread(&root).unwrap().entry_count;

    // Trigger compaction O1.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("c1"),
        thread_id: root.clone(),
    }))
    .expect("compact");
    let s = rt.step(LogicalTime::from_millis(now)).expect("step c1");
    now += 10;
    let op1 = s
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext O1");

    // 1. Future RuntimeIncarnation -> rejected with FutureRuntimeIncarnation.
    let err = rt
        .ingest_result(OperationResult::compaction_ok(
            RuntimeIncarnation(99),
            op1.operation_id,
            root.clone(),
            op1.source_leaf_id,
            op1.context_hash.clone(),
            CompactionSummary::from_text("future"),
        ))
        .unwrap_err();
    assert!(matches!(err, CoreError::FutureRuntimeIncarnation { .. }));

    // 2. Unknown OperationId -> rejected with UnknownOperationId.
    let err = rt
        .ingest_result(OperationResult::compaction_ok(
            op1.runtime_incarnation,
            OperationId(9999),
            root.clone(),
            op1.source_leaf_id,
            op1.context_hash.clone(),
            CompactionSummary::from_text("unknown op"),
        ))
        .unwrap_err();
    assert!(matches!(err, CoreError::UnknownOperationId { .. }));

    // 3. Wrong OperationKind (reusing a prior RunModel OperationId) -> WrongOperationKind.
    let err = rt
        .ingest_result(OperationResult::compaction_ok(
            op1.runtime_incarnation,
            prior_model_op_id,
            root.clone(),
            op1.source_leaf_id,
            op1.context_hash.clone(),
            CompactionSummary::from_text("wrong kind"),
        ))
        .unwrap_err();
    assert!(matches!(
        err,
        CoreError::WrongOperationKind {
            expected: OperationKind::RunModel,
            actual: OperationKind::CompactContext,
            ..
        }
    ));

    // 4. Mismatched source_leaf_id -> rejected with MismatchedSourceLeafId, zero mutation.
    let wrong_leaf = EntryId(op1.source_leaf_id.0.saturating_sub(1));
    let err = rt
        .ingest_result(OperationResult::compaction_ok(
            op1.runtime_incarnation,
            op1.operation_id,
            root.clone(),
            wrong_leaf,
            op1.context_hash.clone(),
            CompactionSummary::from_text("stale leaf"),
        ))
        .unwrap_err();
    assert_eq!(
        err,
        CoreError::MismatchedSourceLeafId {
            operation_id: op1.operation_id,
            expected: op1.source_leaf_id,
            actual: wrong_leaf,
        }
    );

    // 5. Mismatched context_hash -> rejected with MismatchedContextHash, zero mutation.
    let err = rt
        .ingest_result(OperationResult::compaction_ok(
            op1.runtime_incarnation,
            op1.operation_id,
            root.clone(),
            op1.source_leaf_id,
            "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
            CompactionSummary::from_text("wrong hash"),
        ))
        .unwrap_err();
    assert_eq!(
        err,
        CoreError::MismatchedContextHash {
            operation_id: op1.operation_id,
            expected: op1.context_hash.clone(),
            actual: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
        }
    );

    // Verify branch is completely untouched and op1 is still active.
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Compacting);
    assert_eq!(view.leaf_id, Some(leaf_before));
    assert_eq!(view.entry_count, entry_count_before);

    // Genuine receipt for op1 still commits cleanly!
    rt.ingest_result(OperationResult::compaction_ok(
        op1.runtime_incarnation,
        op1.operation_id,
        root.clone(),
        op1.source_leaf_id,
        op1.context_hash.clone(),
        CompactionSummary::from_text("genuine summary"),
    ))
    .expect("genuine op1");
    let _ = rt
        .step(LogicalTime::from_millis(now))
        .expect("step genuine");
    now += 10;
    let leaf_after_c1 = rt.inspect_thread(&root).unwrap().leaf_id.unwrap();
    assert_eq!(
        rt.inspect_thread(&root).unwrap().entry_count,
        entry_count_before + 1
    );

    // 6. Duplicate receipt for op1 -> idempotently ignored (Duplicate), zero extra barrier.
    rt.ingest_result(OperationResult::compaction_ok(
        op1.runtime_incarnation,
        op1.operation_id,
        root.clone(),
        op1.source_leaf_id,
        op1.context_hash.clone(),
        CompactionSummary::from_text("duplicate summary"),
    ))
    .expect("duplicate accepted into buffer");
    let s_dup = rt.step(LogicalTime::from_millis(now)).expect("step dup");
    now += 10;
    assert!(s_dup.events.iter().any(|e| matches!(
        e.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_id,
            operation_kind: OperationKind::CompactContext,
            reason: IgnoredResultReason::Duplicate,
            ..
        } if operation_id == op1.operation_id
    )));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().leaf_id,
        Some(leaf_after_c1)
    );

    // 7. Late receipt after Abort -> idempotently ignored (Late), zero mutation.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("c2"),
        thread_id: root.clone(),
    }))
    .expect("c2");
    let s = rt.step(LogicalTime::from_millis(now)).expect("step c2");
    now += 10;
    let op2 = s
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext O2");
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-c2"),
        thread_id: root.clone(),
        reason: Some("cancel c2".to_string()),
    }))
    .expect("abort c2");
    let _ = rt
        .step(LogicalTime::from_millis(now))
        .expect("step abort c2");
    now += 10;
    rt.ingest_result(OperationResult::compaction_ok(
        op2.runtime_incarnation,
        op2.operation_id,
        root.clone(),
        op2.source_leaf_id,
        op2.context_hash.clone(),
        CompactionSummary::from_text("late summary"),
    ))
    .expect("late accepted into buffer");
    let s_late = rt.step(LogicalTime::from_millis(now)).expect("step late");
    now += 10;
    assert!(s_late.events.iter().any(|e| matches!(
        e.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_id,
            operation_kind: OperationKind::CompactContext,
            reason: IgnoredResultReason::Late,
            ..
        } if operation_id == op2.operation_id
    )));
    assert_eq!(
        rt.inspect_thread(&root).unwrap().leaf_id,
        Some(leaf_after_c1)
    );

    // 8. Stale RuntimeIncarnation after restore -> idempotently ignored (StaleIncarnation), zero mutation.
    let snapshot = rt.snapshot();
    let transcript = rt.inspect_thread(&root).unwrap().transcript;
    let (mut restored, _) = Runtime::restore(
        config,
        snapshot,
        BTreeMap::from([(root.clone(), transcript)]),
        LogicalTime::from_millis(now),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore");
    now += 10;
    assert_eq!(
        restored.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(2)
    );
    restored
        .ingest_result(OperationResult::compaction_ok(
            RuntimeIncarnation(1),
            op2.operation_id,
            root.clone(),
            op2.source_leaf_id,
            op2.context_hash,
            CompactionSummary::from_text("stale incarnation summary"),
        ))
        .expect("stale incarnation buffered");
    let s_stale = restored
        .step(LogicalTime::from_millis(now))
        .expect("step stale");
    assert!(s_stale.events.iter().any(|e| matches!(
        e.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_kind: OperationKind::CompactContext,
            result_incarnation: RuntimeIncarnation(1),
            reason: IgnoredResultReason::StaleIncarnation,
            ..
        }
    )));
    assert_eq!(
        restored.inspect_thread(&root).unwrap().leaf_id,
        Some(leaf_after_c1)
    );
}

#[test]
fn live_branch_drift_during_compacting_and_empty_summary_fail_closed_without_polluting_branch() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-drift"));
    config.compaction_policy.keep_recent_messages = 1;
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach");

    let (mut now, _) = seed_two_turn_thread(&mut rt, &root, 10);

    // Part A: Live branch drift via SetSystemPrompt during Compacting invalidates in-flight summary.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("c-drift"),
        thread_id: root.clone(),
    }))
    .expect("compact");
    let s = rt.step(LogicalTime::from_millis(now)).expect("step");
    now += 10;
    let op = s
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext");

    // Queue a prompt AND mutate branch leaf via SetSystemPrompt while Compacting.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-during-drift"),
        root.clone(),
        "queued during drift",
    )))
    .expect("queue prompt");
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(CommandId::new("sp-drift"), root.clone(), "New prompt v1"),
    ))
    .expect("set system prompt");
    let _ = rt.step(LogicalTime::from_millis(now)).expect("step drift");
    now += 10;

    // Now the old summary returns matching the issued op's leaf/hash, but live branch drifted!
    rt.ingest_result(OperationResult::compaction_ok(
        op.runtime_incarnation,
        op.operation_id,
        root.clone(),
        op.source_leaf_id,
        op.context_hash,
        CompactionSummary::from_text("drifted summary"),
    ))
    .expect("ingest");
    let s_done = rt.step(LogicalTime::from_millis(now)).expect("step done");
    now += 10;

    // Zero compaction barrier written; zero RunModel emitted; queued prompt settled Failed(CompactionFailed)!
    assert!(
        !s_done
            .operations
            .iter()
            .any(|o| matches!(o, Operation::RunModel(_)))
    );
    assert!(
        !rt.inspect_thread(&root)
            .unwrap()
            .transcript
            .iter()
            .any(|e| matches!(e.kind, TranscriptEntryKind::Compaction { .. }))
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    assert!(s_done.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Failed { error }
        } if e.command_id.as_ref() == Some(&CommandId::new("p-during-drift"))
            && error.kind == OperationErrorKind::CompactionFailed
    )));

    // Part B: Empty summary_messages fails closed without writing an empty barrier.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("c-empty"),
        thread_id: root.clone(),
    }))
    .expect("compact from Errored");
    let s = rt.step(LogicalTime::from_millis(now)).expect("step empty");
    now += 10;
    let op2 = s
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext 2");
    rt.ingest_result(OperationResult::compaction_ok(
        op2.runtime_incarnation,
        op2.operation_id,
        root.clone(),
        op2.source_leaf_id,
        op2.context_hash,
        CompactionSummary::from_messages(Vec::new()),
    ))
    .expect("ingest empty");
    let s_empty = rt.step(LogicalTime::from_millis(now)).expect("step");
    assert!(s_empty.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::CompactionFailed { error, .. }
            if error.kind == OperationErrorKind::CompactionFailed
    )));
    assert!(
        !rt.inspect_thread(&root)
            .unwrap()
            .transcript
            .iter()
            .any(|e| matches!(e.kind, TranscriptEntryKind::Compaction { .. }))
    );
}

#[test]
fn compacting_admission_queues_prompts_and_child_notices_rejects_steer_followup_and_delivers_in_order()
 {
    let mut config = RuntimeConfig::new(SessionId::new("sess-compacting-admission"));
    config.enable_collab_tools = true;
    config.compaction_policy.keep_recent_messages = 1;

    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    let child = ThreadId::new("root/child-1");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Ephemeral,
    ))
    .expect("attach root");
    let mut child_spec = AttachThreadSpec::new(child.clone(), PersistenceMode::Ephemeral);
    child_spec.parent_thread_id = Some(root.clone());
    rt.attach_thread(child_spec).expect("attach child");

    let (mut now, _) = seed_two_turn_thread(&mut rt, &root, 10);

    // Start background child run.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("child-p1"),
        child.clone(),
        "do background check",
    )))
    .expect("child prompt");
    let s = rt.step(LogicalTime::from_millis(now)).expect("step child");
    now += 10;
    let child_m = find_run_model(&s.operations, &child);

    // Root enters Compacting.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("root-compact"),
        thread_id: root.clone(),
    }))
    .expect("root compact");
    let s = rt
        .step(LogicalTime::from_millis(now))
        .expect("step compact");
    now += 10;
    let compact_op = s
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // During Compacting:
    // 1. Steer & FollowUp MUST be rejected with InvalidStateForCommand.
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("s-compact"),
            root.clone(),
            "no steer"
        )))
        .unwrap_err(),
        CoreError::InvalidStateForCommand {
            thread_id: root.clone(),
            status: ThreadStatus::Compacting,
            command: "steer".to_string(),
        }
    );
    assert_eq!(
        rt.ingest_command(RuntimeCommand::FollowUp(
            agentkit_runtime_core::FollowUpCommand::text(
                CommandId::new("f-compact"),
                root.clone(),
                "no followup"
            )
        ))
        .unwrap_err(),
        CoreError::InvalidStateForCommand {
            thread_id: root.clone(),
            status: ThreadStatus::Compacting,
            command: "follow_up".to_string(),
        }
    );
    // 2. Duplicate Compact MUST be rejected with ThreadBusy.
    assert_eq!(
        rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("c-dup"),
            thread_id: root.clone(),
        }))
        .unwrap_err(),
        CoreError::ThreadBusy {
            thread_id: root.clone(),
            status: ThreadStatus::Compacting,
        }
    );

    // 3. Queue two Prompts AND complete child so ChildNotice queues on root during Compacting!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("queued-p1"),
        root.clone(),
        "queued prompt one",
    )))
    .expect("queue p1 during compacting");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("queued-p2"),
        root.clone(),
        "queued prompt two",
    )))
    .expect("queue p2 during compacting");
    rt.ingest_result(OperationResult::model_ok(
        child_m.runtime_incarnation,
        child_m.operation_id,
        child.clone(),
        child_m.run_id,
        child_m.step_id,
        child_m.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "child finished cleanly",
        )),
    ))
    .expect("child done");
    let s_mid = rt.step(LogicalTime::from_millis(now)).expect("step mid");
    now += 10;
    assert!(
        !s_mid
            .operations
            .iter()
            .any(|o| matches!(o, Operation::RunModel(_))),
        "must not dispatch RunModel while still Compacting"
    );
    assert_eq!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_child_notices
            .len(),
        1
    );

    // 4. Compaction succeeds -> injects ChildNotice BEFORE queued-p1 and dispatches RunModel!
    rt.ingest_result(OperationResult::compaction_ok(
        compact_op.runtime_incarnation,
        compact_op.operation_id,
        root.clone(),
        compact_op.source_leaf_id,
        compact_op.context_hash,
        CompactionSummary::from_text("[summary] compacted history"),
    ))
    .expect("compaction ok");
    let s_after = rt.step(LogicalTime::from_millis(now)).expect("step after");
    now += 10;

    let m_q1 = find_run_model(&s_after.operations, &root);
    assert!(
        rt.inspect_thread(&root)
            .unwrap()
            .pending_child_notices
            .is_empty()
    );
    // Projected messages: [Summary, PreservedTail("assistant reply 2"), ChildNotice, "queued prompt one"]
    assert_eq!(m_q1.messages.len(), 4, "messages: {:?}", m_q1.messages);
    assert_eq!(
        m_q1.messages[0].content[0],
        ContentBlock::text("[summary] compacted history")
    );
    assert_eq!(
        m_q1.messages[1].content[0],
        ContentBlock::text("assistant reply 2")
    );
    assert_eq!(
        m_q1.messages[2].extra.get("notification_type"),
        Some(&json!("subagent_completed"))
    );
    assert_eq!(
        m_q1.messages[3].content[0],
        ContentBlock::text("queued prompt one")
    );

    // 5. Completing queued-p1 automatically launches queued-p2!
    rt.ingest_result(OperationResult::model_ok(
        m_q1.runtime_incarnation,
        m_q1.operation_id,
        root.clone(),
        m_q1.run_id,
        m_q1.step_id,
        m_q1.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "answer one")),
    ))
    .expect("q1 ok");
    let s_q2 = rt.step(LogicalTime::from_millis(now)).expect("step q2");
    now += 10;
    let m_q2 = find_run_model(&s_q2.operations, &root);
    assert_eq!(
        m_q2.messages.last().unwrap().content[0],
        ContentBlock::text("queued prompt two")
    );
    rt.ingest_result(OperationResult::model_ok(
        m_q2.runtime_incarnation,
        m_q2.operation_id,
        root.clone(),
        m_q2.run_id,
        m_q2.step_id,
        m_q2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "answer two")),
    ))
    .expect("q2 ok");
    let _ = rt
        .step(LogicalTime::from_millis(now))
        .expect("step q2 done");
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
}

#[test]
fn threshold_and_overflow_auto_compaction_release_slot_recover_once_and_prevent_infinite_loop() {
    // Part A: Threshold auto-compaction trigger.
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-threshold"));
        config.compaction_policy.auto_compact_threshold_tokens = Some(1_000);
        config.compaction_policy.keep_recent_messages = 1;
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .expect("attach");

        // Turn 1: usage 500 < 1000 -> settles to Idle, no compaction.
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("t1"),
            root.clone(),
            "turn 1",
        )))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(10)).unwrap();
        let m1 = find_run_model(&s.operations, &root);
        let mut resp1 =
            ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "reply 1"));
        resp1.usage = Some(TokenUsage {
            input_tokens: 400,
            output_tokens: 100,
            cache_read_tokens: None,
            cache_write_tokens: None,
        });
        rt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            root.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            resp1,
        ))
        .unwrap();
        let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
        assert!(s1.operations.is_empty());
        assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);

        // Turn 2: usage 1050 >= 1000 -> settles Run and immediately emits CompactContext(Threshold).
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("t2"),
            root.clone(),
            "turn 2",
        )))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(30)).unwrap();
        let m2 = find_run_model(&s.operations, &root);
        let mut resp2 =
            ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "reply 2"));
        resp2.usage = Some(TokenUsage {
            input_tokens: 800,
            output_tokens: 250,
            cache_read_tokens: None,
            cache_write_tokens: None,
        });
        rt.ingest_result(OperationResult::model_ok(
            m2.runtime_incarnation,
            m2.operation_id,
            root.clone(),
            m2.run_id,
            m2.step_id,
            m2.attempt,
            false,
            resp2,
        ))
        .unwrap();
        let s2 = rt.step(LogicalTime::from_millis(40)).unwrap();
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::Compacting
        );
        let compact_op = s2
            .operations
            .iter()
            .find_map(|o| match o {
                Operation::CompactContext(c) => Some(c.clone()),
                _ => None,
            })
            .expect("Threshold CompactContext");
        assert_eq!(compact_op.reason, CompactionReason::Threshold);
    }

    // Part B: Overflow auto-compaction releases run slot, recovers once, and forbids second overflow loop
    // (and forbids auto-compaction when emitted_partial_output == true).
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-overflow-recovery"));
        config.max_active_main_runs = 1;
        config.compaction_policy.auto_compact_on_overflow = true;
        config.compaction_policy.keep_recent_messages = 1;
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("rt");
        let a = ThreadId::new("thread-a");
        let b = ThreadId::new("thread-b");
        rt.attach_thread(AttachThreadSpec::new(a.clone(), PersistenceMode::Ephemeral))
            .unwrap();
        rt.attach_thread(AttachThreadSpec::new(b.clone(), PersistenceMode::Ephemeral))
            .unwrap();

        let (mut now, _) = seed_two_turn_thread(&mut rt, &a, 10);

        // Start A (acquires only main slot) and B (waits in AwaitingSlot).
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("a-big"),
            a.clone(),
            "big prompt causing overflow",
        )))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        let m_a1 = find_run_model(&s.operations, &a);

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("b-p1"),
            b.clone(),
            "b waits for slot",
        )))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        assert_eq!(
            rt.inspect_thread(&b).unwrap().run_phase,
            Some(RunPhase::AwaitingSlot)
        );

        // A hits ContextOverflow (emitted_partial_output = false) -> enters Compacting AND releases slot!
        rt.ingest_result(OperationResult::model_err(
            m_a1.runtime_incarnation,
            m_a1.operation_id,
            a.clone(),
            m_a1.run_id,
            m_a1.step_id,
            m_a1.attempt,
            false,
            OperationError::model(ModelFailureKind::ContextOverflow, "context limit exceeded"),
        ))
        .unwrap();
        let s_ov = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;

        assert_eq!(
            rt.inspect_thread(&a).unwrap().status,
            ThreadStatus::Compacting
        );
        let compact_op = s_ov
            .operations
            .iter()
            .find_map(|o| match o {
                Operation::CompactContext(c) if c.thread_id == a => Some(c.clone()),
                _ => None,
            })
            .expect("Overflow CompactContext");
        assert_eq!(compact_op.reason, CompactionReason::Overflow);
        // Because A released the main slot on entering Compacting, B immediately runs!
        let m_b1 = find_run_model(&s_ov.operations, &b);

        // A's compaction succeeds while B still holds the slot -> A resumes in Running(AwaitingSlot)!
        rt.ingest_result(OperationResult::compaction_ok(
            compact_op.runtime_incarnation,
            compact_op.operation_id,
            a.clone(),
            compact_op.source_leaf_id,
            compact_op.context_hash,
            CompactionSummary::from_text("[overflow summary]"),
        ))
        .unwrap();
        let s_res = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        assert!(s_res.operations.is_empty());
        assert_eq!(rt.inspect_thread(&a).unwrap().status, ThreadStatus::Running);
        assert_eq!(
            rt.inspect_thread(&a).unwrap().run_phase,
            Some(RunPhase::AwaitingSlot)
        );

        // B completes -> releases slot -> A dispatches resumed RunModel with compacted context!
        rt.ingest_result(OperationResult::model_ok(
            m_b1.runtime_incarnation,
            m_b1.operation_id,
            b.clone(),
            m_b1.run_id,
            m_b1.step_id,
            m_b1.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "b ok")),
        ))
        .unwrap();
        let s_a2 = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        let m_a2 = find_run_model(&s_a2.operations, &a);
        assert_eq!(m_a2.run_id, m_a1.run_id);
        assert_eq!(
            m_a2.messages[0].content[0],
            ContentBlock::text("[overflow summary]")
        );
        assert_eq!(
            m_a2.messages[1].content[0],
            ContentBlock::text("big prompt causing overflow")
        );

        // A hits ContextOverflow a SECOND time on the SAME run -> MUST NOT compact again!
        rt.ingest_result(OperationResult::model_err(
            m_a2.runtime_incarnation,
            m_a2.operation_id,
            a.clone(),
            m_a2.run_id,
            m_a2.step_id,
            m_a2.attempt,
            false,
            OperationError::model(ModelFailureKind::ContextOverflow, "still too big"),
        ))
        .unwrap();
        let s_fail2 = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        assert!(
            s_fail2.operations.is_empty(),
            "second ContextOverflow on same run must not loop compaction"
        );
        assert_eq!(rt.inspect_thread(&a).unwrap().status, ThreadStatus::Errored);
        assert!(s_fail2.events.iter().any(|e| matches!(
            &e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Failed { error }
            } if error.kind == OperationErrorKind::Model {
                failure_kind: ModelFailureKind::ContextOverflow
            }
        )));

        // emitted_partial_output == true MUST forbid auto-compaction even on first overflow!
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("a-partial"),
            a.clone(),
            "streaming overflow",
        )))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        let m_a3 = find_run_model(&s.operations, &a);
        rt.ingest_result(OperationResult::model_err(
            m_a3.runtime_incarnation,
            m_a3.operation_id,
            a.clone(),
            m_a3.run_id,
            m_a3.step_id,
            m_a3.attempt,
            true,
            OperationError::model(ModelFailureKind::ContextOverflow, "overflow after partial"),
        ))
        .unwrap();
        let s_partial = rt.step(LogicalTime::from_millis(now)).unwrap();
        assert!(s_partial.operations.is_empty());
        assert_eq!(rt.inspect_thread(&a).unwrap().status, ThreadStatus::Errored);
    }
}

#[derive(Clone, Copy, Debug)]
enum CompactionTermination {
    ProviderError,
    Timeout,
    Abort,
}

#[test]
fn compaction_failure_timeout_and_abort_closure_retains_child_notices_and_settles_queued_prompts_without_loop()
 {
    for trigger_reason in [CompactionReason::Manual, CompactionReason::Overflow] {
        for termination in [
            CompactionTermination::ProviderError,
            CompactionTermination::Timeout,
            CompactionTermination::Abort,
        ] {
            let mut config = RuntimeConfig::new(SessionId::new(format!(
                "sess-closure-{trigger_reason:?}-{termination:?}"
            )));
            config.enable_collab_tools = true;
            let mut policy = CompactionPolicy::default()
                .with_auto_compact_on_overflow(true)
                .with_keep_recent_messages(1);
            if matches!(termination, CompactionTermination::Timeout) {
                policy = policy.with_compaction_timeout_ms(500);
            }
            config.compaction_policy = policy;

            let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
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

            let (mut now, _) = seed_two_turn_thread(&mut rt, &root, 10);

            // Start child background run that will complete while root is Compacting.
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("child-run"),
                child.clone(),
                "child task",
            )))
            .unwrap();
            let s = rt.step(LogicalTime::from_millis(now)).unwrap();
            now += 10;
            let child_m = find_run_model(&s.operations, &child);

            // Enter Compacting via either Manual or ContextOverflow!
            let (compact_op, overflow_cmd_id) = match trigger_reason {
                CompactionReason::Manual => {
                    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
                        command_id: CommandId::new("manual-compact"),
                        thread_id: root.clone(),
                    }))
                    .unwrap();
                    let s = rt.step(LogicalTime::from_millis(now)).unwrap();
                    let op = s
                        .operations
                        .iter()
                        .find_map(|o| match o {
                            Operation::CompactContext(c) => Some(c.clone()),
                            _ => None,
                        })
                        .expect("manual CompactContext");
                    (op, None)
                }
                CompactionReason::Overflow => {
                    let cmd_id = CommandId::new("overflow-prompt");
                    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                        cmd_id.clone(),
                        root.clone(),
                        "trigger overflow",
                    )))
                    .unwrap();
                    let s = rt.step(LogicalTime::from_millis(now)).unwrap();
                    now += 10;
                    let m = find_run_model(&s.operations, &root);
                    rt.ingest_result(OperationResult::model_err(
                        m.runtime_incarnation,
                        m.operation_id,
                        root.clone(),
                        m.run_id,
                        m.step_id,
                        m.attempt,
                        false,
                        OperationError::model(ModelFailureKind::ContextOverflow, "context full"),
                    ))
                    .unwrap();
                    let s = rt.step(LogicalTime::from_millis(now)).unwrap();
                    let op = s
                        .operations
                        .iter()
                        .find_map(|o| match o {
                            Operation::CompactContext(c) => Some(c.clone()),
                            _ => None,
                        })
                        .expect("overflow CompactContext");
                    (op, Some(cmd_id))
                }
                CompactionReason::Threshold => unreachable!(),
                _ => unreachable!(),
            };
            assert_eq!(compact_op.reason, trigger_reason);
            assert_eq!(
                rt.inspect_thread(&root).unwrap().status,
                ThreadStatus::Compacting
            );

            // Simultaneously enqueue a Prompt AND deliver a ChildNotice while Compacting!
            let queued_cmd_id = CommandId::new("queued-during-compacting");
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                queued_cmd_id.clone(),
                root.clone(),
                "queued prompt while compacting",
            )))
            .expect("admit queued prompt");
            rt.ingest_result(OperationResult::model_ok(
                child_m.runtime_incarnation,
                child_m.operation_id,
                child.clone(),
                child_m.run_id,
                child_m.step_id,
                child_m.attempt,
                false,
                ModelResponse::from_message(CanonicalMessage::text(
                    MessageRole::Assistant,
                    "child report must survive",
                )),
            ))
            .expect("child ok");
            now += 10;
            let s_q = rt.step(LogicalTime::from_millis(now)).unwrap();
            assert!(
                !s_q.operations
                    .iter()
                    .any(|o| matches!(o, Operation::RunModel(_)))
            );
            assert_eq!(
                rt.inspect_thread(&root)
                    .unwrap()
                    .pending_child_notices
                    .len(),
                1
            );

            // Trigger the termination cause!
            let s_term = match termination {
                CompactionTermination::ProviderError => {
                    now += 10;
                    rt.ingest_result(OperationResult::compaction_err(
                        compact_op.runtime_incarnation,
                        compact_op.operation_id,
                        root.clone(),
                        compact_op.source_leaf_id,
                        compact_op.context_hash.clone(),
                        OperationError::model(ModelFailureKind::Fatal, "summarizer 500"),
                    ))
                    .expect("ingest compaction err");
                    rt.step(LogicalTime::from_millis(now)).unwrap()
                }
                CompactionTermination::Timeout => {
                    let dl = compact_op.deadline.expect("compaction deadline");
                    assert_eq!(s_q.next_wakeup, Some(dl));
                    // 1ms before deadline must NOT expire!
                    let s_early = rt
                        .step(LogicalTime::from_millis(dl.as_millis() - 1))
                        .unwrap();
                    assert_eq!(
                        rt.inspect_thread(&root).unwrap().status,
                        ThreadStatus::Compacting
                    );
                    assert_eq!(s_early.next_wakeup, Some(dl));
                    // Exact `now == deadline` MUST expire!
                    now = dl.as_millis();
                    rt.step(dl).unwrap()
                }
                CompactionTermination::Abort => {
                    now += 10;
                    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
                        command_id: CommandId::new("abort-compaction"),
                        thread_id: root.clone(),
                        reason: Some("user aborted compaction".to_string()),
                    }))
                    .expect("ingest abort");
                    rt.step(LogicalTime::from_millis(now)).unwrap()
                }
            };

            // ASSERTION 1: ZERO RunModel emitted (never blindly start queued prompt into overflow loop!).
            assert!(
                !s_term
                    .operations
                    .iter()
                    .any(|o| matches!(o, Operation::RunModel(_))),
                "must NEVER auto-start RunModel on compaction {termination:?} ({trigger_reason:?})"
            );

            // ASSERTION 2: On Timeout & Abort, Cancel(CompactContext) emitted and late receipt ignored!
            if matches!(
                termination,
                CompactionTermination::Timeout | CompactionTermination::Abort
            ) {
                assert!(s_term.operations.iter().any(|o| matches!(
                    o,
                    Operation::Cancel(c)
                        if c.target_operation_id == compact_op.operation_id
                            && c.target_operation_kind == OperationKind::CompactContext
                )));
            }

            // ASSERTION 3: Queued Prompt (AND suspended overflow Run if any) immediately settled with
            // explicit terminal outcome (`Failed(CompactionFailed)` or `Aborted`).
            let settled_for_cmd = |cmd: &CommandId| -> Option<RunOutcome> {
                s_term.events.iter().find_map(|e| match &e.payload {
                    RuntimeEventPayload::RunSettled { outcome }
                        if e.command_id.as_ref() == Some(cmd) =>
                    {
                        Some(outcome.clone())
                    }
                    _ => None,
                })
            };

            let queued_outcome = settled_for_cmd(&queued_cmd_id)
                .expect("queued prompt MUST immediately reach explicit terminal RunSettled");
            match termination {
                CompactionTermination::ProviderError | CompactionTermination::Timeout => {
                    assert_eq!(
                        rt.inspect_thread(&root).unwrap().status,
                        ThreadStatus::Errored
                    );
                    assert!(
                        matches!(
                            &queued_outcome,
                            RunOutcome::Failed { error }
                                if error.kind == OperationErrorKind::CompactionFailed
                                    && error.code == "compaction_failed"
                        ),
                        "expected Failed(CompactionFailed), got {queued_outcome:?}"
                    );
                    if let Some(ref ov_cmd) = overflow_cmd_id {
                        let ov_outcome = settled_for_cmd(ov_cmd).expect(
                            "suspended overflow run MUST also settle as Failed(CompactionFailed)",
                        );
                        assert!(matches!(
                            ov_outcome,
                            RunOutcome::Failed { error }
                                if error.kind == OperationErrorKind::CompactionFailed
                        ));
                    }
                }
                CompactionTermination::Abort => {
                    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
                    assert!(matches!(
                        &queued_outcome,
                        RunOutcome::Aborted {
                            side_effect_status: SideEffectStatus::None,
                            ..
                        }
                    ));
                    if let Some(ref ov_cmd) = overflow_cmd_id {
                        let ov_outcome = settled_for_cmd(ov_cmd)
                            .expect("suspended overflow run MUST also settle as Aborted");
                        assert!(matches!(
                            ov_outcome,
                            RunOutcome::Aborted {
                                side_effect_status: SideEffectStatus::None,
                                ..
                            }
                        ));
                    }
                }
            }

            // ASSERTION 4: Queued ChildNotice MUST BE RETAINED (never dropped!) and delivered on
            // the next healthy Prompt run!
            let retained = &rt.inspect_thread(&root).unwrap().pending_child_notices;
            assert_eq!(
                retained.len(),
                1,
                "ChildNotice MUST survive compaction {termination:?} ({trigger_reason:?})"
            );
            assert_eq!(
                retained[0].final_text.as_deref(),
                Some("child report must survive")
            );

            // Verify late compaction result after timeout/abort is idempotently ignored.
            if matches!(
                termination,
                CompactionTermination::Timeout | CompactionTermination::Abort
            ) {
                now += 10;
                rt.ingest_result(OperationResult::compaction_ok(
                    compact_op.runtime_incarnation,
                    compact_op.operation_id,
                    root.clone(),
                    compact_op.source_leaf_id,
                    compact_op.context_hash.clone(),
                    CompactionSummary::from_text("too late"),
                ))
                .expect("late compaction receipt buffered");
                let s_late = rt.step(LogicalTime::from_millis(now)).unwrap();
                assert!(s_late.events.iter().any(|e| matches!(
                    e.payload,
                    RuntimeEventPayload::IgnoredOperationResult {
                        reason: IgnoredResultReason::Late,
                        ..
                    }
                )));
            }

            // Start a fresh healthy Prompt and verify the retained ChildNotice is delivered!
            now += 10;
            rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                CommandId::new("healthy-recovery"),
                root.clone(),
                "fresh healthy prompt",
            )))
            .expect("admit fresh prompt");
            let s_recover = rt.step(LogicalTime::from_millis(now)).unwrap();
            let m_rec = find_run_model(&s_recover.operations, &root);
            assert!(
                rt.inspect_thread(&root)
                    .unwrap()
                    .pending_child_notices
                    .is_empty()
            );
            let len = m_rec.messages.len();
            assert_eq!(
                m_rec.messages[len - 2].extra.get("notification_type"),
                Some(&json!("subagent_completed"))
            );
            assert_eq!(
                m_rec.messages[len - 1].content[0],
                ContentBlock::text("fresh healthy prompt")
            );
        }
    }
}

#[test]
fn same_tick_prompt_collision_with_compaction_termination_and_close_thread_during_compacting() {
    // Part A: Same-tick Prompt + Compaction(Err) MUST settle Prompt as Failed(CompactionFailed)
    // and NEVER dispatch RunModel!
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-same-tick-err"));
        config.compaction_policy.keep_recent_messages = 1;
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).unwrap();
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .unwrap();
        let (mut now, _) = seed_two_turn_thread(&mut rt, &root, 10);

        rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("c1"),
            thread_id: root.clone(),
        }))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        let op = s
            .operations
            .iter()
            .find_map(|o| match o {
                Operation::CompactContext(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap();

        // Submit BOTH Prompt and Compaction(Err) in the SAME tick!
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("same-tick-prompt"),
            root.clone(),
            "colliding prompt",
        )))
        .expect("admitted while Compacting");
        rt.ingest_result(OperationResult::compaction_err(
            op.runtime_incarnation,
            op.operation_id,
            root.clone(),
            op.source_leaf_id,
            op.context_hash,
            OperationError::model(ModelFailureKind::Fatal, "boom"),
        ))
        .expect("err ingested");
        let s_col = rt.step(LogicalTime::from_millis(now)).unwrap();
        assert!(
            !s_col
                .operations
                .iter()
                .any(|o| matches!(o, Operation::RunModel(_))),
            "same-tick Prompt colliding with Compaction failure must NEVER start RunModel"
        );
        assert!(s_col.events.iter().any(|e| matches!(
            &e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Failed { error }
            } if e.command_id.as_ref() == Some(&CommandId::new("same-tick-prompt"))
                && error.kind == OperationErrorKind::CompactionFailed
        )));
    }

    // Part B: CloseThread while Compacting cancels CompactContext and settles queued Prompt as Aborted.
    {
        let mut config = RuntimeConfig::new(SessionId::new("sess-close-compacting"));
        config.compaction_policy.keep_recent_messages = 1;
        let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).unwrap();
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Ephemeral,
        ))
        .unwrap();
        let (mut now, _) = seed_two_turn_thread(&mut rt, &root, 10);

        rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
            command_id: CommandId::new("c-close"),
            thread_id: root.clone(),
        }))
        .unwrap();
        let s = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;
        let op = s
            .operations
            .iter()
            .find_map(|o| match o {
                Operation::CompactContext(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap();

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("queued-before-close"),
            root.clone(),
            "will abort on close",
        )))
        .unwrap();
        let _ = rt.step(LogicalTime::from_millis(now)).unwrap();
        now += 10;

        rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("close-1"),
            thread_id: root.clone(),
        }))
        .unwrap();
        let s_close = rt.step(LogicalTime::from_millis(now)).unwrap();
        assert_eq!(
            rt.inspect_thread(&root).unwrap().status,
            ThreadStatus::Closed
        );
        assert!(s_close.operations.iter().any(|o| matches!(
            o,
            Operation::Cancel(c)
                if c.target_operation_id == op.operation_id
                    && c.target_operation_kind == OperationKind::CompactContext
        )));
        assert!(s_close.events.iter().any(|e| matches!(
            &e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Aborted {
                    side_effect_status: SideEffectStatus::None,
                    ..
                }
            } if e.command_id.as_ref() == Some(&CommandId::new("queued-before-close"))
        )));
    }
}
