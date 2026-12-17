//! Active-window integrity across compaction and Fork (ticket 11).
//!
//! The active window is the transcript slice the host hands back to `Runtime::recover`.
//! Recovery must verify every internal predecessor, allow entry-id gaps that belong to other
//! threads, and refuse a window that silently lost its latest compaction barrier or a
//! required first/last entry instead of falling back to an older summary.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, CompactionPolicy, CompactionSummary,
    ContentBlock, CoreCheckpoint, CoreError, EntryId, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationResult, PromptCommand, RecoveryPolicy, Runtime, RuntimeCommand,
    RuntimeConfig, SessionId, StepOutput, ThreadId, ToolAuthorizationDecision, ToolCall,
    ToolCallId, ToolSpec, TranscriptEntry,
};
use serde_json::{Value, json};

fn at(t: u64) -> LogicalTime {
    LogicalTime::from_millis(t)
}

fn tid(id: &str) -> ThreadId {
    ThreadId::new(id)
}

fn windows_config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("window-validation"))
        .with_enable_collab_tools(true)
        .with_tool(ToolSpec {
            name: "sample".into(),
            read_only: false,
            sequential: true,
            interrupts_run: false,
            schema_version: None,
            metadata: BTreeMap::new(),
        });
    cfg.compaction_policy = CompactionPolicy::default().with_keep_recent_messages(1);
    cfg
}

fn model_for(out: &StepOutput, id: &str) -> agentkit_runtime_core::RunModelOperation {
    out.operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == tid(id) => Some(m.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected RunModel for {id}, got {:?}", out.operations))
}

fn model_ok(
    m: &agentkit_runtime_core::RunModelOperation,
    response: ModelResponse,
) -> OperationResult {
    OperationResult::model_ok(
        m.runtime_incarnation,
        m.operation_id,
        m.thread_id.clone(),
        m.run_id,
        m.step_id,
        m.attempt,
        false,
        response,
    )
}

fn text_response(text: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text))
}

fn calls_response(calls: &[(&str, &str, Value)]) -> ModelResponse {
    let mut msg = CanonicalMessage::text(MessageRole::Assistant, "go");
    let mut actions = Vec::new();
    for (id, name, args) in calls {
        msg.content.push(ContentBlock::ToolUse {
            call_id: ToolCallId::new(*id),
            name: (*name).to_string(),
            arguments: args.clone(),
            extra: BTreeMap::new(),
        });
        actions.push(ToolCall {
            call_id: ToolCallId::new(*id),
            name: (*name).to_string(),
            arguments: args.clone(),
            extra: BTreeMap::new(),
        });
    }
    let mut reply = ModelResponse::from_message(msg);
    reply.tool_calls = actions;
    reply
}

fn authorize_allow(rt: &mut Runtime, out: &StepOutput) {
    let Operation::AuthorizeTool(a) = out.operations[0].clone() else {
        panic!("expected one AuthorizeTool, got {:?}", out.operations);
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        a.runtime_incarnation,
        a.operation_id,
        a.thread_id.clone(),
        a.run_id,
        a.step_id,
        a.call_id.clone(),
        ToolAuthorizationDecision::allow(a.raw_arguments.clone()).unwrap(),
    ))
    .unwrap();
}

fn outline(messages: &[CanonicalMessage]) -> Vec<String> {
    messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .map(|c| match c {
                    ContentBlock::Text { text, .. } => text.clone(),
                    ContentBlock::ToolUse { call_id, .. } => format!("use({})", call_id.as_str()),
                    ContentBlock::ToolResult { call_id, .. } => {
                        format!("result({})", call_id.as_str())
                    }
                    _ => "other".to_string(),
                })
                .collect::<Vec<_>>()
                .join("+")
        })
        .collect()
}

fn compact(rt: &mut Runtime, summary: &str, time: u64) {
    rt.ingest_command(RuntimeCommand::Compact(
        agentkit_runtime_core::CompactCommand {
            command_id: CommandId::new(format!("compact-{summary}")),
            thread_id: tid("r"),
        },
    ))
    .unwrap();
    let out = rt.step(at(time)).unwrap();
    let [Operation::CompactContext(op)] = out.operations.as_slice() else {
        panic!("expected CompactContext, got {:?}", out.operations);
    };
    let op = op.clone();
    rt.ingest_result(OperationResult::compaction_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.source_leaf_id,
        op.context_hash.clone(),
        CompactionSummary::from_text(summary),
    ))
    .unwrap();
    rt.step(at(time + 1)).unwrap();
}

fn collect_windows(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    rt.inspect_graph()
        .threads
        .iter()
        .filter_map(|summary| {
            let view = rt.inspect_thread(&summary.thread_id)?;
            view.leaf_id
                .map(|_| (summary.thread_id.clone(), view.transcript))
        })
        .collect()
}

fn recover_error(
    cfg: RuntimeConfig,
    checkpoint: CoreCheckpoint,
    entries: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
) -> CoreError {
    Runtime::recover(
        cfg,
        checkpoint,
        entries,
        at(100),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect_err("recovery must reject the damaged active window")
}

/// Two compactions, then a Fork: the child copies `[2..7]` and appends its own task as entry
/// 9, skipping entry 8 which belongs to the parent. This is the reviewed `windows.rs` shape.
fn two_compactions_then_fork() -> (RuntimeConfig, Runtime, ThreadId, ThreadId) {
    let cfg = windows_config();
    let mut rt = Runtime::new(cfg.clone(), at(0)).unwrap();
    rt.attach_thread(AttachThreadSpec::new(tid("r"))).unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-r"),
        tid("r"),
        "test",
    )))
    .unwrap();
    let out = rt.step(at(1)).unwrap();
    let m = model_for(&out, "r");
    rt.ingest_result(model_ok(
        &m,
        calls_response(&[("a", "sample", json!({})), ("b", "sample", json!({}))]),
    ))
    .unwrap();
    let mut out = rt.step(at(2)).unwrap();
    for t in [3u64, 5] {
        authorize_allow(&mut rt, &out);
        let Operation::RunTool(u) = rt.step(at(t)).unwrap().operations[0].clone() else {
            panic!("expected RunTool, got {:?}", out.operations);
        };
        rt.ingest_result(OperationResult::tool_ok(
            u.runtime_incarnation,
            u.operation_id,
            u.thread_id.clone(),
            u.run_id,
            u.step_id,
            u.call_id.clone(),
            json!({"ok": true}),
        ))
        .unwrap();
        out = rt.step(at(t + 1)).unwrap();
    }
    let _pending_model = model_for(&out, "r");

    rt.ingest_command(RuntimeCommand::Abort(agentkit_runtime_core::AbortCommand {
        command_id: CommandId::new("abort"),
        thread_id: tid("r"),
        reason: None,
    }))
    .unwrap();
    rt.step(at(7)).unwrap();

    compact(&mut rt, "S1", 8);
    compact(&mut rt, "S2", 10);

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("parent-after-summary"),
        tid("r"),
        "parent after summary",
    )))
    .unwrap();
    let out = rt.step(at(12)).unwrap();
    let m = model_for(&out, "r");
    rt.ingest_result(model_ok(
        &m,
        calls_response(&[("s", "spawn_agent", json!({"mode": "fork", "task": "child"}))]),
    ))
    .unwrap();
    let fork = rt.step(at(13)).unwrap();
    let child = fork.new_threads[0].thread_id.clone();
    (cfg, rt, tid("r"), child)
}

#[test]
fn fork_after_two_compactions_recovers_latest_summary_and_allows_parent_id_gap() {
    let (cfg, rt, root, child) = two_compactions_then_fork();
    let root_view = rt.inspect_thread(&root).unwrap();
    let child_view = rt.inspect_thread(&child).unwrap();
    let root_ids: Vec<u64> = root_view.transcript.iter().map(|e| e.entry_id.0).collect();
    let child_ids: Vec<u64> = child_view.transcript.iter().map(|e| e.entry_id.0).collect();
    assert_eq!(root_ids, vec![2, 3, 4, 5, 6, 7, 8, 10]);
    assert_eq!(child_ids, vec![2, 3, 4, 5, 6, 7, 9]);
    assert!(
        !child_ids.contains(&8),
        "entry 8 belongs to the parent; the child's legal gap must be accepted"
    );
    assert!(
        !root_ids.contains(&9),
        "entry 9 belongs to the child; the parent's legal gap must be accepted"
    );
    // The retained first copied entry may point at a predecessor outside the child window.
    assert_eq!(child_view.transcript[0].entry_id, EntryId(2));
    assert_eq!(child_view.transcript[0].parent_entry_id, Some(EntryId(1)));
    assert!(
        !child_ids.contains(&1),
        "the first retained entry's predecessor is outside its window"
    );

    let windows = collect_windows(&rt);
    let (mut recovered, out) = Runtime::recover(
        cfg.clone(),
        rt.checkpoint(),
        windows.clone(),
        at(15),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("the complete window with a legal inter-thread gap must recover");
    assert!(out.state_changed);
    assert!(out.operations.is_empty(), "recovery must not replay work");

    recovered
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("post-recovery"),
            child.clone(),
            "post-recovery",
        )))
        .unwrap();
    let next = recovered.step(at(16)).unwrap();
    let child_model = model_for(&next, child.as_str());
    let child_outline = outline(&child_model.messages);
    assert!(
        child_outline.iter().any(|m| m.contains("S2")),
        "recovered child must see the latest summary S2, got {child_outline:?}"
    );
    assert!(
        child_outline.iter().all(|m| !m.contains("S1")),
        "recovered child must not fall back to S1, got {child_outline:?}"
    );
    assert_eq!(
        child_outline.last().map(String::as_str),
        Some("post-recovery")
    );

    // Omitting the latest barrier (entry 6) must fail instead of silently falling back to S1.
    let mut missing_summary = windows.clone();
    missing_summary
        .get_mut(&child)
        .unwrap()
        .retain(|e| e.entry_id != EntryId(6));
    let err = recover_error(cfg.clone(), rt.checkpoint(), missing_summary);
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");

    // Omitting an internal entry breaks the predecessor chain.
    for missing in [EntryId(4), EntryId(5), EntryId(7)] {
        let mut damaged = windows.clone();
        damaged
            .get_mut(&child)
            .unwrap()
            .retain(|e| e.entry_id != missing);
        let err = recover_error(cfg.clone(), rt.checkpoint(), damaged);
        assert_eq!(
            err.code(),
            "corrupted_checkpoint",
            "missing {missing}: {err:?}"
        );
    }

    // Omitting the first retained entry leaves an orphan ToolResult at the front.
    let mut missing_first = windows.clone();
    missing_first
        .get_mut(&child)
        .unwrap()
        .retain(|e| e.entry_id != EntryId(2));
    let err = recover_error(cfg.clone(), rt.checkpoint(), missing_first);
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");

    // Omitting the last entry does not reach leaf_id (already enforced, kept as control).
    let mut missing_last = windows.clone();
    missing_last.get_mut(&child).unwrap().pop();
    let err = recover_error(cfg.clone(), rt.checkpoint(), missing_last);
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");

    // Root's compacted window is also protected: a missing internal item or its required first
    // retained entry fails.
    let mut root_damaged = windows.clone();
    root_damaged
        .get_mut(&root)
        .unwrap()
        .retain(|e| e.entry_id != EntryId(4));
    let err = recover_error(cfg.clone(), rt.checkpoint(), root_damaged);
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");

    let mut root_missing_first = windows;
    root_missing_first
        .get_mut(&root)
        .unwrap()
        .retain(|e| e.entry_id != EntryId(2));
    let err = recover_error(cfg, rt.checkpoint(), root_missing_first);
    assert_eq!(err.code(), "corrupted_checkpoint", "{err:?}");
}

#[test]
fn uncompacted_window_rejects_missing_entries_while_cross_thread_gaps_are_legal() {
    // A clean, uncompacted four-entry history [1, 2, 3, 4].
    let cfg = RuntimeConfig::new(SessionId::new("window-plain"));
    let mut rt = Runtime::new(cfg.clone(), at(0)).unwrap();
    rt.attach_thread(AttachThreadSpec::new(tid("r"))).unwrap();
    for (idx, time) in [(1u64, 1u64), (2, 5)] {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("p{idx}")),
            tid("r"),
            format!("turn {idx}"),
        )))
        .unwrap();
        let out = rt.step(at(time)).unwrap();
        let m = model_for(&out, "r");
        rt.ingest_result(model_ok(&m, text_response("reply")))
            .unwrap();
        rt.step(at(time + 1)).unwrap();
    }
    let view = rt.inspect_thread(&tid("r")).unwrap();
    let ids: Vec<u64> = view.transcript.iter().map(|e| e.entry_id.0).collect();
    assert_eq!(ids, vec![1, 2, 3, 4]);
    let cp = rt.checkpoint();
    let full = BTreeMap::from([(tid("r"), view.transcript.clone())]);

    // Control: the complete window recovers.
    Runtime::recover(
        cfg.clone(),
        cp.clone(),
        full.clone(),
        at(10),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("complete uncompacted window must recover");

    // Missing internal entry (2) breaks the 1 -> 3 predecessor relation.
    let mut missing_internal = full.clone();
    missing_internal
        .get_mut(&tid("r"))
        .unwrap()
        .retain(|e| e.entry_id != EntryId(2));
    assert_eq!(
        recover_error(cfg.clone(), cp.clone(), missing_internal).code(),
        "corrupted_checkpoint"
    );

    // Missing necessary first entry leaves entry 2 pointing at a trimmed predecessor even
    // though this thread was never compacted or forked.
    let mut missing_first = full.clone();
    missing_first
        .get_mut(&tid("r"))
        .unwrap()
        .retain(|e| e.entry_id != EntryId(1));
    assert_eq!(
        recover_error(cfg.clone(), cp.clone(), missing_first).code(),
        "corrupted_checkpoint"
    );

    // Missing last entry does not reach leaf_id.
    let mut missing_last = full;
    missing_last.get_mut(&tid("r")).unwrap().pop();
    assert_eq!(
        recover_error(cfg.clone(), cp.clone(), missing_last).code(),
        "corrupted_checkpoint"
    );

    // Two threads interleaved: ids 1/3 belong to `a`, 2/4 belong to `b`. Each window skips
    // the other thread's ids and must still recover.
    let mut rt = Runtime::new(cfg.clone(), at(0)).unwrap();
    for id in ["a", "b"] {
        rt.attach_thread(AttachThreadSpec::new(tid(id))).unwrap();
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("p-{id}")),
            tid(id),
            format!("prompt {id}"),
        )))
        .unwrap();
    }
    let out = rt.step(at(1)).unwrap();
    let ma = model_for(&out, "a");
    let mb = model_for(&out, "b");
    rt.ingest_result(model_ok(&ma, text_response("reply a")))
        .unwrap();
    rt.ingest_result(model_ok(&mb, text_response("reply b")))
        .unwrap();
    rt.step(at(2)).unwrap();
    let va = rt.inspect_thread(&tid("a")).unwrap();
    let vb = rt.inspect_thread(&tid("b")).unwrap();
    let a_ids: Vec<u64> = va.transcript.iter().map(|e| e.entry_id.0).collect();
    let b_ids: Vec<u64> = vb.transcript.iter().map(|e| e.entry_id.0).collect();
    assert_eq!(a_ids, vec![1, 3]);
    assert_eq!(b_ids, vec![2, 4]);
    let interleaved = BTreeMap::from([
        (tid("a"), va.transcript.clone()),
        (tid("b"), vb.transcript.clone()),
    ]);
    Runtime::recover(
        cfg.clone(),
        rt.checkpoint(),
        interleaved.clone(),
        at(10),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("legal inter-thread gaps must recover");

    // Dropping a thread's first entry (2 for `b`) is still rejected even with gaps allowed.
    let mut b_missing_first = interleaved;
    b_missing_first
        .get_mut(&tid("b"))
        .unwrap()
        .retain(|e| e.entry_id != EntryId(2));
    assert_eq!(
        recover_error(cfg, rt.checkpoint(), b_missing_first).code(),
        "corrupted_checkpoint"
    );
}
