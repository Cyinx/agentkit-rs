//! The checkpoint / recovery contract (spec §2.4): an `O(1)` checkpoint without transcript
//! bodies, recovery from the active windows, and an honest recovery `StepOutput`.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, CommandOutcome, CompactCommand,
    CompactContextOperation, CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock,
    CoreCheckpoint, CoreError, EntryId, LogicalTime, MessageRole, ModelFailureKind, ModelResponse,
    Operation, OperationError, OperationResult, PromptCommand, RecoveryPolicy, RunOutcome,
    RunPhase, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, RuntimeIncarnation,
    SCHEMA_VERSION, SessionId, SideEffectStatus, StepOutput, ThreadId, ThreadStatus, ThreadView,
    ToolAuthorizationDecision, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind, jcs_canonicalize,
};
use serde_json::json;

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

fn config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("sess-checkpoint-recover-contract"));
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![ToolSpec {
        name: "write_file".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    cfg
}

fn prompt(id: &str, thread: &ThreadId, text: &str) -> RuntimeCommand {
    RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(id),
        thread.clone(),
        text,
    ))
}

fn text_response(text: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text))
}

fn tool_calls_response(calls: Vec<ToolCall>) -> ModelResponse {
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

fn model_result(
    op: &agentkit_runtime_core::RunModelOperation,
    response: ModelResponse,
) -> OperationResult {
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

fn run_model_for(out: &StepOutput, thread: &ThreadId) -> agentkit_runtime_core::RunModelOperation {
    out.operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected a RunModel for {thread}, got {:?}", out.operations))
}

fn entry_ids(view: &ThreadView) -> Vec<u64> {
    view.transcript.iter().map(|e| e.entry_id.0).collect()
}

fn outline(messages: &[CanonicalMessage]) -> Vec<(MessageRole, String)> {
    messages
        .iter()
        .map(|m| {
            let text = m
                .content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text, .. } => Some(text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("|");
            (m.role, text)
        })
        .collect()
}

/// The complete in-memory window of every thread that has entries: exactly what a caller
/// must hand back to `Runtime::recover`.
fn active_entries(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    rt.inspect_graph()
        .threads
        .iter()
        .filter_map(|summary| {
            let view = rt.inspect_thread(&summary.thread_id)?;
            if view.leaf_id.is_some() {
                Some((view.thread_id, view.transcript))
            } else {
                None
            }
        })
        .collect()
}

/// "Crash": the checkpoint travels through canonical JSON, the windows come from the last
/// committed deltas, and a fresh `Runtime` recovers from them.
fn crash_recover(
    rt: &Runtime,
    cfg: &RuntimeConfig,
    active: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
    at: u64,
) -> (Runtime, StepOutput) {
    let stored = jcs_canonicalize(&rt.checkpoint()).expect("canonical checkpoint JSON");
    let checkpoint = CoreCheckpoint::from_json_str(&stored).expect("stored checkpoint parses");
    Runtime::recover(
        cfg.clone(),
        checkpoint,
        active,
        ms(at),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover")
}

/// Prompt -> final assistant text, repeated `turns` times ("turn" / "reply").
fn settled_runs(rt: &mut Runtime, thread: &ThreadId, turns: usize, mut at: u64) -> u64 {
    for idx in 1..=turns {
        rt.ingest_command(prompt(&format!("p{idx}"), thread, "turn"))
            .unwrap();
        at += 10;
        let m = run_model_for(&rt.step(ms(at)).unwrap(), thread);
        rt.ingest_result(model_result(&m, text_response("reply")))
            .unwrap();
        at += 10;
        rt.step(ms(at)).unwrap();
    }
    at
}

fn compact(
    rt: &mut Runtime,
    thread: &ThreadId,
    id: &str,
    summary: &str,
    mut at: u64,
) -> (CompactContextOperation, u64) {
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new(id),
        thread_id: thread.clone(),
    }))
    .unwrap();
    at += 10;
    let out = rt.step(ms(at)).unwrap();
    let [Operation::CompactContext(op)] = out.operations.as_slice() else {
        panic!("expected one CompactContext, got {:?}", out.operations);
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
    at += 10;
    rt.step(ms(at)).unwrap();
    (op, at)
}

/// `count` alternating User / Assistant history entries with ids `first_id..`.
fn history_entries(count: u64, first_id: u64) -> Vec<TranscriptEntry> {
    (0..count)
        .map(|i| TranscriptEntry {
            entry_id: EntryId(first_id + i),
            parent_entry_id: i.checked_sub(1).map(|k| EntryId(first_id + k)),
            logical_time: ms(i),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Message {
                message: CanonicalMessage::text(
                    if i % 2 == 0 {
                        MessageRole::User
                    } else {
                        MessageRole::Assistant
                    },
                    "history",
                ),
            },
        })
        .collect()
}

#[test]

fn checkpoint_is_o1_without_transcript_bodies_and_recovers_from_active_entries() {
    let cfg = config();
    let mut rt = Runtime::new(cfg.clone(), ms(0)).unwrap();
    let short = ThreadId::new("short");
    let long = ThreadId::new("long");
    let mid = ThreadId::new("mid");
    let huge = ThreadId::new("huge");
    let empty = ThreadId::new("empty");
    let tiny = ThreadId::new("tiny");
    // The short thread is built first so its history gets ids 1..=7; attaching history
    // afterwards only moves the id counter forward.
    rt.attach_thread(AttachThreadSpec::new(short.clone()))
        .unwrap();
    let at = settled_runs(&mut rt, &short, 3, 0);
    compact(&mut rt, &short, "compact-short", "short summary", at);
    rt.attach_thread(AttachThreadSpec {
        initial_entries: history_entries(60, 100),
        ..AttachThreadSpec::new(long.clone())
    })
    .unwrap();
    rt.attach_thread(AttachThreadSpec {
        initial_entries: history_entries(6, 200),
        ..AttachThreadSpec::new(mid.clone())
    })
    .unwrap();
    rt.attach_thread(AttachThreadSpec {
        initial_entries: history_entries(600, 1000),
        ..AttachThreadSpec::new(huge.clone())
    })
    .unwrap();
    rt.attach_thread(AttachThreadSpec::new(empty.clone()))
        .unwrap();
    compact(&mut rt, &long, "compact-long", "long summary", at + 40);
    compact(&mut rt, &mid, "compact-mid", "mid summary", at + 80);
    // Attached last, so no barrier above could have taken this entry's id.
    rt.attach_thread(AttachThreadSpec {
        initial_entries: history_entries(1, 2000),
        ..AttachThreadSpec::new(tiny.clone())
    })
    .unwrap();
    assert_eq!(
        entry_ids(&rt.inspect_thread(&short).unwrap()),
        vec![5, 6, 7]
    );
    // Entry ids stay globally monotonic: a barrier takes the next id after every entry
    // attached so far, and nothing is renumbered by the trim.
    let long_barrier = EntryId(rt.inspect_thread(&huge).unwrap().leaf_id.unwrap().0 + 1);
    assert_eq!(long_barrier, EntryId(1600));
    assert_eq!(
        entry_ids(&rt.inspect_thread(&long).unwrap()),
        vec![158, 159, long_barrier.0]
    );
    assert_eq!(
        entry_ids(&rt.inspect_thread(&mid).unwrap()),
        vec![204, 205, long_barrier.0 + 1]
    );
    assert_eq!(
        entry_ids(&rt.inspect_thread(&huge).unwrap()).len(),
        600,
        "uncompacted history stays in memory in full"
    );

    // 1. O(1): a thread's checkpoint slice does not grow with its history.
    let checkpoint = rt.checkpoint();
    assert_eq!(checkpoint.schema_version, SCHEMA_VERSION);
    assert_eq!(checkpoint.threads.len(), 6);
    let slice_of = |tid: &ThreadId| {
        serde_json::to_string(
            checkpoint
                .threads
                .iter()
                .find(|t| t.thread_id == *tid)
                .unwrap(),
        )
        .unwrap()
    };
    let (long_json, mid_json) = (slice_of(&long), slice_of(&mid));
    let (huge_json, tiny_json) = (slice_of(&huge), slice_of(&tiny));
    // 60 vs 6 entries of history, both trimmed to a 3-entry window, and 600 vs 1 entry
    // still in memory: within each pair the slices differ only in the digits of the ids.
    assert!(
        long_json.len().abs_diff(mid_json.len()) <= 16,
        "{long_json} vs {mid_json}"
    );
    assert!(
        huge_json.len().abs_diff(tiny_json.len()) <= 16,
        "{huge_json} vs {tiny_json}"
    );
    assert!(
        huge_json.len() < 2 * tiny_json.len(),
        "{huge_json} vs {tiny_json}"
    );
    let json_text = serde_json::to_string(&checkpoint).unwrap();
    for body_marker in ["parent_entry_id", "\"transcript\"", "history", "\"role\""] {
        assert!(
            !json_text.contains(body_marker),
            "checkpoint must not inline transcript bodies; found `{body_marker}`"
        );
    }
    // The window bounds are what the caller needs to reload the in-memory part.
    let short_cp = checkpoint
        .threads
        .iter()
        .find(|t| t.thread_id == short)
        .unwrap();
    assert_eq!(short_cp.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(short_cp.leaf_id, Some(EntryId(7)));

    // 2. Recovery from the checkpoint plus the active windows rebuilds the same state.
    let before: Vec<(ThreadId, ThreadStatus, Vec<u64>, Option<EntryId>)> = rt
        .inspect_graph()
        .threads
        .iter()
        .map(|s| {
            let v = rt.inspect_thread(&s.thread_id).unwrap();
            (
                s.thread_id.clone(),
                s.status,
                entry_ids(&v),
                v.active_from_entry_id,
            )
        })
        .collect();
    let incarnation = rt.inspect_graph().runtime_incarnation;
    let counters = checkpoint.counters.clone();
    let known = checkpoint.known_thread_ids.clone();

    let windows = active_entries(&rt);
    let (mut recovered, out) = crash_recover(&rt, &cfg, windows.clone(), 9_000);
    assert!(out.state_changed);
    assert!(out.command_outcomes.is_empty());
    assert!(out.new_threads.is_empty());
    assert!(out.new_entries.is_empty(), "nothing was in flight");
    assert!(out.operations.is_empty());
    assert!(out.events.is_empty());
    assert_eq!(out.next_wakeup, None);

    let graph = recovered.inspect_graph();
    assert_eq!(graph.runtime_incarnation, RuntimeIncarnation(2));
    assert_eq!(incarnation, RuntimeIncarnation(1));
    let after: Vec<(ThreadId, ThreadStatus, Vec<u64>, Option<EntryId>)> = graph
        .threads
        .iter()
        .map(|s| {
            let v = recovered.inspect_thread(&s.thread_id).unwrap();
            (
                s.thread_id.clone(),
                s.status,
                entry_ids(&v),
                v.active_from_entry_id,
            )
        })
        .collect();
    assert_eq!(after, before, "every window, bound, and status survives");
    let recovered_checkpoint = recovered.checkpoint();
    assert_eq!(recovered_checkpoint.counters, counters);
    assert_eq!(recovered_checkpoint.known_thread_ids, known);
    assert_eq!(
        recovered_checkpoint.main_slot_queue,
        checkpoint.main_slot_queue
    );
    assert_eq!(
        recovered_checkpoint.sub_slot_queue,
        checkpoint.sub_slot_queue
    );

    // 3. The model context is identical before and after the round trip, trimmed window
    //    included, and ids keep increasing without reuse.
    rt.ingest_command(prompt("p-short", &short, "question"))
        .unwrap();
    let original = run_model_for(&rt.step(ms(9_100)).unwrap(), &short);
    recovered
        .ingest_command(prompt("p-short", &short, "question"))
        .unwrap();
    let resumed = run_model_for(&recovered.step(ms(9_100)).unwrap(), &short);
    assert_eq!(outline(&resumed.messages), outline(&original.messages));
    assert_eq!(
        outline(&resumed.messages),
        vec![
            (MessageRole::User, "short summary".to_string()),
            (MessageRole::User, "turn".to_string()),
            (MessageRole::Assistant, "reply".to_string()),
            (MessageRole::User, "question".to_string()),
        ]
    );
    assert_eq!(resumed.operation_id.0, original.operation_id.0);
    assert!(resumed.operation_id.0 > counters.next_operation_id - 1);

    // 4. The windows are validated: they must be exactly what the checkpoint describes.
    let mut truncated = windows.clone();
    truncated.get_mut(&short).unwrap().pop();
    let err = Runtime::recover(
        cfg.clone(),
        checkpoint.clone(),
        truncated,
        ms(9_000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap_err();
    assert!(
        matches!(err, CoreError::CorruptedCheckpoint { .. }),
        "{err:?}"
    );

    let mut with_prefix = windows.clone();
    let barrier = with_prefix.get(&long).unwrap().last().unwrap().clone();
    let mut full_history = history_entries(60, 100);
    full_history.push(barrier);
    with_prefix.insert(long.clone(), full_history);
    let err = Runtime::recover(
        cfg.clone(),
        checkpoint.clone(),
        with_prefix,
        ms(9_000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap_err();
    assert_eq!(err.code(), "corrupted_checkpoint");

    let mut missing = windows.clone();
    missing.remove(&short);
    let err = Runtime::recover(
        cfg.clone(),
        checkpoint.clone(),
        missing,
        ms(9_000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap_err();
    assert_eq!(err.code(), "corrupted_checkpoint");

    // An empty thread must not be handed any entry.
    let mut extra = windows.clone();
    extra.insert(empty.clone(), history_entries(1, 50_000));
    let err = Runtime::recover(
        cfg,
        checkpoint,
        extra,
        ms(9_000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap_err();
    assert_eq!(err.code(), "corrupted_checkpoint");
}

/// `(call_id, code, side_effect_status)` of every `ToolResult` in `messages`, in order.
fn tool_results(messages: &[CanonicalMessage]) -> Vec<(String, String, String)> {
    messages
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .map(|m| match &m.content[0] {
            ContentBlock::ToolResult {
                call_id,
                content,
                extra,
                ..
            } => (
                call_id.as_str().to_string(),
                content["code"].as_str().unwrap().to_string(),
                extra["side_effect_status"].as_str().unwrap().to_string(),
            ),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect()
}

#[test]
fn recover_reports_every_synthesized_tool_result_in_new_entries() {
    let mut cfg = config();
    cfg.tool_authorization_mode = ToolAuthorizationMode::Always;
    let mut rt = Runtime::new(cfg.clone(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    // A sequential write batch is interrupted after the first call was dispatched: c1 is
    // in flight, c2 was never started.
    rt.ingest_command(prompt("p1", &root, "write two files"))
        .unwrap();
    let m1 = run_model_for(&rt.step(ms(10)).unwrap(), &root);
    rt.ingest_result(model_result(
        &m1,
        tool_calls_response(vec![
            ToolCall {
                call_id: ToolCallId::new("c1"),
                name: "write_file".to_string(),
                arguments: json!({"path": "a.rs"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("c2"),
                name: "write_file".to_string(),
                arguments: json!({"path": "b.rs"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .unwrap();
    let out = rt.step(ms(20)).unwrap();
    let [Operation::AuthorizeTool(auth)] = out.operations.as_slice() else {
        panic!("expected one AuthorizeTool, got {:?}", out.operations);
    };
    assert_eq!(auth.call_id, ToolCallId::new("c1"));
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        root.clone(),
        auth.run_id,
        auth.step_id,
        auth.call_id.clone(),
        ToolAuthorizationDecision::allow(json!({"path": "a.rs"})).unwrap(),
    ))
    .unwrap();
    let out = rt.step(ms(30)).unwrap();
    let [Operation::RunTool(tool)] = out.operations.as_slice() else {
        panic!("expected one RunTool, got {:?}", out.operations);
    };
    assert_eq!(tool.call_id, ToolCallId::new("c1"));

    // Crash. The stored history is everything committed so far; the window in memory is
    // the same because nothing is pending.
    let committed = rt.inspect_thread(&root).unwrap().transcript;
    assert_eq!(
        committed.len(),
        2,
        "the prompt and the assistant tool-use message"
    );

    let (mut recovered, out) = crash_recover(&rt, &cfg, active_entries(&rt), 1_000);
    let view = recovered.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Errored);
    assert!(matches!(
        view.last_run_outcome,
        Some(RunOutcome::Interrupted {
            side_effect_status: SideEffectStatus::Unknown,
            ..
        })
    ));

    // 1. Both synthesized results are reported, paired with their original call ids.
    assert!(out.state_changed);
    assert!(out.operations.is_empty(), "nothing is replayed");
    assert_eq!(out.new_entries.len(), 2);
    assert!(out.new_entries.iter().all(|delta| delta.thread_id == root));
    let reported: Vec<TranscriptEntry> = out
        .new_entries
        .iter()
        .map(|delta| delta.entry.clone())
        .collect();
    let appended_messages: Vec<CanonicalMessage> = reported
        .iter()
        .map(|e| match &e.kind {
            TranscriptEntryKind::Message { message } => message.clone(),
            other => panic!("expected a message entry, got {other:?}"),
        })
        .collect();
    assert_eq!(
        tool_results(&appended_messages),
        vec![
            (
                "c1".to_string(),
                "interrupted".to_string(),
                "unknown".to_string()
            ),
            (
                "c2".to_string(),
                "interrupted".to_string(),
                "none".to_string()
            ),
        ],
        "the in-flight tool may have had effects; the unstarted one has none"
    );

    // 2. Committed history + reported deltas == the recovered in-memory window.
    let mut rebuilt = committed.clone();
    rebuilt.extend(reported.iter().cloned());
    assert_eq!(view.transcript, rebuilt);
    assert_eq!(view.leaf_id, reported.last().map(|e| e.entry_id));

    // 3. Every reported entry is announced, and the run settles honestly.
    for entry in &reported {
        assert!(out.events.iter().any(|ev| {
            matches!(
                &ev.payload,
                RuntimeEventPayload::MessageAppended { entry_id, role: MessageRole::Tool }
                    if *entry_id == entry.entry_id
            ) && ev.thread_id == root
        }));
    }
    assert!(out.events.iter().any(|ev| {
        ev.command_id.as_ref() == Some(&CommandId::new("p1"))
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Interrupted {
                        side_effect_status: SideEffectStatus::Unknown,
                        ..
                    },
                    ..
                }
            )
    }));
    assert!(
        out.events
            .iter()
            .all(|ev| ev.runtime_incarnation == RuntimeIncarnation(2))
    );

    // 4. Recovering again before anything new starts reports nothing: the synthesized
    //    results were reported exactly once.
    let (_, out_again) = crash_recover(&recovered, &cfg, active_entries(&recovered), 2_000);
    assert!(out_again.state_changed);
    assert!(out_again.new_entries.is_empty());
    assert!(out_again.events.is_empty());
    assert!(out_again.operations.is_empty());

    // 5. The model sees a well-formed context: every tool use is paired with a result.
    recovered
        .ingest_command(prompt("p2", &root, "what happened?"))
        .unwrap();
    let m2 = run_model_for(&recovered.step(ms(1_010)).unwrap(), &root);
    assert_eq!(
        m2.messages.iter().map(|m| m.role).collect::<Vec<_>>(),
        vec![
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::Tool,
            MessageRole::User,
        ]
    );
    assert_eq!(tool_results(&m2.messages).len(), 2);
}

#[test]
fn recover_clears_slot_queues_and_frees_the_pool() {
    let mut cfg = config();
    cfg.max_active_main_runs = 1;
    let mut rt = Runtime::new(cfg.clone(), ms(0)).unwrap();
    let first = ThreadId::new("a");
    let second = ThreadId::new("b");
    rt.attach_thread(AttachThreadSpec::new(first.clone()))
        .unwrap();
    rt.attach_thread(AttachThreadSpec::new(second.clone()))
        .unwrap();

    rt.ingest_command(prompt("p-a", &first, "hold the only slot"))
        .unwrap();
    run_model_for(&rt.step(ms(10)).unwrap(), &first);
    rt.ingest_command(prompt("p-b", &second, "wait for it"))
        .unwrap();
    rt.step(ms(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&second).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    // At the crash the pool is saturated and one waiter is queued.
    assert_eq!(rt.checkpoint().main_slot_queue, vec![second.clone()]);

    let (mut recovered, out) = crash_recover(&rt, &cfg, active_entries(&rt), 1_000);
    for tid in [&first, &second] {
        let view = recovered.inspect_thread(tid).unwrap();
        assert_eq!(view.status, ThreadStatus::Errored, "{tid}");
        assert!(matches!(
            view.last_run_outcome,
            Some(RunOutcome::Interrupted { .. })
        ));
        assert!(out.events.iter().any(|ev| {
            ev.thread_id == *tid
                && matches!(
                    ev.payload,
                    RuntimeEventPayload::RunSettled {
                        outcome: RunOutcome::Interrupted { .. },
                        ..
                    }
                )
        }));
    }
    let checkpoint = recovered.checkpoint();
    assert!(
        checkpoint.main_slot_queue.is_empty(),
        "the stale waiter must not survive recovery: {:?}",
        checkpoint.main_slot_queue
    );
    assert!(checkpoint.sub_slot_queue.is_empty());
    assert_eq!(recovered.inspect_graph().active_main_runs, 0);

    // A fresh run gets the slot immediately: no ghost waiter sits ahead of it.
    recovered
        .ingest_command(prompt("p-a2", &first, "try again"))
        .unwrap();
    let out = recovered.step(ms(1_010)).unwrap();
    let [Operation::RunModel(op)] = out.operations.as_slice() else {
        panic!("expected exactly one RunModel, got {:?}", out.operations);
    };
    assert_eq!(op.thread_id, first);
    assert_eq!(
        recovered.inspect_thread(&second).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(
        recovered.checkpoint().main_slot_queue,
        Vec::<ThreadId>::new()
    );
}

#[test]
fn recover_settles_the_run_suspended_by_an_interrupted_overflow_compaction() {
    let mut cfg = config();
    cfg.compaction_policy = CompactionPolicy::default().with_auto_compact_on_overflow(true);
    let mut rt = Runtime::new(cfg.clone(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let at = settled_runs(&mut rt, &root, 3, 0);

    // The model overflows on the fourth turn: the run is suspended behind an automatic
    // compaction instead of failing.
    rt.ingest_command(prompt("p4", &root, "turn")).unwrap();
    let m4 = run_model_for(&rt.step(ms(at + 10)).unwrap(), &root);
    rt.ingest_result(OperationResult::model_err(
        m4.runtime_incarnation,
        m4.operation_id,
        root.clone(),
        m4.run_id,
        m4.step_id,
        m4.attempt,
        false,
        OperationError::model(ModelFailureKind::ContextOverflow, "prompt too large"),
    ))
    .unwrap();
    let out = rt.step(ms(at + 20)).unwrap();
    let [Operation::CompactContext(compact_op)] = out.operations.as_slice() else {
        panic!("expected one CompactContext, got {:?}", out.operations);
    };
    assert_eq!(compact_op.reason, CompactionReason::Overflow);
    let view = rt.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Compacting);
    let suspended = view.active_run_id.is_none();
    assert!(
        suspended,
        "the run is parked inside the compaction, not on the thread"
    );
    let checkpoint = rt.checkpoint();
    let suspended_run = checkpoint.threads[0]
        .active_compaction
        .as_ref()
        .and_then(|c| c.suspended_run.as_ref())
        .expect("the overflow compaction suspends the run");
    assert_eq!(suspended_run.run_id, m4.run_id);
    assert_eq!(suspended_run.overflow_compactions, 0);

    // A Prompt admitted meanwhile queues behind the compaction.
    rt.ingest_command(prompt("p5", &root, "after compaction"))
        .unwrap();
    let out = rt.step(ms(at + 30)).unwrap();
    assert_eq!(
        out.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("p5"),
            thread_id: root.clone(),
        }]
    );
    let leaf_before = view.leaf_id;

    // Crash: the compaction never finishes, so the run and the queued prompt settle.
    let (mut recovered, out) = crash_recover(&rt, &cfg, active_entries(&rt), 9_000);
    let view = recovered.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Errored);
    assert!(matches!(
        view.last_run_outcome,
        Some(RunOutcome::Failed { ref error }) if error.code == "compaction_failed"
    ));
    // No barrier was appended: the summary was never produced.
    assert_eq!(view.leaf_id, leaf_before);
    assert!(out.new_entries.is_empty());
    assert!(out.operations.is_empty());
    assert!(out.state_changed);

    assert!(out.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::CompactionFailed {
                operation_id,
                reason: CompactionReason::Overflow,
                error,
                ..
            } if *operation_id == compact_op.operation_id && error.code == "compaction_failed"
        )
    }));
    let settled: Vec<(
        Option<CommandId>,
        Option<agentkit_runtime_core::RunId>,
        RunOutcome,
    )> = out
        .events
        .iter()
        .filter_map(|ev| match &ev.payload {
            RuntimeEventPayload::RunSettled { outcome, .. } => {
                Some((ev.command_id.clone(), ev.run_id, outcome.clone()))
            }
            _ => None,
        })
        .collect();
    let failed = RunOutcome::Failed {
        error: OperationError::compaction_failed("compaction interrupted during runtime recovery"),
    };
    assert_eq!(
        settled,
        vec![
            (Some(CommandId::new("p4")), Some(m4.run_id), failed.clone()),
            (Some(CommandId::new("p5")), None, failed),
        ]
    );

    // The thread is usable again: a new Prompt starts a fresh run on the untrimmed context.
    recovered
        .ingest_command(prompt("p6", &root, "start over"))
        .unwrap();
    let out = recovered.step(ms(9_010)).unwrap();
    let m6 = run_model_for(&out, &root);
    assert_ne!(m6.run_id, m4.run_id);
    assert_eq!(outline(&m6.messages).last().unwrap().1, "start over");
    assert_eq!(
        outline(&m6.messages).len(),
        3 * 2 + 2,
        "three turns, the interrupted fourth prompt, and the new one: the queued fifth never
        // reached the transcript because recovery settled it before it started"
    );
}

#[test]
fn waiting_approval_without_active_run_is_rejected_by_checkpoint_validate() {
    let cfg = config();
    let mut rt = Runtime::new(cfg.clone(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    let mut cp = rt.checkpoint();
    cp.threads[0].status = ThreadStatus::WaitingApproval;
    cp.threads[0].active_run = None;

    let err = Runtime::recover(
        cfg,
        cp,
        BTreeMap::new(),
        ms(100),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap_err();
    assert!(
        matches!(err, CoreError::CorruptedCheckpoint { ref message } if message.contains("waiting_approval")),
        "expected CorruptedCheckpoint for WaitingApproval without active_run, got {err:?}"
    );
}
