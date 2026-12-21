//! The in-memory `Thread` graph contract (spec §2.3 / §2.4): synchronous `spawn_agent`,
//! forking the active compacted window, compaction window trimming, and immediate close.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CloseThreadCommand, CommandId, CommandOutcome,
    CompactCommand, CompactContextOperation, CompactionSummary, ContentBlock, CoreError, EntryId,
    FollowUpCommand, LogicalTime, MessageRole, ModelResponse, Operation, OperationKind,
    OperationResult, PromptCommand, RecoveryPolicy, RunModelOperation, RunOutcome, RunPhase,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEvent, RuntimeEventPayload,
    SessionId, SpawnMode, SteerCommand, StepOutput, ThreadHeader, ThreadId, ThreadStatus,
    ThreadView, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, WaitOutcomeStatus,
};
use serde_json::{Value, json};

fn ms(value: u64) -> LogicalTime {
    LogicalTime::from_millis(value)
}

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

fn graph_config() -> RuntimeConfig {
    let mut cfg = RuntimeConfig::new(SessionId::new("sess-thread-graph-contract"));
    cfg.enable_collab_tools = true;
    cfg.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    cfg.tools = vec![read_tool_spec()];
    cfg
}

fn tool_call(call_id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(call_id),
        name: name.to_string(),
        arguments,
        extra: BTreeMap::new(),
    }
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

fn text_response(text: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text))
}

fn model_result(op: &RunModelOperation, response: ModelResponse) -> OperationResult {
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

fn run_model_for(out: &StepOutput, thread: &ThreadId) -> RunModelOperation {
    out.operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected a RunModel for {thread}, got {:?}", out.operations))
}

fn run_tool(out: &StepOutput) -> RunToolOperation {
    let [Operation::RunTool(op)] = out.operations.as_slice() else {
        panic!("expected exactly one RunTool, got {:?}", out.operations);
    };
    op.clone()
}

fn prompt(id: &str, thread: &ThreadId, text: &str) -> RuntimeCommand {
    RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(id),
        thread.clone(),
        text,
    ))
}

fn entry_ids(view: &ThreadView) -> Vec<u64> {
    view.transcript.iter().map(|e| e.entry_id.0).collect()
}

/// `(role, first text block)` of each message, skipping blocks that carry no text.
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

/// The `ToolResult` payload the transcript holds for `call_id`.
fn tool_result(transcript: &[TranscriptEntry], call_id: &str) -> (Value, bool) {
    for entry in transcript.iter().rev() {
        if let TranscriptEntryKind::Message { message } = &entry.kind
            && message.role == MessageRole::Tool
            && let ContentBlock::ToolResult {
                call_id: id,
                content,
                is_error,
                ..
            } = &message.content[0]
            && id.as_str() == call_id
        {
            return (content.clone(), *is_error);
        }
    }
    panic!("missing tool_result for call_id `{call_id}`");
}

/// A runtime whose clock advances 10 ms per step and which remembers every entry id each
/// step reported in `new_entries`.
struct Driver {
    rt: Runtime,
    at: u64,
    reported: Vec<(ThreadId, u64)>,
}

impl Driver {
    fn new(cfg: RuntimeConfig) -> Self {
        Self {
            rt: Runtime::new(cfg, ms(0)).unwrap(),
            at: 0,
            reported: Vec::new(),
        }
    }

    fn command(&mut self, cmd: RuntimeCommand) {
        self.rt.ingest_command(cmd).unwrap();
    }

    fn result(&mut self, result: OperationResult) {
        self.rt.ingest_result(result).unwrap();
    }

    fn step(&mut self) -> StepOutput {
        self.at += 10;
        let out = self.rt.step(ms(self.at)).unwrap();
        self.reported.extend(
            out.new_entries
                .iter()
                .map(|d| (d.thread_id.clone(), d.entry.entry_id.0)),
        );
        out
    }

    fn view(&self, thread: &ThreadId) -> ThreadView {
        self.rt.inspect_thread(thread).unwrap()
    }

    fn reported_ids(&self, thread: &ThreadId) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .reported
            .iter()
            .filter(|(tid, _)| tid == thread)
            .map(|(_, id)| *id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

/// Prompt -> final assistant text, repeated `turns` times ("turn" / "reply").
fn settled_runs(d: &mut Driver, thread: &ThreadId, turns: usize) {
    for idx in 1..=turns {
        d.command(prompt(&format!("p{idx}"), thread, "turn"));
        let m = run_model_for(&d.step(), thread);
        d.result(model_result(&m, text_response("reply")));
        let out = d.step();
        assert!(out.operations.is_empty(), "{out:?}");
    }
}

fn start_compaction(d: &mut Driver, thread: &ThreadId, id: &str) -> CompactContextOperation {
    d.command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new(id),
        thread_id: thread.clone(),
    }));
    let out = d.step();
    let [Operation::CompactContext(op)] = out.operations.as_slice() else {
        panic!("expected one CompactContext, got {:?}", out.operations);
    };
    assert_eq!(
        d.view(thread).status,
        ThreadStatus::Compacting,
        "`{id}` must be Admitted"
    );
    assert_eq!(out.command_outcomes.len(), 1);
    op.clone()
}

fn compaction_result(op: &CompactContextOperation, text: &str) -> OperationResult {
    OperationResult::compaction_ok(
        op.runtime_incarnation,
        op.operation_id,
        op.thread_id.clone(),
        op.source_leaf_id,
        op.context_hash.clone(),
        CompactionSummary::from_text(text),
    )
}

#[test]
fn compaction_trims_pre_barrier_entries_and_updates_active_from_entry_id() {
    let mut d = Driver::new(graph_config());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    settled_runs(&mut d, &root, 3);

    // [1 User, 2 Assistant, 3 User, 4 Assistant, 5 User, 6 Assistant]
    assert_eq!(entry_ids(&d.view(&root)), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(d.view(&root).active_from_entry_id, None);
    assert_eq!(d.view(&root).entry_count, 6);

    // `keep_recent_messages` is 2, so turns 1 and 2 are summarized and turn 3 is kept.
    let compact = start_compaction(&mut d, &root, "compact-1");
    assert_eq!(compact.first_kept_entry_id, Some(EntryId(5)));
    assert_eq!(compact.source_leaf_id, EntryId(6));
    assert_eq!(
        outline(&compact.messages)
            .into_iter()
            .map(|(_, text)| text)
            .collect::<Vec<_>>(),
        vec!["turn", "reply", "turn", "reply"]
    );

    d.result(compaction_result(&compact, "summary of turns 1-2"));
    let out = d.step();

    // The barrier is the only entry the step appended.
    let [delta] = out.new_entries.as_slice() else {
        panic!("expected one new entry, got {:?}", out.new_entries);
    };
    assert_eq!(delta.thread_id, root);
    assert_eq!(delta.entry.entry_id, EntryId(7));
    assert_eq!(delta.entry.parent_entry_id, Some(EntryId(6)));
    assert!(matches!(
        &delta.entry.kind,
        TranscriptEntryKind::Compaction {
            source_leaf_id,
            first_kept_entry_id: Some(first_kept),
            ..
        } if *source_leaf_id == EntryId(6) && *first_kept == EntryId(5)
    ));
    assert!(out.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::CompactionCompleted {
            barrier_entry_id,
            first_kept_entry_id: Some(first_kept),
            ..
        } if *barrier_entry_id == EntryId(7) && *first_kept == EntryId(5)
    )));

    // The superseded prefix left memory; the barrier and the kept tail stay.
    let view = d.view(&root);
    assert_eq!(entry_ids(&view), vec![5, 6, 7]);
    assert_eq!(view.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(view.entry_count, 3);
    assert_eq!(view.leaf_id, Some(EntryId(7)));
    assert_eq!(view.status, ThreadStatus::Idle);

    // Trimming does not change what the model sees.
    d.command(prompt("p4", &root, "turn"));
    let m4 = run_model_for(&d.step(), &root);
    assert_eq!(
        outline(&m4.messages),
        vec![
            (MessageRole::User, "summary of turns 1-2".to_string()),
            (MessageRole::User, "turn".to_string()),
            (MessageRole::Assistant, "reply".to_string()),
            (MessageRole::User, "turn".to_string()),
        ]
    );
    d.result(model_result(&m4, text_response("reply")));
    d.step();

    // A second compaction supersedes the first barrier as well.
    let compact2 = start_compaction(&mut d, &root, "compact-2");
    assert_eq!(compact2.first_kept_entry_id, Some(EntryId(8)));
    assert_eq!(
        outline(&compact2.messages)
            .into_iter()
            .map(|(_, text)| text)
            .collect::<Vec<_>>(),
        vec!["summary of turns 1-2", "turn", "reply"]
    );
    d.result(compaction_result(&compact2, "summary of turns 1-3"));
    d.step();
    let view = d.view(&root);
    assert_eq!(entry_ids(&view), vec![8, 9, 10]);
    assert_eq!(view.active_from_entry_id, Some(EntryId(8)));

    // Full history is never lost: the step deltas alone rebuild every entry, once each.
    assert_eq!(d.reported_ids(&root), (1..=10).collect::<Vec<u64>>());

    // The checkpoint carries the window bounds only, never the bodies.
    let checkpoint_json = serde_json::to_string(&d.rt.checkpoint()).unwrap();
    assert!(!checkpoint_json.contains("parent_entry_id"));
    assert!(!checkpoint_json.contains("\"reply\""));
    assert_eq!(
        serde_json::from_str::<agentkit_runtime_core::CoreCheckpoint>(&checkpoint_json)
            .unwrap()
            .threads[0]
            .active_from_entry_id,
        Some(EntryId(8))
    );
}

#[test]
fn compaction_with_nothing_kept_leaves_only_the_barrier_in_memory() {
    // `keep_recent_messages = 0` makes the plan summarize everything: `first_kept_entry_id`
    // is `None`, so the fresh barrier must become the whole active window.
    let mut cfg = graph_config();
    cfg.compaction_policy.keep_recent_messages = 0;
    let mut d = Driver::new(cfg.clone());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    settled_runs(&mut d, &root, 1);
    assert_eq!(entry_ids(&d.view(&root)), vec![1, 2]);

    let compact = start_compaction(&mut d, &root, "compact-all");
    assert_eq!(compact.first_kept_entry_id, None);
    assert_eq!(compact.source_leaf_id, EntryId(2));
    d.result(compaction_result(&compact, "everything so far"));
    d.step();

    // Nothing before the barrier survives in memory.
    let view = d.view(&root);
    assert_eq!(entry_ids(&view), vec![3]);
    assert_eq!(view.active_from_entry_id, Some(EntryId(3)));
    assert_eq!(view.leaf_id, Some(EntryId(3)));
    assert_eq!(view.entry_count, 1);

    // The in-memory window must be exactly what `Runtime::recover` accepts.
    let checkpoint = d.rt.checkpoint();
    let windows = BTreeMap::from([(root.clone(), view.transcript.clone())]);
    let (restored, out) = Runtime::recover(
        cfg,
        checkpoint,
        windows,
        ms(d.at + 10),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("a barrier-only window must recover");
    assert!(out.state_changed);
    assert_eq!(restored.inspect_thread(&root).unwrap().entry_count, 1);

    // A second compaction over that window replaces the barrier instead of growing memory.
    let second = start_compaction(&mut d, &root, "compact-again");
    assert_eq!(second.first_kept_entry_id, None);
    d.result(compaction_result(&second, "everything, condensed"));
    d.step();
    let view = d.view(&root);
    assert_eq!(entry_ids(&view), vec![4]);
    assert_eq!(view.active_from_entry_id, Some(EntryId(4)));
    assert_eq!(view.entry_count, 1);
}

/// A parent whose window was compacted to `[5, 6, barrier 7]` and which then completed one
/// read-only tool group: `[8 User, 9 Assistant(ToolUse c1), 10 Tool(c1)]`. Returns the
/// driver, the parent id, and the parent's `RunModel` that is in flight after the group.
fn compacted_parent_with_tool_group() -> (Driver, ThreadId, RunModelOperation) {
    let mut d = Driver::new(graph_config());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    settled_runs(&mut d, &root, 3);
    let compact = start_compaction(&mut d, &root, "compact-1");
    d.result(compaction_result(&compact, "summary of turns 1-2"));
    d.step();

    d.command(prompt("p4", &root, "turn"));
    let m4 = run_model_for(&d.step(), &root);
    d.result(model_result(
        &m4,
        tool_calls_response(vec![tool_call(
            "c1",
            "read_file",
            json!({"path": "lib.rs"}),
        )]),
    ));
    let tool = run_tool(&d.step());
    d.result(OperationResult::tool_ok(
        tool.runtime_incarnation,
        tool.operation_id,
        root.clone(),
        tool.run_id,
        tool.step_id,
        tool.call_id,
        json!({"text": "pub fn answer() {}"}),
    ));
    let out = d.step();
    let pending = run_model_for(&out, &root);
    assert_eq!(entry_ids(&d.view(&root)), vec![5, 6, 7, 8, 9, 10]);
    (d, root, pending)
}

#[test]
fn fork_copies_active_compacted_window_into_new_entries_with_forked_from() {
    let (mut d, root, m5) = compacted_parent_with_tool_group();
    // The parent's model context: summary, kept turn, the new turn, and the tool group.
    let parent_projection = outline(&m5.messages);
    assert_eq!(parent_projection.len(), 6);
    d.result(model_result(
        &m5,
        tool_calls_response(vec![tool_call(
            "c_fork",
            "spawn_agent",
            json!({"mode": "fork", "task": "continue from here"}),
        )]),
    ));
    // Snapshot before the step: the step first appends the Assistant(ToolUse c_fork) message
    // as entry 11 and then runs the spawn, so the fork must stop at entry 10.
    let window_before_spawn = d.view(&root).transcript;
    assert_eq!(window_before_spawn.last().unwrap().entry_id, EntryId(10));

    let out = d.step();
    assert!(out.state_changed);

    // 1. The child is created in this very step, with its lineage on the header.
    let [header] = out.new_threads.as_slice() else {
        panic!("expected one new thread, got {:?}", out.new_threads);
    };
    let child = header.thread_id.clone();
    assert_eq!(
        *header,
        ThreadHeader {
            thread_id: child.clone(),
            parent_thread_id: Some(root.clone()),
            forked_from: Some((root.clone(), EntryId(10))),
            depth: 1,
            created_at: ms(d.at),
        }
    );

    // 2. The seed is the parent's active compacted window with the original entry ids:
    //    everything in memory, including the barrier, excluding the in-progress assistant
    //    message (entry 11). The child's opening task follows the seed with a fresh id.
    let child_entries: Vec<&TranscriptEntry> = out
        .new_entries
        .iter()
        .filter(|delta| delta.thread_id == child)
        .map(|delta| &delta.entry)
        .collect();
    let (seed, task) = child_entries.split_at(6);
    let expected_seed: Vec<TranscriptEntry> = window_before_spawn.clone();
    let seed_owned: Vec<TranscriptEntry> = seed.iter().map(|e| (*e).clone()).collect();
    assert_eq!(seed_owned, expected_seed);
    assert_eq!(
        seed.iter().map(|e| e.entry_id.0).collect::<Vec<_>>(),
        vec![5, 6, 7, 8, 9, 10]
    );
    assert_eq!(task.len(), 1);
    assert_eq!(task[0].entry_id, EntryId(12));
    assert_eq!(task[0].parent_entry_id, Some(EntryId(10)));
    assert!(matches!(
        &task[0].kind,
        TranscriptEntryKind::Message { message } if message.role == MessageRole::User
    ));
    assert!(
        out.new_entries
            .iter()
            .all(|delta| delta.thread_id == child || delta.thread_id == root)
    );
    // The parent's own deltas in this step are its assistant tool-use message and, after the
    // spawn ran, the paired tool result.
    let parent_step_ids: Vec<u64> = out
        .new_entries
        .iter()
        .filter(|delta| delta.thread_id == root)
        .map(|delta| delta.entry.entry_id.0)
        .collect();
    assert_eq!(parent_step_ids, vec![11, 13]);

    // 3. The child's in-memory state matches what was reported.
    let view = d.view(&child);
    let reported: Vec<TranscriptEntry> = child_entries.into_iter().cloned().collect();
    assert_eq!(view.transcript, reported);
    assert_eq!(view.forked_from, Some((root.clone(), EntryId(10))));
    assert_eq!(view.parent_thread_id, Some(root.clone()));
    assert_eq!(view.depth, 1);
    // The child's seed explicitly retains its window start so recovery can prove the first
    // copied entry is present.
    assert_eq!(view.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(view.leaf_id, Some(EntryId(12)));
    assert_eq!(view.entry_count, 7);
    assert_eq!(view.status, ThreadStatus::Running);
    assert_eq!(d.rt.inspect_graph().threads.len(), 2);

    // 4. `ThreadSpawned` and the tool result describe the same child.
    assert!(out.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::ThreadSpawned {
            parent_thread_id,
            child_thread_id,
            mode: SpawnMode::Fork,
        } if *parent_thread_id == root && *child_thread_id == child
    )));
    let (fork_payload, is_error) = tool_result(&d.view(&root).transcript, "c_fork");
    assert!(!is_error, "{fork_payload:?}");
    assert_eq!(fork_payload["thread_id"], json!(child));
    assert_eq!(fork_payload["parent_thread_id"], json!(root));
    assert_eq!(fork_payload["mode"], json!("fork"));
    assert_eq!(fork_payload["status"], json!("running"));

    // 5. The child's opening task runs on the forked context: the parent's projection plus
    //    the task, without the in-progress assistant message.
    let child_model = run_model_for(&out, &child);
    assert_ne!(child_model.run_id, m5.run_id);
    let mut expected = parent_projection.clone();
    expected.push((MessageRole::User, "continue from here".to_string()));
    assert_eq!(outline(&child_model.messages), expected);
    assert!(child_model.messages.iter().all(|m| {
        !m.content.iter().any(|b| {
            matches!(b,
            ContentBlock::ToolUse { call_id, .. } if call_id.as_str() == "c_fork")
        })
    }));

    // The forked entries are committed under the child's id exactly once.
    assert_eq!(d.reported_ids(&child), vec![5, 6, 7, 8, 9, 10, 12]);
    // ... while entries 11 and 13 (the parent's tool-use message and its paired result)
    // stay on the parent only. The seed entries are the only ids reported under two threads.
    assert_eq!(
        d.reported_ids(&root),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]
    );
}

#[test]
fn commands_targeting_a_just_spawned_child_follow_the_running_and_idle_rules() {
    let mut d = Driver::new(graph_config());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    d.command(prompt("p1", &root, "delegate"));
    let m1 = run_model_for(&d.step(), &root);
    d.result(model_result(
        &m1,
        tool_calls_response(vec![
            tool_call(
                "c_fork",
                "spawn_agent",
                json!({"mode": "fork", "task": "child task"}),
            ),
            tool_call("c_fresh", "spawn_agent", json!({"mode": "fresh"})),
        ]),
    ));
    let out = d.step();
    let headers = out.new_threads.as_slice();
    assert_eq!(headers.len(), 2);
    let running_child = headers[0].thread_id.clone();
    let idle_child = headers[1].thread_id.clone();
    assert!(headers[0].forked_from.is_some());
    assert_eq!(headers[1].forked_from, None);

    // The spawn result tells the model exactly what was created.
    let (running_payload, _) = tool_result(&d.view(&root).transcript, "c_fork");
    let (idle_payload, _) = tool_result(&d.view(&root).transcript, "c_fresh");
    assert_eq!(
        running_payload,
        json!({
            "thread_id": running_child,
            "parent_thread_id": "root",
            "mode": "fork",
            "status": "running",
            "run_id": run_model_for(&out, &running_child).run_id.0,
        })
    );
    assert_eq!(
        idle_payload,
        json!({
            "thread_id": idle_child,
            "parent_thread_id": "root",
            "mode": "fresh",
            "status": "idle",
            "run_id": null,
        })
    );
    assert_eq!(d.view(&idle_child).status, ThreadStatus::Idle);
    assert!(
        out.operations
            .iter()
            .all(|op| !matches!(op, Operation::RunModel(op) if op.thread_id == idle_child))
    );

    // A child that is already running its opening task takes mid-run input, not a new Prompt.
    let err =
        d.rt.ingest_command(prompt("p-child", &running_child, "second prompt"))
            .unwrap_err();
    assert_eq!(
        err,
        CoreError::ThreadBusy {
            thread_id: running_child.clone(),
            status: ThreadStatus::Running,
        }
    );
    d.command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-child"),
        running_child.clone(),
        d.rt.control_target(&running_child)
            .expect("active run target"),
        "and be quick",
    )));
    d.command(RuntimeCommand::FollowUp(FollowUpCommand::text(
        CommandId::new("fu-child"),
        running_child.clone(),
        d.rt.control_target(&running_child)
            .expect("active run target"),
        "then report back",
    )));
    let out = d.step();
    assert_eq!(
        out.command_outcomes,
        vec![
            CommandOutcome::Admitted {
                command_id: CommandId::new("steer-child"),
                thread_id: running_child.clone(),
            },
            CommandOutcome::Admitted {
                command_id: CommandId::new("fu-child"),
                thread_id: running_child.clone(),
            },
        ]
    );
    assert!(out.events.iter().any(|ev| {
        matches!(ev.payload, RuntimeEventPayload::SteerQueued) && ev.thread_id == running_child
    }));
    assert!(out.events.iter().any(|ev| {
        matches!(ev.payload, RuntimeEventPayload::FollowUpQueued) && ev.thread_id == running_child
    }));

    // A child spawned without a task is Idle and accepts its first Prompt.
    d.command(prompt("p-idle", &idle_child, "start now"));
    let out = d.step();
    assert_eq!(
        out.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("p-idle"),
            thread_id: idle_child.clone(),
        }]
    );
    let idle_model = run_model_for(&out, &idle_child);
    assert_eq!(
        outline(&idle_model.messages),
        vec![(MessageRole::User, "start now".to_string())]
    );
    assert_eq!(d.view(&idle_child).status, ThreadStatus::Running);
}

#[test]
fn close_thread_closes_parent_and_children_immediately_without_closing_state() {
    let mut d = Driver::new(graph_config());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    // root -> child -> grandchild, each busy with its own in-flight RunModel.
    d.command(prompt("p-root", &root, "delegate"));
    let m_root = run_model_for(&d.step(), &root);
    d.result(model_result(
        &m_root,
        tool_calls_response(vec![tool_call(
            "c_child",
            "spawn_agent",
            json!({"mode": "fresh", "task": "child task"}),
        )]),
    ));
    let out = d.step();
    let child = out.new_threads[0].thread_id.clone();
    let m_child = run_model_for(&out, &child);
    let m_root_next = run_model_for(&out, &root);
    d.result(model_result(
        &m_child,
        tool_calls_response(vec![tool_call(
            "c_grandchild",
            "spawn_agent",
            json!({"mode": "fresh", "task": "grandchild task"}),
        )]),
    ));
    let out = d.step();
    let grandchild = out.new_threads[0].thread_id.clone();
    let m_grandchild = run_model_for(&out, &grandchild);
    let m_child_next = run_model_for(&out, &child);
    let runs = [m_root_next.run_id, m_child_next.run_id, m_grandchild.run_id];
    assert_eq!(
        runs.iter().collect::<std::collections::BTreeSet<_>>().len(),
        3,
        "three distinct runs are in flight: {runs:?}"
    );
    assert_eq!(
        d.rt.inspect_graph().active_main_runs + d.rt.inspect_graph().active_sub_runs,
        3
    );

    d.command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-root"),
        thread_id: root.clone(),
    }));
    let out = d.step();

    // One step, one outcome, three threads closed parent before child.
    assert!(out.state_changed);
    assert_eq!(
        out.command_outcomes,
        vec![CommandOutcome::Admitted {
            command_id: CommandId::new("close-root"),
            thread_id: root.clone(),
        }]
    );
    let closed_order: Vec<ThreadId> = out
        .events
        .iter()
        .filter(|ev| matches!(ev.payload, RuntimeEventPayload::ThreadClosed))
        .map(|ev| ev.thread_id.clone())
        .collect();
    assert_eq!(
        closed_order,
        vec![root.clone(), child.clone(), grandchild.clone()]
    );
    for tid in [&root, &child, &grandchild] {
        let view = d.view(tid);
        assert_eq!(view.status, ThreadStatus::Closed, "{tid}");
        assert_eq!(view.active_run_id, None);
        assert!(matches!(
            view.last_run_outcome,
            Some(RunOutcome::Aborted {
                reason: Some(ref reason),
                ..
            }) if reason == "thread closed"
        ));
    }

    // Every in-flight RunModel is cancelled, and nothing else was dispatched.
    let mut cancelled: Vec<u64> = out
        .operations
        .iter()
        .map(|op| match op {
            Operation::Cancel(cancel) => {
                assert_eq!(cancel.target_operation_kind, OperationKind::RunModel);
                cancel.target_operation_id.0
            }
            other => panic!("close must not dispatch {other:?}"),
        })
        .collect();
    cancelled.sort_unstable();
    let mut expected = vec![
        m_root_next.operation_id.0,
        m_child_next.operation_id.0,
        m_grandchild.operation_id.0,
    ];
    expected.sort_unstable();
    assert_eq!(cancelled, expected);

    // Each run settled Aborted before its thread was announced closed.
    let settled: Vec<ThreadId> = out
        .events
        .iter()
        .filter(|ev| {
            matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Aborted { .. },
                    ..
                }
            )
        })
        .map(|ev| ev.thread_id.clone())
        .collect();
    assert_eq!(
        settled,
        vec![root.clone(), child.clone(), grandchild.clone()]
    );
    let positions: Vec<usize> = out
        .events
        .iter()
        .enumerate()
        .filter(|(_, ev)| ev.thread_id == child)
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(positions.len(), 2, "child: RunSettled then ThreadClosed");

    // No slots are held or queued any more.
    let graph = d.rt.inspect_graph();
    assert_eq!(graph.active_main_runs, 0);
    assert_eq!(graph.active_sub_runs, 0);
    assert_eq!(graph.threads.len(), 3);
    let checkpoint = d.rt.checkpoint();
    assert!(checkpoint.main_slot_queue.is_empty());
    assert!(checkpoint.sub_slot_queue.is_empty());

    // There is no intermediate closing state in the wire format at all.
    for live in [
        "idle",
        "running",
        "waiting_approval",
        "waiting_agents",
        "waiting_input",
        "compacting",
        "closed",
        "errored",
    ] {
        assert!(
            serde_json::from_value::<ThreadStatus>(json!(live)).is_ok(),
            "{live}"
        );
    }
    for gone in [
        "pending_create",
        "loading",
        "closing",
        "orphan_cleanup_pending",
    ] {
        assert!(
            serde_json::from_value::<ThreadStatus>(json!(gone)).is_err(),
            "`{gone}` must not exist"
        );
    }
    for phase in [
        "await_model",
        "await_authorize",
        "await_tools",
        "awaiting_slot",
        "retry_wait",
    ] {
        assert!(
            serde_json::from_value::<RunPhase>(json!(phase)).is_ok(),
            "{phase}"
        );
    }
    assert!(serde_json::from_value::<RunPhase>(json!("awaiting_wal")).is_err());

    // Closed threads stay in the graph: their ids are never reused and they admit nothing.
    assert_eq!(
        d.rt.attach_thread(AttachThreadSpec::new(child.clone()))
            .unwrap_err()
            .code(),
        "duplicate_thread_id"
    );
    for tid in [&root, &child, &grandchild] {
        assert_eq!(
            d.rt.ingest_command(prompt("p-late", tid, "no"))
                .unwrap_err(),
            CoreError::ThreadClosed {
                thread_id: tid.clone(),
                status: ThreadStatus::Closed,
            }
        );
    }
    assert_eq!(
        d.rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
            command_id: CommandId::new("close-again"),
            thread_id: root.clone(),
        }))
        .unwrap_err()
        .code(),
        "thread_closed"
    );

    // Nothing is left to do: the following tick is a pure no-op.
    assert_eq!(d.step(), StepOutput::default());
}

#[test]
fn same_batch_close_agent_then_wait_agents_completes_in_the_same_step() {
    let mut d = Driver::new(graph_config());
    let root = ThreadId::new("root");
    d.rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    d.command(prompt("p1", &root, "delegate"));
    let m1 = run_model_for(&d.step(), &root);
    d.result(model_result(
        &m1,
        tool_calls_response(vec![tool_call(
            "c_spawn",
            "spawn_agent",
            json!({"mode": "fresh"}),
        )]),
    ));
    let out = d.step();
    let child = out.new_threads[0].thread_id.clone();
    let m2 = run_model_for(&out, &root);

    // One batch: close the child, then wait for it. Closing is immediate, so the wait is
    // already satisfied when it executes.
    d.result(model_result(
        &m2,
        tool_calls_response(vec![
            tool_call("c_close", "close_agent", json!({"thread_id": child})),
            tool_call(
                "c_wait",
                "wait_agents",
                json!({"targets": [child], "mode": "all"}),
            ),
        ]),
    ));
    let out = d.step();

    assert_eq!(d.view(&child).status, ThreadStatus::Closed);
    assert!(out.events.iter().any(|ev| {
        ev.thread_id == child && matches!(ev.payload, RuntimeEventPayload::ThreadClosed)
    }));
    assert!(out.events.iter().any(|ev| {
        matches!(
            &ev.payload,
            RuntimeEventPayload::WaitCompleted {
                call_id: Some(call_id),
                result,
            } if call_id.as_str() == "c_wait"
                && result.status == WaitOutcomeStatus::Completed
                && result.completed_targets == vec![child.clone()]
                && result.snapshots.len() == 1
                && result.snapshots[0].status == ThreadStatus::Closed
                && result.snapshots[0].ready
        )
    }));

    let (close_payload, close_err) = tool_result(&d.view(&root).transcript, "c_close");
    let (wait_payload, wait_err) = tool_result(&d.view(&root).transcript, "c_wait");
    assert!(!close_err, "{close_payload:?}");
    assert!(!wait_err, "{wait_payload:?}");
    assert_eq!(close_payload["thread_id"], json!(child));
    assert_eq!(close_payload["affected_thread_ids"], json!([child]));

    // The parent never entered WaitingAgents: it went straight back to the model.
    assert_eq!(d.view(&root).status, ThreadStatus::Running);
    assert_eq!(d.view(&root).run_phase, Some(RunPhase::AwaitModel));
    assert!(
        out.operations
            .iter()
            .any(|op| matches!(op, Operation::RunModel(op) if op.thread_id == root))
    );
    assert!(
        !out.events
            .iter()
            .any(|ev| { matches!(ev.payload, RuntimeEventPayload::WaitStarted { .. }) })
    );

    // Finishing the parent run leaves it settled, with the child still closed.
    let m3 = run_model_for(&out, &root);
    d.result(model_result(&m3, text_response("child closed")));
    d.step();
    assert_eq!(d.view(&root).status, ThreadStatus::Idle);
    assert_eq!(d.rt.inspect_graph().threads.len(), 2);
    assert!(matches!(
        &d.step(),
        StepOutput {
            state_changed: false,
            ..
        }
    ));
}

#[test]
fn events_carry_the_thread_of_the_spawned_child_not_only_the_parent() {
    // `RuntimeEvent::thread_id` names the thread the fact is about: a spawn is reported on
    // the child, and the parent only learns through its tool result.
    let (mut d, _root, m5) = compacted_parent_with_tool_group();
    d.result(model_result(
        &m5,
        tool_calls_response(vec![tool_call(
            "c_fork",
            "spawn_agent",
            json!({"mode": "fork", "task": "continue"}),
        )]),
    ));
    let out = d.step();
    let spawned: Vec<&RuntimeEvent> = out
        .events
        .iter()
        .filter(|ev| matches!(ev.payload, RuntimeEventPayload::ThreadSpawned { .. }))
        .collect();
    assert_eq!(spawned.len(), 1);
    assert_eq!(
        spawned[0].durability,
        agentkit_runtime_core::DurabilityClass::Durable
    );
    let child = out.new_threads[0].thread_id.clone();
    assert_eq!(spawned[0].thread_id, child);
    // Correlated with the parent prompt that started the run, never with a child command.
    assert_eq!(spawned[0].command_id, Some(CommandId::new("p4")));
    assert!(out.command_outcomes.is_empty());
}

#[test]
fn compaction_then_fork_round_trips_through_recover() {
    let (mut d, root, m5) = compacted_parent_with_tool_group();
    d.result(model_result(
        &m5,
        tool_calls_response(vec![tool_call(
            "c_fork",
            "spawn_agent",
            json!({"mode": "fork", "task": "continue from compacted seed"}),
        )]),
    ));
    let out = d.step();
    let child = out.new_threads[0].thread_id.clone();

    // Parent has compacted window starting at EntryId(5); forked child holds the copied seed
    // and explicitly retains the same window start.
    let cp = d.rt.checkpoint();
    let root_cp = cp.threads.iter().find(|t| t.thread_id == root).unwrap();
    let child_cp = cp.threads.iter().find(|t| t.thread_id == child).unwrap();
    assert_eq!(root_cp.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(child_cp.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(child_cp.forked_from, Some((root.clone(), EntryId(10))));

    // Simulate a SessionStore supplying each thread's inclusive active window.
    let mut windows = std::collections::BTreeMap::new();
    windows.insert(root.clone(), d.view(&root).transcript);
    windows.insert(child.clone(), d.view(&child).transcript);

    let recover_at = ms(d.at + 500);
    let (mut recovered, rec_out) = Runtime::recover(
        graph_config(),
        cp,
        windows,
        recover_at,
        agentkit_runtime_core::RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("compacted parent + forked child must round-trip cleanly through recover");
    assert!(rec_out.state_changed);

    // Both in-flight runs settle to Errored without replay; lineage and windows survive intact.
    let rec_root = recovered.inspect_thread(&root).unwrap();
    let rec_child = recovered.inspect_thread(&child).unwrap();
    assert_eq!(rec_root.status, ThreadStatus::Errored);
    assert_eq!(rec_child.status, ThreadStatus::Errored);
    assert_eq!(rec_child.forked_from, Some((root.clone(), EntryId(10))));
    assert_eq!(rec_child.active_from_entry_id, Some(EntryId(5)));
    assert_eq!(entry_ids(&rec_child), vec![5, 6, 7, 8, 9, 10, 12]);

    // The recovered forked child can accept a new Prompt on top of its compacted seed.
    recovered
        .ingest_command(prompt("p-child-after-recover", &child, "resume work"))
        .unwrap();
    let next_out = recovered.step(ms(d.at + 510)).unwrap();
    let m_child = run_model_for(&next_out, &child);
    let projected = outline(&m_child.messages);
    assert!(
        projected
            .iter()
            .any(|(_, text)| text.contains("summary of turns 1-2")),
        "recovered forked child must retain the compacted summary in model projection: {projected:?}"
    );
    assert_eq!(projected.last().unwrap().1, "resume work");
}
