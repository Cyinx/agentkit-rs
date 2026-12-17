//! `ContentBlock::Thinking` through the loop's external interface (ADR-0005).
//!
//! The loop carries a thinking block and never reads one. It reaches the transcript exactly as
//! the model result brought it, the next model call is offered it as it was recorded, it
//! survives a checkpoint and a recover, a Fork's seed copies it, and it is never the text of a
//! message.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, CanonicalMessage, CommandId, ContentBlock, EntryId, LogicalTime, MessageRole,
    ModelResponse, Operation, OperationResult, PromptCommand, RecoveryPolicy, RunModelOperation,
    RunOutcome, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload, SessionId, SpawnMode,
    StepOutput, ThreadId, ThreadStatus, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind, WaitCommand, WaitMode,
};
use serde_json::{Value, json};

const THINKING: &str = "Weigh the options first.";

fn signed_signature() -> BTreeMap<String, Value> {
    BTreeMap::from([("signature".to_string(), json!("sig_opaque_1"))])
}

/// The block a provider adapter hands the loop for a model's reasoning.
fn thinking_block() -> ContentBlock {
    ContentBlock::Thinking {
        thinking: THINKING.to_string(),
        extra: signed_signature(),
    }
}

fn assistant(content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        role: MessageRole::Assistant,
        content,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

/// A model answer that thinks before it speaks.
fn thinking_then_text(text: &str) -> ModelResponse {
    ModelResponse::from_message(assistant(vec![thinking_block(), ContentBlock::text(text)]))
}

/// A model answer that only thinks.
fn thinking_only() -> ModelResponse {
    ModelResponse::from_message(assistant(vec![thinking_block()]))
}

/// A model answer that thinks, then calls the tools.
fn thinking_then_tool_calls(calls: Vec<ToolCall>) -> ModelResponse {
    let content = std::iter::once(thinking_block())
        .chain(calls.iter().map(|call| ContentBlock::ToolUse {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            extra: BTreeMap::new(),
        }))
        .collect();
    ModelResponse {
        message: assistant(content),
        tool_calls: calls,
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn read_call(call_id: &str) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(call_id),
        name: "read_file".to_string(),
        arguments: json!({"path": "lib.rs"}),
        extra: BTreeMap::new(),
    }
}

fn prompt(runtime: &mut Runtime, command: &str, thread: &ThreadId, text: &str) {
    runtime
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(command),
            thread.clone(),
            text,
        )))
        .unwrap();
}

fn run_model(step: &StepOutput, thread: &ThreadId) -> RunModelOperation {
    step.operations
        .iter()
        .find_map(|operation| match operation {
            Operation::RunModel(op) if &op.thread_id == thread => Some(op.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected a RunModel operation for {thread}"))
}

fn answer(runtime: &mut Runtime, operation: &RunModelOperation, response: ModelResponse) {
    runtime
        .ingest_result(OperationResult::model_ok(
            operation.runtime_incarnation,
            operation.operation_id,
            operation.thread_id.clone(),
            operation.run_id,
            operation.step_id,
            operation.attempt,
            true,
            response,
        ))
        .expect("ingest model result");
}

/// The content of the assistant message recorded as `entry_id`.
fn assistant_content(transcript: &[TranscriptEntry], entry_id: EntryId) -> Vec<ContentBlock> {
    transcript
        .iter()
        .find(|entry| entry.entry_id == entry_id)
        .and_then(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } if message.role == MessageRole::Assistant => {
                Some(message.content.clone())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("entry {entry_id:?} is not an assistant message"))
}

#[test]
fn thinking_reaches_the_transcript_verbatim_and_is_offered_to_the_next_model_call_as_recorded() {
    let config = RuntimeConfig::new(SessionId::new("sess-thinking"));
    let mut runtime = Runtime::new(config, LogicalTime::from_millis(100)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    prompt(&mut runtime, "p1", &root, "what next");
    let s1 = runtime.step(LogicalTime::from_millis(100)).unwrap();
    let m1 = run_model(&s1, &root);
    answer(&mut runtime, &m1, thinking_then_text("do this"));

    let s2 = runtime.step(LogicalTime::from_millis(120)).unwrap();
    // The entry the Host is told to commit carries the block as it came, the signature included.
    let recorded = s2
        .new_entries
        .iter()
        .find(|delta| delta.thread_id == root && delta.entry.entry_id == EntryId(2))
        .expect("the assistant entry is in the step's delta");
    assert_eq!(
        assistant_content(std::slice::from_ref(&recorded.entry), EntryId(2)),
        vec![thinking_block(), ContentBlock::text("do this")]
    );
    assert_eq!(
        assistant_content(
            &runtime.inspect_thread(&root).unwrap().transcript,
            EntryId(2)
        ),
        vec![thinking_block(), ContentBlock::text("do this")]
    );
    assert!(s2.events.iter().any(|event| matches!(
        event.payload,
        RuntimeEventPayload::MessageAppended {
            entry_id: EntryId(2),
            role: MessageRole::Assistant
        }
    )));
    assert!(s2.events.iter().any(|event| matches!(
        event.payload,
        RuntimeEventPayload::RunSettled {
            outcome: RunOutcome::Settled {
                final_entry_id: Some(EntryId(2))
            },
            ..
        }
    )));

    // The next model call is offered the earlier reasoning exactly as it was recorded: whether
    // a provider takes it back is decided outside the loop.
    prompt(&mut runtime, "p2", &root, "and now");
    let s3 = runtime.step(LogicalTime::from_millis(140)).unwrap();
    let m2 = run_model(&s3, &root);
    let offered = m2.messages[1].clone();
    assert_eq!(offered.role, MessageRole::Assistant);
    assert_eq!(
        offered.content,
        vec![thinking_block(), ContentBlock::text("do this")]
    );
}

#[test]
fn thinking_survives_a_checkpoint_and_a_recover() {
    let config = RuntimeConfig::new(SessionId::new("sess-thinking-recover"));
    let mut runtime = Runtime::new(config.clone(), LogicalTime::from_millis(100)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    prompt(&mut runtime, "p1", &root, "what next");
    let s1 = runtime.step(LogicalTime::from_millis(100)).unwrap();
    let m1 = run_model(&s1, &root);
    answer(&mut runtime, &m1, thinking_then_text("do this"));
    runtime.step(LogicalTime::from_millis(120)).unwrap();

    let recorded = runtime.inspect_thread(&root).unwrap().transcript;
    let mut windows = BTreeMap::new();
    windows.insert(root.clone(), recorded.clone());
    let (mut recovered, recovered_step) = Runtime::recover(
        config,
        runtime.checkpoint(),
        windows,
        LogicalTime::from_millis(130),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover");
    assert!(recovered_step.state_changed);
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().transcript,
        recorded,
        "a recovered transcript is the one that was recorded"
    );

    // The recovered loop hands the block on unchanged too.
    prompt(&mut recovered, "p2", &root, "and now");
    let s3 = recovered.step(LogicalTime::from_millis(140)).unwrap();
    let m2 = run_model(&s3, &root);
    assert_eq!(
        m2.messages[1].content,
        vec![thinking_block(), ContentBlock::text("do this")]
    );
}

fn collab_config() -> RuntimeConfig {
    let mut config = RuntimeConfig::new(SessionId::new("sess-thinking-collab"));
    config.enable_collab_tools = true;
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    config
}

#[test]
fn a_fork_seed_carries_the_parents_thinking_blocks() {
    let mut runtime = Runtime::new(collab_config(), LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    // A complete assistant-tool group whose answer thinks first: it is inside the safe prefix.
    prompt(&mut runtime, "p1", &root, "read, then fork");
    let s1 = runtime.step(LogicalTime::from_millis(10)).unwrap();
    let m1 = run_model(&s1, &root);
    answer(
        &mut runtime,
        &m1,
        thinking_then_tool_calls(vec![read_call("c_read")]),
    );
    let s2 = runtime.step(LogicalTime::from_millis(20)).unwrap();
    let read = match &s2.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool, got {other:?}"),
    };
    runtime
        .ingest_result(OperationResult::tool_ok(
            read.runtime_incarnation,
            read.operation_id,
            root.clone(),
            read.run_id,
            read.step_id,
            read.call_id,
            json!({"text": "pub fn ok() {}"}),
        ))
        .unwrap();
    let s3 = runtime.step(LogicalTime::from_millis(30)).unwrap();
    let m2 = run_model(&s3, &root);
    answer(
        &mut runtime,
        &m2,
        thinking_then_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c_fork"),
            name: "spawn_agent".to_string(),
            arguments: json!({"mode": "fork", "task": "continue from fork"}),
            extra: BTreeMap::new(),
        }]),
    );

    // The answer that calls `spawn_agent` is still in progress, so the seed ends before it:
    // the child starts from the complete group, thinking and all.
    let s4 = runtime.step(LogicalTime::from_millis(40)).unwrap();
    let child = s4
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::ThreadSpawned {
                child_thread_id,
                mode: SpawnMode::Fork,
                ..
            } => Some(child_thread_id.clone()),
            _ => None,
        })
        .expect("the Fork child is created inside the step");
    let seed = runtime.inspect_thread(&child).unwrap().transcript;
    assert_eq!(
        seed.len(),
        4,
        "three seed entries and the child's opening task"
    );
    let content = assistant_content(&seed, EntryId(2));
    assert_eq!(content.len(), 2);
    assert_eq!(content[0], thinking_block());
    let ContentBlock::ToolUse {
        call_id,
        name,
        arguments,
        extra,
    } = &content[1]
    else {
        panic!("expected ToolUse, got {:?}", content[1]);
    };
    assert_eq!(call_id, &ToolCallId::new("c_read"));
    assert_eq!(name, "read_file");
    assert_eq!(arguments, &json!({"path": "lib.rs"}));
    assert_eq!(
        extra.get("call_ref"),
        Some(&json!({
            "session_id": "sess-thinking-collab",
            "thread_id": "root",
            "run_id": "1",
            "step_id": "1",
            "call_index": "0",
        })),
        "the fork seed preserves the source call reference"
    );
    let mut original_extra = extra.clone();
    original_extra.remove("call_ref");
    assert!(
        original_extra.is_empty(),
        "the parent tool block's original attributes stay intact: {original_extra:?}"
    );
}

#[test]
fn thinking_is_not_the_text_of_a_message() {
    let mut runtime = Runtime::new(collab_config(), LogicalTime::from_millis(0)).unwrap();
    let root = ThreadId::new("root");
    let speaks = ThreadId::new("root/child-speaks");
    let only_thinks = ThreadId::new("root/child-thinks");
    runtime
        .attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    for thread in [&speaks, &only_thinks] {
        let mut spec = AttachThreadSpec::new(thread.clone());
        spec.parent_thread_id = Some(root.clone());
        runtime.attach_thread(spec).unwrap();
    }

    prompt(&mut runtime, "pa", &speaks, "run");
    prompt(&mut runtime, "pb", &only_thinks, "run");
    let s1 = runtime.step(LogicalTime::from_millis(10)).unwrap();
    let ma = run_model(&s1, &speaks);
    let mb = run_model(&s1, &only_thinks);

    runtime
        .ingest_command(RuntimeCommand::Wait(WaitCommand {
            command_id: CommandId::new("w"),
            thread_id: root.clone(),
            targets: vec![speaks.clone(), only_thinks.clone()],
            mode: WaitMode::All,
            timeout_ms: None,
        }))
        .unwrap();
    runtime.step(LogicalTime::from_millis(15)).unwrap();

    answer(&mut runtime, &ma, thinking_then_text("speaks done"));
    // An answer that only thinks is an answer: its Run settles, and it has nothing to report.
    answer(&mut runtime, &mb, thinking_only());
    let s2 = runtime.step(LogicalTime::from_millis(20)).unwrap();

    let snapshots = s2
        .events
        .iter()
        .find_map(|event| match &event.payload {
            RuntimeEventPayload::WaitCompleted { result, .. } => Some(result.snapshots.clone()),
            _ => None,
        })
        .expect("the wait wakes once both children settle");
    assert_eq!(snapshots[0].thread_id, speaks);
    assert_eq!(snapshots[0].final_text.as_deref(), Some("speaks done"));
    assert_eq!(snapshots[1].thread_id, only_thinks);
    assert_eq!(
        snapshots[1].final_text, None,
        "a child that only thought has no text to report"
    );
    let settled = runtime.inspect_thread(&only_thinks).unwrap();
    assert_eq!(settled.status, ThreadStatus::Idle);
    assert_eq!(settled.entry_count, 2);
    // What settled the Run is the thinking itself: nothing else was recorded for the answer.
    assert_eq!(
        assistant_content(
            &settled.transcript,
            settled.leaf_id.expect("the thread is settled")
        ),
        vec![thinking_block()]
    );
}
