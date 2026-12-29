//! Read-only thread context estimate: same projection and estimator as Stage 5b dispatch,
//! with no state mutation, identity allocation, events, or checkpoint changes.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, BLOB_REF_ESTIMATED_TOKENS, BlobRef, CanonicalMessage, CommandId,
    CompactionReason, ContentBlock, EntryId, LogicalTime, MessageRole, ModelResponse, Operation,
    OperationResult, PromptCommand, RunModelOperation, Runtime, RuntimeCommand, RuntimeConfig,
    SessionId, SystemPrompt, ThreadId, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind, estimate_input_tokens,
};
use serde_json::json;

const MESSAGE_OVERHEAD_TOKENS: u64 = 8;

fn ms(v: u64) -> LogicalTime {
    LogicalTime::from_millis(v)
}

fn tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn context_config() -> RuntimeConfig {
    let mut config = RuntimeConfig::new(SessionId::new("sess-context-estimate"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![tool_spec("apply_patch"), tool_spec("lookup")];
    config.default_system_prompt = Some(SystemPrompt::new("You are a careful coding agent."));
    config
}

fn find_run_model(ops: &[Operation], tid: &ThreadId) -> Option<RunModelOperation> {
    ops.iter().find_map(|op| match op {
        Operation::RunModel(model) if &model.thread_id == tid => Some(model.clone()),
        _ => None,
    })
}

fn user_entry(id: u64, parent: Option<u64>, text: &str) -> TranscriptEntry {
    TranscriptEntry {
        entry_id: EntryId(id),
        parent_entry_id: parent.map(EntryId),
        logical_time: ms(0),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage::text(MessageRole::User, text),
        },
    }
}

fn ingest_model_ok(
    rt: &mut Runtime,
    tid: &ThreadId,
    model: &RunModelOperation,
    response: ModelResponse,
) {
    rt.ingest_result(OperationResult::model_ok(
        model.runtime_incarnation,
        model.operation_id,
        tid.clone(),
        model.run_id,
        model.step_id,
        model.attempt,
        false,
        response,
    ))
    .expect("model_ok");
}

fn tool_call_response(call_id: &str, name: &str, arguments: serde_json::Value) -> ModelResponse {
    let call = ToolCall {
        call_id: ToolCallId::new(call_id),
        name: name.to_string(),
        arguments,
        extra: BTreeMap::new(),
    };
    let message = CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![ContentBlock::ToolUse {
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            extra: BTreeMap::new(),
        }],
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    };
    ModelResponse::from_message(message)
}

#[test]
fn context_estimate_matches_dispatched_request_after_messages_and_tool_results() {
    let mut rt = Runtime::new(context_config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    // Before any message: deterministic, nonzero (system prompt + tools), and read-only.
    let missing = ThreadId::new("missing");
    assert_eq!(rt.context_estimate_tokens(&missing), None);
    let checkpoint_before = rt.checkpoint_v3();
    let graph_before = rt.inspect_graph();
    let empty = rt.context_estimate_tokens(&root).expect("attached thread");
    assert!(empty > 0);
    assert_eq!(rt.context_estimate_tokens(&root), Some(empty));
    assert_eq!(rt.checkpoint_v3(), checkpoint_before);
    assert_eq!(rt.inspect_graph(), graph_before);

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "hello context",
    )))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let m1 = find_run_model(&s1.operations, &root).expect("first RunModel");
    assert_eq!(m1.tools.len(), 2);
    assert_eq!(
        rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&m1)),
        "read-only estimate must equal the Stage 5b request estimate"
    );
    assert!(estimate_input_tokens(&m1) > empty);

    // Assistant tool call -> tool result -> next RunModel must track the inflated transcript.
    ingest_model_ok(
        &mut rt,
        &root,
        &m1,
        tool_call_response("call-1", "apply_patch", json!({"path": "a.rs"})),
    );
    let s_tools = rt.step(ms(20)).unwrap();
    let tool_op = s_tools
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunTool(tool) => Some(tool.clone()),
            _ => None,
        })
        .expect("RunTool operation");
    rt.ingest_result(OperationResult::tool_ok(
        tool_op.runtime_incarnation,
        tool_op.operation_id,
        root.clone(),
        tool_op.run_id,
        tool_op.step_id,
        tool_op.call_id,
        json!({"output": "patched successfully"}),
    ))
    .unwrap();
    let s2 = rt.step(ms(30)).unwrap();
    let m2 = find_run_model(&s2.operations, &root).expect("second RunModel");
    assert_eq!(
        rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&m2))
    );
    assert!(estimate_input_tokens(&m2) > estimate_input_tokens(&m1));
}

#[test]
fn context_estimate_uses_effective_collab_tools_like_dispatch() {
    let mut config = context_config();
    config.enable_collab_tools = true;
    let mut rt = Runtime::new(config, ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-collab"),
        root.clone(),
        "go",
    )))
    .unwrap();
    let step = rt.step(ms(10)).unwrap();
    let model = find_run_model(&step.operations, &root).expect("RunModel");
    assert_eq!(
        model.tools.len(),
        5,
        "2 user tools + 3 built-in collab tools"
    );
    assert_eq!(
        rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&model))
    );
}

fn blob_estimate(byte_size: u64) -> (u64, RunModelOperation) {
    let mut rt = Runtime::new(context_config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    let mut spec = AttachThreadSpec::new(root.clone());
    spec.initial_entries = vec![TranscriptEntry {
        entry_id: EntryId(1),
        parent_entry_id: None,
        logical_time: ms(0),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage {
                role: MessageRole::User,
                content: vec![ContentBlock::BlobRef {
                    blob: BlobRef {
                        id: "blob-1".to_string(),
                        media_type: "image/png".to_string(),
                        byte_size,
                        sha256: "a".repeat(64),
                    },
                    extra: BTreeMap::new(),
                }],
                provider_metadata: BTreeMap::new(),
                extra: BTreeMap::new(),
            },
        },
    }];
    rt.attach_thread(spec).unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-blob"),
        root.clone(),
        "describe this image",
    )))
    .unwrap();
    let step = rt.step(ms(10)).unwrap();
    let model = find_run_model(&step.operations, &root).expect("RunModel");
    let estimate = rt
        .context_estimate_tokens(&root)
        .expect("attached thread estimate");
    assert_eq!(estimate, estimate_input_tokens(&model));
    (estimate, model)
}

#[test]
fn context_estimate_counts_blob_ref_as_fixed_constant_without_byte_size() {
    let (small, _) = blob_estimate(100);
    let (huge, _) = blob_estimate(50_000_000);
    assert_eq!(small, huge);

    // Compare against the same request without the extra image message.
    let mut rt = Runtime::new(context_config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-plain"),
        root.clone(),
        "describe this image",
    )))
    .unwrap();
    let step = rt.step(ms(10)).unwrap();
    let plain_model = find_run_model(&step.operations, &root).expect("RunModel");
    let plain = estimate_input_tokens(&plain_model);
    assert_eq!(
        small,
        plain + MESSAGE_OVERHEAD_TOKENS + BLOB_REF_ESTIMATED_TOKENS,
        "an extra BlobRef message adds only message overhead + fixed 1,024 placeholder"
    );
}

#[test]
fn context_estimate_honors_compaction_barrier_projection() {
    let mut rt = Runtime::new(context_config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    let old_text = "old context that must not reach the next model call";
    let mut spec = AttachThreadSpec::new(root.clone());
    spec.initial_entries = vec![
        user_entry(1, None, old_text),
        TranscriptEntry {
            entry_id: EntryId(2),
            parent_entry_id: Some(EntryId(1)),
            logical_time: ms(0),
            run_id: None,
            step_id: None,
            kind: TranscriptEntryKind::Compaction {
                source_leaf_id: EntryId(1),
                context_hash: "test-context-hash".to_string(),
                reason: CompactionReason::Manual,
                pinned_system_prompt: None,
                summary_messages: vec![CanonicalMessage::text(
                    MessageRole::User,
                    "summary of earlier work",
                )],
                first_kept_entry_id: None,
                metadata: BTreeMap::new(),
            },
        },
        user_entry(3, Some(2), "recent message"),
    ];
    rt.attach_thread(spec).unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-barrier"),
        root.clone(),
        "follow up",
    )))
    .unwrap();
    let step = rt.step(ms(10)).unwrap();
    let model = find_run_model(&step.operations, &root).expect("RunModel");
    assert_eq!(
        rt.context_estimate_tokens(&root),
        Some(estimate_input_tokens(&model))
    );
    let text: String = model
        .messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("summary of earlier work"));
    assert!(text.contains("recent message"));
    assert!(text.contains("follow up"));
    assert!(!text.contains(old_text));
}

#[test]
fn context_estimate_is_per_thread_and_read_only() {
    let mut rt = Runtime::new(context_config(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    let child = ThreadId::new("root/child");
    let mut child_spec = AttachThreadSpec::new(child.clone());
    child_spec.parent_thread_id = Some(root.clone());
    child_spec.initial_entries = vec![user_entry(1, None, &"child history ".repeat(200))];
    rt.attach_thread(child_spec).unwrap();

    let root_before = rt.context_estimate_tokens(&root).unwrap();
    let child_before = rt.context_estimate_tokens(&child).unwrap();
    assert!(child_before > root_before);

    // Mutating the root transcript must not move the child's independent estimate.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-root"),
        root.clone(),
        "root growth ".repeat(100),
    )))
    .unwrap();
    rt.step(ms(10)).unwrap();
    let root_after = rt.context_estimate_tokens(&root).unwrap();
    assert!(root_after > root_before);
    assert_eq!(rt.context_estimate_tokens(&child), Some(child_before));

    // Reading the estimate leaves checkpoint and graph projections untouched.
    let checkpoint = rt.checkpoint_v3();
    let graph = rt.inspect_graph();
    assert_eq!(rt.context_estimate_tokens(&child), Some(child_before));
    assert_eq!(rt.context_estimate_tokens(&root), Some(root_after));
    assert_eq!(rt.checkpoint_v3(), checkpoint);
    assert_eq!(rt.inspect_graph(), graph);
}
