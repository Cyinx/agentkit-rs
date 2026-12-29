//! Context Pressure Compaction (in-run Step-boundary pressure loop) and shared input estimator.
//! Drives `Runtime` exclusively through public interfaces (`StepOutput`, `inspect_*`, `recover_v3`).

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, BLOB_REF_ESTIMATED_TOKENS, CanonicalMessage, CommandId,
    CompactContextOperation, CompactionPolicy, CompactionReason, CompactionSummary, ContentBlock,
    CoreError, LogicalTime, MessageRole, ModelFailureKind, ModelResponse, Operation,
    OperationError, OperationId, OperationKind, OperationResult, PromptCommand, RecoveryPolicy,
    RunId, RunModelOperation, RunOutcome, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, RuntimeIncarnation, SessionId, SideEffectStatus, SteerCommand, StepId,
    SystemPrompt, ThreadId, ThreadStatus, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntryKind, estimate_input_tokens,
};
use serde_json::json;

fn ms(v: u64) -> LogicalTime {
    LogicalTime::from_millis(v)
}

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

fn assistant_tool_call(call_id: &str, name: &str, arguments: serde_json::Value) -> ModelResponse {
    let call = ToolCall {
        call_id: ToolCallId::new(call_id),
        name: name.to_string(),
        arguments,
        extra: BTreeMap::new(),
    };
    ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content: vec![ContentBlock::ToolUse {
                call_id: call.call_id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
                extra: BTreeMap::new(),
            }],
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
        tool_calls: vec![call],
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn bare_op(messages: Vec<CanonicalMessage>) -> RunModelOperation {
    RunModelOperation {
        runtime_incarnation: RuntimeIncarnation(1),
        operation_id: OperationId(1),
        thread_id: ThreadId::new("t"),
        run_id: RunId(1),
        step_id: StepId(1),
        attempt: 1,
        system_prompt: None,
        messages,
        tools: Vec::new(),
        deadline: None,
    }
}

fn find_run_model(ops: &[Operation], tid: &ThreadId) -> Option<RunModelOperation> {
    ops.iter().find_map(|op| match op {
        Operation::RunModel(m) if &m.thread_id == tid => Some(m.clone()),
        _ => None,
    })
}

fn find_compact(op_list: &[Operation], tid: &ThreadId) -> Option<CompactContextOperation> {
    op_list.iter().find_map(|op| match op {
        Operation::CompactContext(c) if &c.thread_id == tid => Some(c.clone()),
        _ => None,
    })
}

fn ingest_model_ok(rt: &mut Runtime, tid: &ThreadId, m: &RunModelOperation, resp: ModelResponse) {
    rt.ingest_result(OperationResult::model_ok(
        m.runtime_incarnation,
        m.operation_id,
        tid.clone(),
        m.run_id,
        m.step_id,
        m.attempt,
        false,
        resp,
    ))
    .expect("model_ok");
}

fn reply_compact(
    rt: &mut Runtime,
    tid: &ThreadId,
    c: &CompactContextOperation,
    text: impl Into<String>,
    now: u64,
) -> agentkit_runtime_core::StepOutput {
    rt.ingest_result(OperationResult::compaction_ok(
        c.runtime_incarnation,
        c.operation_id,
        tid.clone(),
        c.source_leaf_id,
        c.context_hash.clone(),
        CompactionSummary::from_text(text),
    ))
    .expect("compaction_ok");
    rt.step(ms(now)).expect("step compaction done")
}

fn pressure_config(
    trigger: Option<u64>,
    keep_recent: usize,
    auto_compact_on_overflow: bool,
) -> RuntimeConfig {
    let mut config = RuntimeConfig::new(SessionId::new("sess-pressure"));
    config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
    config.tools = vec![write_tool_spec("apply_patch")];
    let mut policy = CompactionPolicy::default()
        .with_keep_recent_messages(keep_recent)
        .with_auto_compact_on_overflow(auto_compact_on_overflow);
    policy.pressure_trigger_tokens = trigger;
    config.compaction_policy = policy;
    config
}

// ---------------------------------------------------------------------------
// Pure input estimator
// ---------------------------------------------------------------------------

#[test]
fn estimate_input_tokens_is_deterministic_dedups_system_and_never_serializes_blobs() {
    // ASCII ceil(bytes/4): "abcd" = 1, "abcde" = 2, CJK 1 token/char, mixed "ab你" = 1 + 1 = 2.
    let ascii = estimate_input_tokens(&bare_op(vec![CanonicalMessage::text(
        MessageRole::User,
        "abcd",
    )]));
    assert_eq!(ascii, 8 + 1);
    let ascii_ceil = estimate_input_tokens(&bare_op(vec![CanonicalMessage::text(
        MessageRole::User,
        "abcde",
    )]));
    assert_eq!(ascii_ceil, 8 + 2);
    let cjk = estimate_input_tokens(&bare_op(vec![CanonicalMessage::text(
        MessageRole::User,
        "你好世界",
    )]));
    assert_eq!(cjk, 8 + 4);

    // Leading system message matching system_prompt content is counted once (provider parity).
    let sp = SystemPrompt::new("You are a careful coding agent.");
    let mut with_dup = bare_op(vec![
        CanonicalMessage::text(MessageRole::System, &sp.content),
        CanonicalMessage::text(MessageRole::User, "hello"),
    ]);
    with_dup.system_prompt = Some(sp.clone());
    let mut without_dup = bare_op(vec![CanonicalMessage::text(MessageRole::User, "hello")]);
    without_dup.system_prompt = Some(sp);
    assert_eq!(
        estimate_input_tokens(&with_dup),
        estimate_input_tokens(&without_dup),
        "duplicate leading system message must not be double counted"
    );

    // A different leading System message IS counted.
    let mut diff_sys = bare_op(vec![
        CanonicalMessage::text(MessageRole::System, "another system directive"),
        CanonicalMessage::text(MessageRole::User, "hello"),
    ]);
    diff_sys.system_prompt = without_dup.system_prompt.clone();
    assert!(estimate_input_tokens(&diff_sys) > estimate_input_tokens(&without_dup));

    // BlobRef uses fixed constant regardless of byte_size (never base64 byte length).
    let small_blob = ContentBlock::BlobRef {
        blob: agentkit_runtime_core::BlobRef {
            id: "b1".to_string(),
            media_type: "image/png".to_string(),
            byte_size: 100,
            sha256: "a".repeat(64),
        },
        extra: BTreeMap::new(),
    };
    let huge_blob = ContentBlock::BlobRef {
        blob: agentkit_runtime_core::BlobRef {
            id: "b1".to_string(),
            media_type: "image/png".to_string(),
            byte_size: 50_000_000,
            sha256: "b".repeat(64),
        },
        extra: BTreeMap::new(),
    };
    let e_small = estimate_input_tokens(&bare_op(vec![CanonicalMessage {
        role: MessageRole::User,
        content: vec![small_blob],
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }]));
    let e_huge = estimate_input_tokens(&bare_op(vec![CanonicalMessage {
        role: MessageRole::User,
        content: vec![huge_blob],
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }]));
    assert_eq!(e_small, 8 + BLOB_REF_ESTIMATED_TOKENS);
    assert_eq!(e_small, e_huge);

    // Thinking, ToolUse, ToolResult, Unknown all contribute; monotonic in text length.
    let base = bare_op(vec![CanonicalMessage::text(MessageRole::User, "abcd")]);
    let e_base = estimate_input_tokens(&base);
    let blocks = vec![
        ContentBlock::Thinking {
            thinking: "reasoning about next step".to_string(),
            extra: BTreeMap::new(),
        },
        ContentBlock::ToolUse {
            call_id: ToolCallId::new("call-1"),
            name: "apply_patch".to_string(),
            arguments: json!({"path": "src/main.rs"}),
            extra: BTreeMap::new(),
        },
        ContentBlock::ToolResult {
            call_id: ToolCallId::new("call-1"),
            content: json!({"output": "patched"}),
            is_error: false,
            extra: BTreeMap::new(),
        },
        ContentBlock::Unknown {
            raw: json!({"custom": 1}),
        },
    ];
    let e_all = estimate_input_tokens(&bare_op(vec![CanonicalMessage {
        role: MessageRole::Assistant,
        content: blocks,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }]));
    assert!(e_all > e_base);

    let mut longer = base.clone();
    longer.messages.push(CanonicalMessage::text(
        MessageRole::User,
        "more context appended here",
    ));
    assert!(estimate_input_tokens(&longer) > e_base);
    assert_eq!(
        estimate_input_tokens(&longer),
        estimate_input_tokens(&longer)
    );

    // Tool specs contribute input tokens deterministically.
    let mut with_tools = without_dup.clone();
    with_tools.tools = vec![write_tool_spec("apply_patch")];
    assert!(estimate_input_tokens(&with_tools) > estimate_input_tokens(&without_dup));
}

#[test]
fn compaction_policy_pressure_trigger_serde_default_and_skip_none() {
    let default_policy = CompactionPolicy::default();
    assert_eq!(default_policy.pressure_trigger_tokens, None);
    let json_str = serde_json::to_string(&default_policy).unwrap();
    assert!(
        !json_str.contains("pressure_trigger_tokens"),
        "None pressure trigger must be skipped in JSON: {json_str}"
    );
    let decoded: CompactionPolicy = serde_json::from_str(&json_str).unwrap();
    assert_eq!(decoded.pressure_trigger_tokens, None);

    let old_json = json!({
        "auto_compact_on_overflow": false,
        "keep_recent_messages": 2
    });
    let from_old: CompactionPolicy = serde_json::from_value(old_json).unwrap();
    assert_eq!(from_old.pressure_trigger_tokens, None);

    let configured = default_policy.with_pressure_trigger_tokens(32_000);
    let v = serde_json::to_value(&configured).unwrap();
    assert_eq!(v["pressure_trigger_tokens"], json!(32_000));
    let roundtrip: CompactionPolicy = serde_json::from_value(v).unwrap();
    assert_eq!(roundtrip.pressure_trigger_tokens, Some(32_000));
}

// ---------------------------------------------------------------------------
// In-run pressure compaction loop
// ---------------------------------------------------------------------------

/// Drives a Run through one tool step so the next model request estimate grows by `big_text`.
/// Returns `(m1, compact_step_output, compact_op)` when pressure compaction triggers.
fn run_until_pressure_after_tool(
    rt: &mut Runtime,
    mut armed_policy: CompactionPolicy,
    root: &ThreadId,
    big_text: &str,
    now: &mut u64,
) -> (
    RunModelOperation,
    agentkit_runtime_core::StepOutput,
    CompactContextOperation,
    u64,
) {
    // First ensure M1 itself dispatches under a disabled pressure policy, measure its exact
    // estimate, then arm pressure strictly between I_m1 and I_after_big_tool. This removes any
    // assumption about built-in tool schema token sizes.
    let mut unarmed = armed_policy.clone();
    unarmed.pressure_trigger_tokens = None;
    rt.set_compaction_policy(unarmed);
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(format!("p-{}", *now)),
        root.clone(),
        "start run",
    )))
    .unwrap();
    let s1 = rt.step(ms(*now)).unwrap();
    *now += 10;
    let m1 = find_run_model(&s1.operations, root).expect("first RunModel with pressure unarmed");
    assert!(find_compact(&s1.operations, root).is_none());
    let i_m1 = estimate_input_tokens(&m1);
    let trigger = i_m1 + 400;
    armed_policy.pressure_trigger_tokens = Some(trigger);
    rt.set_compaction_policy(armed_policy);

    ingest_model_ok(
        rt,
        root,
        &m1,
        assistant_tool_call("call-p-1", "apply_patch", json!({"path": "a.rs"})),
    );
    let s_tools = rt.step(ms(*now)).unwrap();
    *now += 10;
    let tool_op = s_tools
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("RunTool op");
    rt.ingest_result(OperationResult::tool_ok(
        tool_op.runtime_incarnation,
        tool_op.operation_id,
        root.clone(),
        tool_op.run_id,
        tool_op.step_id,
        tool_op.call_id,
        json!({ "output": big_text }),
    ))
    .unwrap();

    let s2 = rt.step(ms(*now)).unwrap();
    *now += 10;
    let compact = find_compact(&s2.operations, root).expect("pressure CompactContext");
    (m1, s2, compact, trigger)
}

#[test]
fn pressure_triggers_after_tool_result_and_auto_resumes_same_run_to_settled() {
    // Pick threshold dynamically from a baseline RunModel estimate so the first dispatch
    // passes and the next Step after a large tool result crosses the threshold.
    let policy = pressure_config(None, 0, false).compaction_policy;
    let mut rt = Runtime::new(pressure_config(None, 0, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let big_text = "x".repeat(16_000);
    let mut now = 10;

    let (m1, s_pressure, compact_op, threshold) =
        run_until_pressure_after_tool(&mut rt, policy, &root, &big_text, &mut now);
    assert_eq!(compact_op.reason, CompactionReason::Threshold);
    assert!(
        find_run_model(&s_pressure.operations, &root).is_none(),
        "pressure compaction must replace this RunModel dispatch"
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // Resume after compaction: keep_recent=0 drops the large tool result tail into summary.
    let s_resume = reply_compact(
        &mut rt,
        &root,
        &compact_op,
        "[pressure summary] compacted prior steps",
        now,
    );
    now += 10;
    let m2 = find_run_model(&s_resume.operations, &root)
        .expect("resumed Run must automatically dispatch a new RunModel after compaction");
    assert_eq!(
        m2.run_id, m1.run_id,
        "must resume the SAME Run, not start a new Run"
    );
    assert_eq!(m2.attempt, 1);
    let texts: Vec<String> = m2
        .messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert!(
        texts
            .iter()
            .any(|t| t.contains("[pressure summary] compacted prior steps")),
        "resumed request must carry compaction summary: {texts:?}"
    );
    assert!(
        !texts.iter().any(|t| t.contains(&big_text)),
        "keep_recent_messages=0 must leave bulky pre-compaction tail behind"
    );
    assert!(estimate_input_tokens(&m2) < threshold);

    // Model finishes cleanly -> same Run settles, no further compaction.
    ingest_model_ok(
        &mut rt,
        &root,
        &m2,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "all done")),
    );
    let s_end = rt.step(ms(now)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(matches!(
        rt.last_run_outcome(&root),
        Some(RunOutcome::Settled { .. })
    ));
    assert!(find_compact(&s_end.operations, &root).is_none());
}

#[test]
fn default_none_pressure_trigger_never_compacts_in_run() {
    let mut rt = Runtime::new(pressure_config(None, 1, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-none"),
        root.clone(),
        "go",
    )))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let m1 = find_run_model(&s1.operations, &root).unwrap();
    ingest_model_ok(
        &mut rt,
        &root,
        &m1,
        assistant_tool_call("c1", "apply_patch", json!({})),
    );
    let s_tools = rt.step(ms(20)).unwrap();
    let t = s_tools
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .unwrap();
    rt.ingest_result(OperationResult::tool_ok(
        t.runtime_incarnation,
        t.operation_id,
        root.clone(),
        t.run_id,
        t.step_id,
        t.call_id,
        json!({"output": "z".repeat(80_000)}),
    ))
    .unwrap();
    let s2 = rt.step(ms(30)).unwrap();
    assert!(find_compact(&s2.operations, &root).is_none());
    assert!(find_run_model(&s2.operations, &root).is_some());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
}

#[test]
fn huge_summary_still_over_threshold_does_not_cause_back_to_back_compaction_spin() {
    let threshold = 2_000u64;
    let mut rt = Runtime::new(pressure_config(Some(threshold), 0, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let mut now = 10;

    // Make initial context above threshold immediately (never compacted before -> first trigger ok).
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-big-initial"),
        root.clone(),
        "initial prompt ".repeat(3_000),
    )))
    .unwrap();
    let s1 = rt.step(ms(now)).unwrap();
    now += 10;
    let c1 = find_compact(&s1.operations, &root).expect("initial pressure compaction");
    assert!(find_run_model(&s1.operations, &root).is_none());

    // Return a summary whose estimate STILL exceeds threshold (e.g. 20,000 chars).
    let huge_summary = "S".repeat(20_000);
    let s_after = reply_compact(&mut rt, &root, &c1, huge_summary.clone(), now);
    now += 10;
    let m_next = find_run_model(&s_after.operations, &root).expect(
        "when context after compaction is still over threshold and has no post-barrier messages, must dispatch RunModel rather than compacting again",
    );
    assert!(
        find_compact(&s_after.operations, &root).is_none(),
        "must never emit back-to-back CompactContext without new post-barrier messages"
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );

    // Model finishes on that Run -> settles cleanly with zero further compaction storm.
    ingest_model_ok(
        &mut rt,
        &root,
        &m_next,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done")),
    );
    let s_end = rt.step(ms(now)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(matches!(
        rt.last_run_outcome(&root),
        Some(RunOutcome::Settled { .. })
    ));
    assert!(find_compact(&s_end.operations, &root).is_none());
    assert!(estimate_input_tokens(&m_next) >= threshold);
}

#[test]
fn keep_recent_tail_does_not_mask_post_barrier_progress_check() {
    // With keep_recent_messages = 1, kept tail entries precede the barrier entry in transcript;
    // verify pressure guard compares against entries appended AFTER the barrier, not kept tail.
    let policy = pressure_config(None, 1, false).compaction_policy;
    let mut rt = Runtime::new(pressure_config(None, 1, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let mut now = 10;

    // Seed Turn 1 with bulky history (will be compacted away) and Turn 2 small.
    for (i, text) in [
        ("turn1", format!("old context {}", "y".repeat(12_000))),
        ("turn2", "short second turn".to_string()),
    ] {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(format!("seed-{i}")),
            root.clone(),
            text,
        )))
        .unwrap();
        let s = rt.step(ms(now)).unwrap();
        now += 10;
        let m = find_run_model(&s.operations, &root).expect("seed RunModel");
        ingest_model_ok(
            &mut rt,
            &root,
            &m,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                format!("reply {i}"),
            )),
        );
        let _ = rt.step(ms(now)).unwrap();
        now += 10;
    }

    // Turn 3: prompt below threshold so Run starts, then big tool output pushes over threshold.
    let (_m1, _s, c1, trigger1) = run_until_pressure_after_tool(
        &mut rt,
        policy.clone(),
        &root,
        &"tool output ".repeat(3_000),
        &mut now,
    );
    assert_eq!(c1.reason, CompactionReason::Threshold);

    // Pressure stays ARMED at trigger1. With keep_recent_messages = 1 the kept atomic tail holds
    // the large tool result, so post-compaction estimate `i_res` still exceeds trigger1 — yet
    // because NO new Message entry exists AFTER the barrier (kept tail entries sit before it),
    // Runtime must dispatch RunModel directly rather than compacting back-to-back!
    let s_res = reply_compact(&mut rt, &root, &c1, "tiny summary", now);
    now += 10;
    assert!(
        find_compact(&s_res.operations, &root).is_none(),
        "kept tail before barrier must not be mistaken for post-barrier progress; nor must it trigger an immediate re-compaction"
    );
    let m_res = find_run_model(&s_res.operations, &root).expect("resume RunModel");
    let i_res = estimate_input_tokens(&m_res);
    assert!(
        i_res >= trigger1,
        "kept tail carries the large tool result so estimate ({i_res}) is still over threshold ({trigger1}), proving no-spin guard (not low input) suppressed re-compaction"
    );

    // Once NEW assistant/tool messages are appended AFTER the barrier, pressure re-arms at the
    // SAME threshold and compacts a second time.
    ingest_model_ok(
        &mut rt,
        &root,
        &m_res,
        assistant_tool_call("call-p-2", "apply_patch", json!({"path": "b.rs"})),
    );
    let s_tools = rt.step(ms(now)).unwrap();
    now += 10;
    let t = s_tools
        .operations
        .iter()
        .find_map(|o| match o {
            Operation::RunTool(t) => Some(t.clone()),
            _ => None,
        })
        .expect("second RunTool");
    rt.ingest_result(OperationResult::tool_ok(
        t.runtime_incarnation,
        t.operation_id,
        root.clone(),
        t.run_id,
        t.step_id,
        t.call_id,
        json!({"output": "q".repeat(16_000)}),
    ))
    .unwrap();
    let s2 = rt.step(ms(now)).unwrap();
    let c2 = find_compact(&s2.operations, &root)
        .expect("pressure compaction must re-arm once new post-barrier messages exist");
    assert_eq!(c2.reason, CompactionReason::Threshold);
    assert_ne!(c1.operation_id, c2.operation_id);
}

#[test]
fn steer_drained_before_pressure_compaction_emits_steer_applied_and_survives_in_transcript() {
    let mut rt = Runtime::new(pressure_config(None, 0, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let mut now = 10;

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-steer"),
        root.clone(),
        "initial user request",
    )))
    .unwrap();
    let s1 = rt.step(ms(now)).unwrap();
    now += 10;
    let m1 = find_run_model(&s1.operations, &root).unwrap();
    let i_m1 = estimate_input_tokens(&m1);

    // Steer while model call is in flight -> buffered in run.pending_steers. Since pressure is
    // checked after draining pending_steers to transcript, the steer message is counted in I_est.
    let steer_text = "STEER_MARKER_PLEASE_INCLUDE";
    let steer_tokens = estimate_input_tokens(&bare_op(vec![CanonicalMessage::text(
        MessageRole::User,
        steer_text,
    )]));
    let trigger = i_m1 + steer_tokens;
    rt.set_compaction_policy(
        CompactionPolicy::default()
            .with_keep_recent_messages(0)
            .with_pressure_trigger_tokens(trigger),
    );

    let target = rt.control_target(&root).expect("active run target");
    rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
        CommandId::new("steer-1"),
        root.clone(),
        target,
        steer_text,
    )))
    .expect("steer accepted while running");

    ingest_model_ok(
        &mut rt,
        &root,
        &m1,
        assistant_tool_call("call-st", "apply_patch", json!({})),
    );

    // Steer semantics may skip unstarted tools (`skipped_by_steer`) and go straight to model
    // dispatch. Step until CompactContext appears; assert NO subsequent RunModel is issued.
    let mut s_pressure = None;
    for _ in 0..5 {
        let s = rt.step(ms(now)).unwrap();
        now += 10;
        if let Some(c) = find_compact(&s.operations, &root) {
            assert!(
                find_run_model(&s.operations, &root).is_none(),
                "pressure compaction suspends before RunModel"
            );
            s_pressure = Some((s, c));
            break;
        }
        assert!(
            find_run_model(&s.operations, &root).is_none(),
            "no RunModel may be dispatched before the pressure compaction when I_est >= trigger"
        );
        let mut answered_tool = false;
        for op in &s.operations {
            if let Operation::RunTool(t) = op {
                rt.ingest_result(OperationResult::tool_ok(
                    t.runtime_incarnation,
                    t.operation_id,
                    root.clone(),
                    t.run_id,
                    t.step_id,
                    t.call_id.clone(),
                    json!({"ok": true}),
                ))
                .unwrap();
                answered_tool = true;
            }
        }
        assert!(
            answered_tool,
            "expected either pressure compaction or pending tool work"
        );
    }
    let (s_pressure, compact_op) =
        s_pressure.expect("pressure CompactContext triggered after steer");
    assert_eq!(compact_op.reason, CompactionReason::Threshold);
    assert!(
        find_run_model(&s_pressure.operations, &root).is_none(),
        "pressure compaction suspends before RunModel"
    );

    // Critical regression guard: steer was appended to transcript this step, so its durable
    // MessageAppended and SteerApplied events MUST be reported in StepOutput.
    let view_now = rt.inspect_thread(&root).unwrap();
    let steer_entry_id = view_now
        .transcript
        .iter()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message }
                if message.content.iter().any(
                    |b| matches!(b, ContentBlock::Text { text, .. } if text.contains("STEER_MARKER_PLEASE_INCLUDE")),
                ) =>
            {
                Some(entry.entry_id)
            }
            _ => None,
        })
        .expect("drained steer message must already be persisted in transcript");
    assert!(
        s_pressure
            .new_entries
            .iter()
            .any(|d| d.entry.entry_id == steer_entry_id)
    );
    assert!(s_pressure.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::SteerApplied { entry_id } if *entry_id == steer_entry_id
    )));
    assert!(s_pressure.events.iter().any(|e| matches!(
        &e.payload,
        RuntimeEventPayload::MessageAppended { entry_id, .. } if *entry_id == steer_entry_id
    )));

    // Also during pressure Compacting, Steer/FollowUp admission matches standard Compacting.
    let target_c = rt.control_target(&root).expect("compacting target");
    assert!(matches!(
        rt.ingest_command(RuntimeCommand::Steer(SteerCommand::text(
            CommandId::new("steer-while-compacting"),
            root.clone(),
            target_c,
            "not admitted",
        ))),
        Err(CoreError::InvalidStateForCommand {
            status: ThreadStatus::Compacting,
            ..
        })
    ));

    // Queued Prompt during pressure Compacting must be preserved and executed after Run settles.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("queued-during-pressure"),
        root.clone(),
        "queued prompt after compaction",
    )))
    .expect("prompt queued while compacting");

    // Disarm pressure after the pressure compaction under test is confirmed started, so the
    // queue-order assertions below are not disturbed by legitimate later pressure cycles.
    rt.set_compaction_policy(CompactionPolicy::default().with_keep_recent_messages(0));

    let s_resume = reply_compact(&mut rt, &root, &compact_op, "summary text", now);
    now += 10;
    let m_res = find_run_model(&s_resume.operations, &root).expect("suspended run resumed first");
    // Steer was compacted with history (keep_recent=0) into summary or kept — verify transcript
    // still durably records the steer marker entry in active window before compaction barrier.
    ingest_model_ok(
        &mut rt,
        &root,
        &m_res,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "res run done",
        )),
    );
    let s_after_res = rt.step(ms(now)).unwrap();
    // Queued prompt now starts its own Run.
    let m_queued = find_run_model(&s_after_res.operations, &root)
        .expect("queued prompt must start after suspended Run settles");
    let queued_texts: Vec<&str> = m_queued
        .messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        queued_texts
            .iter()
            .any(|t| t.contains("queued prompt after compaction")),
        "queued prompt text must reach model after compaction & suspended run finish"
    );
}

#[test]
fn pressure_compaction_does_not_consume_overflow_compaction_retry_budget() {
    // Enable both: pressure compaction runs first mid-Run, then a REAL ContextOverflow happens.
    // Overflow auto-recovery (at most once per Run) must still be available!
    let threshold = 4_000u64;
    let mut rt = Runtime::new(pressure_config(Some(threshold), 0, true), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();
    let mut now = 10;

    let policy = pressure_config(Some(threshold), 0, true).compaction_policy;
    let (_m1, _s_p, c_pressure, _) =
        run_until_pressure_after_tool(&mut rt, policy, &root, &"k".repeat(20_000), &mut now);
    assert_eq!(c_pressure.reason, CompactionReason::Threshold);

    let s_resume = reply_compact(&mut rt, &root, &c_pressure, "pressure summary", now);
    now += 10;
    let m_after_p =
        find_run_model(&s_resume.operations, &root).expect("resumed model after pressure");

    // Now provider returns genuine ContextOverflow with no partial output -> must auto-compact
    // with reason Overflow (would be blocked if pressure compaction had incremented overflow_compactions).
    rt.ingest_result(OperationResult::model_err(
        m_after_p.runtime_incarnation,
        m_after_p.operation_id,
        root.clone(),
        m_after_p.run_id,
        m_after_p.step_id,
        m_after_p.attempt,
        false,
        OperationError::model(ModelFailureKind::ContextOverflow, "real server overflow"),
    ))
    .unwrap();
    let s_ov = rt.step(ms(now)).unwrap();
    now += 10;
    let c_overflow = find_compact(&s_ov.operations, &root)
        .expect("overflow auto-compaction must still trigger after an earlier pressure compaction");
    assert_eq!(c_overflow.reason, CompactionReason::Overflow);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // Complete overflow compaction and finish Run -> Settled (proves Run survived both layers).
    let s_after_ov = reply_compact(&mut rt, &root, &c_overflow, "overflow summary", now);
    now += 10;
    let m_after_ov = find_run_model(&s_after_ov.operations, &root).expect("resumed after overflow");
    ingest_model_ok(
        &mut rt,
        &root,
        &m_after_ov,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "survived")),
    );
    let _ = rt.step(ms(now)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(matches!(
        rt.last_run_outcome(&root),
        Some(RunOutcome::Settled { .. })
    ));
}

#[test]
fn abort_during_pressure_compaction_matches_overflow_abort_semantics() {
    let threshold = 2_000u64;
    let mut rt = Runtime::new(pressure_config(Some(threshold), 0, false), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-abort-pressure"),
        root.clone(),
        "x".repeat(12_000),
    )))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let c1 = find_compact(&s1.operations, &root).expect("pressure compact started");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // Queue a prompt during compaction, then Abort compaction.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("queued-before-abort"),
        root.clone(),
        "queued work",
    )))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-pressure-compaction"),
        thread_id: root.clone(),
        target: rt.control_target(&root).expect("active compaction target"),
        reason: Some("abort during pressure compaction".to_string()),
    }))
    .expect("ingest abort during pressure compaction");

    let s_abort = rt.step(ms(20)).unwrap();
    // Cancel(CompactContext) issued, no RunModel started, status returns to Idle (same as Overflow).
    assert!(s_abort.operations.iter().any(|o| matches!(
        o,
        Operation::Cancel(c)
            if c.target_operation_id == c1.operation_id
                && c.target_operation_kind == OperationKind::CompactContext
    )));
    assert!(find_run_model(&s_abort.operations, &root).is_none());
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
    assert!(
        s_abort.events.iter().any(|e| matches!(
            &e.payload,
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Aborted {
                    side_effect_status: SideEffectStatus::None,
                    ..
                },
                ..
            }
        )),
        "suspended run and queued prompt must settle as Aborted"
    );
    // Late compaction receipt is ignored without starting work.
    rt.ingest_result(OperationResult::compaction_ok(
        c1.runtime_incarnation,
        c1.operation_id,
        root.clone(),
        c1.source_leaf_id,
        c1.context_hash.clone(),
        CompactionSummary::from_text("late summary"),
    ))
    .ok();
    let s_late = rt.step(ms(30)).unwrap();
    assert!(find_run_model(&s_late.operations, &root).is_none());
}

#[test]
fn checkpoint_v3_during_pressure_compaction_recovers_fail_closed_with_transcript_intact() {
    // Kernel recovery contract (`recover.rs` + `checkpoint_recover_contract.rs`): an in-flight
    // CompactContext never finishes across a process crash, so recovery discards the stale
    // compaction fail-closed (CompactionFailed), writes NO summary barrier, fails the suspended
    // Run, preserves the full untrimmed transcript, and leaves Thread usable for a new Prompt.
    // Pressure compaction MUST follow this exact same existing contract (zero special casing).
    let trigger = 2_500u64;
    let config = pressure_config(Some(trigger), 0, false);
    let mut rt = Runtime::new(config.clone(), ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-recover-pressure"),
        root.clone(),
        "r".repeat(16_000),
    )))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    let c1 = find_compact(&s1.operations, &root).expect("pressure compact started");
    assert_eq!(c1.reason, CompactionReason::Threshold);
    let leaf_before = rt.inspect_thread(&root).unwrap().leaf_id;

    let checkpoint = rt.checkpoint_v3();
    let windows = BTreeMap::from([(root.clone(), rt.inspect_thread(&root).unwrap().transcript)]);
    let (mut recovered, out_recover) = Runtime::recover_v3(
        config,
        checkpoint,
        windows,
        ms(20),
        RecoveryPolicy::default(),
    )
    .expect("recover from v3 checkpoint mid-pressure-compaction");
    let view = recovered.inspect_thread(&root).unwrap();
    assert_eq!(view.status, ThreadStatus::Errored);
    assert_eq!(
        view.leaf_id, leaf_before,
        "no fabricated barrier on crash recovery"
    );
    assert!(
        out_recover.operations.is_empty(),
        "recovery never replays CompactContext/RunModel"
    );
    assert!(
        out_recover.new_entries.is_empty(),
        "recovery appends no summary barrier"
    );
    assert!(out_recover.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::CompactionFailed { operation_id, reason: CompactionReason::Threshold, error, .. }
            if *operation_id == c1.operation_id && error.code == "compaction_failed"
    )));
    assert!(matches!(
        view.last_run_outcome,
        Some(RunOutcome::Failed { ref error }) if error.code == "compaction_failed"
    ));

    // Late receipt from the crashed incarnation is ignored (no branch mutation, no RunModel).
    recovered
        .ingest_result(OperationResult::compaction_ok(
            c1.runtime_incarnation,
            c1.operation_id,
            root.clone(),
            c1.source_leaf_id,
            c1.context_hash.clone(),
            CompactionSummary::from_text("late stale summary"),
        ))
        .ok();
    let s_late = recovered.step(ms(25)).unwrap();
    assert!(find_run_model(&s_late.operations, &root).is_none());
    assert!(find_compact(&s_late.operations, &root).is_none());

    // Thread remains healthy and pressure policy recovered: untrimmed history still holds the
    // 16,000-char prompt (~4,000 tokens > trigger 2,500), so a new Prompt legitimately triggers
    // pressure compaction on the recovered runtime, then completes Run to Settled.
    recovered
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-after-recover"),
            root.clone(),
            "tiny",
        )))
        .unwrap();
    let s_after = recovered.step(ms(30)).unwrap();
    let c_after = find_compact(&s_after.operations, &root)
        .expect("recovered pressure policy still active on intact untrimmed history");
    assert_eq!(c_after.reason, CompactionReason::Threshold);
    let s_resume = reply_compact(&mut recovered, &root, &c_after, "summary after recover", 40);
    let m_after =
        find_run_model(&s_resume.operations, &root).expect("RunModel after pressure recovery");
    ingest_model_ok(
        &mut recovered,
        &root,
        &m_after,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "ok")),
    );
    let _ = recovered.step(ms(50)).unwrap();
    assert_eq!(
        recovered.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
    assert!(matches!(
        recovered.last_run_outcome(&root),
        Some(RunOutcome::Settled { .. })
    ));
}

#[test]
fn set_compaction_policy_is_pure_memory_update_and_switches_pressure_loop_live() {
    let mut rt = Runtime::new(pressure_config(None, 0, false), ms(0)).unwrap();
    let cp_before = rt.checkpoint_v3();

    rt.set_compaction_policy(CompactionPolicy::default().with_pressure_trigger_tokens(500));
    assert_eq!(
        rt.checkpoint_v3(),
        cp_before,
        "set_compaction_policy must not mutate checkpoint state"
    );
    rt.set_compaction_policy(CompactionPolicy::default());
    assert_eq!(rt.checkpoint_v3(), cp_before);

    let prompt_text = format!("baseline {}", "m".repeat(6_000));

    // Stage 1: pressure disabled (None) -> RunModel dispatched, no compaction.
    let root_a = ThreadId::new("root-a");
    rt.attach_thread(AttachThreadSpec::new(root_a.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("live-pa"),
        root_a.clone(),
        prompt_text.clone(),
    )))
    .unwrap();
    let sa = rt.step(ms(10)).unwrap();
    let ma = find_run_model(&sa.operations, &root_a).expect("RunModel with pressure disabled");
    assert!(find_compact(&sa.operations, &root_a).is_none());
    assert!(estimate_input_tokens(&ma) > 500);
    ingest_model_ok(
        &mut rt,
        &root_a,
        &ma,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done a")),
    );
    rt.step(ms(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root_a).unwrap().status,
        ThreadStatus::Idle
    );

    // Stage 2: live-enable pressure below the prompt estimate -> next Step compacts instead.
    let cp_before_enable = rt.checkpoint_v3();
    rt.set_compaction_policy(CompactionPolicy::default().with_pressure_trigger_tokens(500));
    assert_eq!(
        rt.checkpoint_v3(),
        cp_before_enable,
        "setter never alters checkpoint"
    );
    let root_b = ThreadId::new("root-b");
    rt.attach_thread(AttachThreadSpec::new(root_b.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("live-pb"),
        root_b.clone(),
        prompt_text.clone(),
    )))
    .unwrap();
    let sb = rt.step(ms(30)).unwrap();
    let cb = find_compact(&sb.operations, &root_b)
        .expect("after enabling pressure, threshold loop triggers");
    assert_eq!(cb.reason, CompactionReason::Threshold);
    assert!(find_run_model(&sb.operations, &root_b).is_none());

    // Finish compaction and Run on root_b cleanly.
    let sb_done = reply_compact(&mut rt, &root_b, &cb, "short summary", 40);
    let mb = find_run_model(&sb_done.operations, &root_b).expect("resumed model on root-b");
    ingest_model_ok(
        &mut rt,
        &root_b,
        &mb,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "done b")),
    );
    rt.step(ms(50)).unwrap();
    assert_eq!(
        rt.inspect_thread(&root_b).unwrap().status,
        ThreadStatus::Idle
    );

    // Stage 3: live-disable pressure back to None -> pressure compaction turns off again.
    let cp_before_disable = rt.checkpoint_v3();
    rt.set_compaction_policy(CompactionPolicy::default());
    assert_eq!(rt.checkpoint_v3(), cp_before_disable);
    let root_c = ThreadId::new("root-c");
    rt.attach_thread(AttachThreadSpec::new(root_c.clone()))
        .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("live-pc"),
        root_c.clone(),
        prompt_text,
    )))
    .unwrap();
    let sc = rt.step(ms(60)).unwrap();
    assert!(find_compact(&sc.operations, &root_c).is_none());
    assert!(find_run_model(&sc.operations, &root_c).is_some());
}

#[test]
fn prompt_queued_during_pressure_compaction_runs_after_suspended_run() {
    let trigger = 2_500u64;
    let config = pressure_config(Some(trigger), 0, false);
    let mut rt = Runtime::new(config, ms(0)).unwrap();
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-first"),
        root.clone(),
        "r".repeat(16_000),
    )))
    .unwrap();
    let s1 = rt.step(ms(10)).unwrap();
    assert!(find_compact(&s1.operations, &root).is_some());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // A Prompt submitted while Thread is Compacting queues behind the compaction.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-queued"),
        root.clone(),
        "second prompt text".to_string(),
    )))
    .unwrap();
    let s_q = rt.step(ms(15)).unwrap();
    assert!(find_run_model(&s_q.operations, &root).is_none());
    assert!(find_compact(&s_q.operations, &root).is_none());
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::Compacting
    );

    // Compaction finishes: suspended Run resumes first; queued Prompt does not start yet.
    let c1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .unwrap();
    let s_resume = reply_compact(&mut rt, &root, &c1, "pressure summary", 20);
    assert!(find_compact(&s_resume.operations, &root).is_none());
    let m_resumed = find_run_model(&s_resume.operations, &root)
        .expect("suspended Run resumes model call after pressure compaction");
    let resumed_run_id = m_resumed.run_id;
    assert!(
        !m_resumed.messages.iter().any(|msg| {
            msg.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::Text { text, .. } if text.contains("second prompt text")
                )
            })
        }),
        "queued Prompt content is not in resumed Run's model call"
    );

    // Once suspended Run settles, queued Prompt starts its own new Run.
    ingest_model_ok(
        &mut rt,
        &root,
        &m_resumed,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "first run done",
        )),
    );
    let s_after_first = rt.step(ms(30)).unwrap();
    let m_next = find_run_model(&s_after_first.operations, &root)
        .expect("queued Prompt dispatched after suspended Run settled");
    assert_ne!(
        m_next.run_id, resumed_run_id,
        "queued Prompt starts a new Run"
    );
    assert!(
        m_next.messages.iter().any(|msg| {
            msg.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::Text { text, .. } if text.contains("second prompt text")
                )
            })
        }),
        "second RunModel carries the queued Prompt text"
    );

    ingest_model_ok(
        &mut rt,
        &root,
        &m_next,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "second run done",
        )),
    );
    let _ = rt.step(ms(40)).unwrap();
    assert_eq!(rt.inspect_thread(&root).unwrap().status, ThreadStatus::Idle);
}
