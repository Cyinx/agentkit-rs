//! Canonical model tool-call sequence (execution-trust ticket 07).
//! Compact items use item-level rustfmt skips to keep the file within its target size.

use std::collections::BTreeMap;

use agentkit_runtime_core::{
    AttachThreadSpec, AuthorizeToolOperation, CallRef, CanonicalMessage, CommandId, ContentBlock,
    CoreCheckpoint, DurabilityClass, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse,
    ModelRetryPolicy, Operation, OperationError, OperationErrorKind, OperationId, OperationResult,
    PromptCommand, RecoveryPolicy, RunId, RunModelOperation, RunOutcome, RunPhase,
    RunToolOperation, Runtime, RuntimeCommand, RuntimeConfig, RuntimeEventPayload,
    RuntimeIncarnation, SessionId, StepId, StepOutput, ThreadId, ThreadStatus, ThreadView,
    ToolAuthorizationDecision, ToolCall, ToolCallId, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, jcs_canonicalize,
};
use serde_json::{Value, json};

macro_rules! expect_op {
    ($out:expr, $variant:ident) => {
        match $out.operations.as_slice() {
            [Operation::$variant(op)] => op.clone(),
            other => panic!("expected {}, got {:?}", stringify!($variant), other),
        }
    };
}

fn ms(v: u64) -> LogicalTime {
    LogicalTime::from_millis(v)
}

fn spec(name: &str, write: bool) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: !write,
        sequential: write,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn cfg(session: &str, tools: Vec<ToolSpec>) -> RuntimeConfig {
    let mut c = RuntimeConfig::new(SessionId::new(session));
    c.tools = tools;
    c.model_retry_policy = ModelRetryPolicy::default().with_max_retries(3);
    c
}

fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        call_id: ToolCallId::new(id),
        name: name.to_string(),
        arguments,
        extra: BTreeMap::new(),
    }
}

fn tool_use(c: &ToolCall) -> ContentBlock {
    ContentBlock::ToolUse {
        call_id: c.call_id.clone(),
        name: c.name.clone(),
        arguments: c.arguments.clone(),
        extra: c.extra.clone(),
    }
}

fn msg(content: impl IntoIterator<Item = ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        role: MessageRole::Assistant,
        content: content.into_iter().collect(),
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn response(message: CanonicalMessage, tool_calls: Vec<ToolCall>) -> ModelResponse {
    ModelResponse {
        message,
        tool_calls,
        stop_reason: Some("tool_use".to_string()),
        usage: None,
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

fn dual(calls: &[ToolCall]) -> ModelResponse {
    response(msg(calls.iter().map(tool_use)), calls.to_vec())
}

fn text(v: &str) -> ModelResponse {
    ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, v))
}

fn ok(op: &RunModelOperation, response: ModelResponse) -> OperationResult {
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

fn mismatch() -> ModelResponse {
    let c = call("call-0", "read_file", json!({"path": "a.rs"}));
    response(
        msg([tool_use(&c)]),
        vec![call("call-0", "read_file", json!({"path": "b.rs"}))],
    )
}

fn transcripts(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    rt.inspect_graph()
        .threads
        .into_iter()
        .filter_map(|t| {
            rt.inspect_thread(&t.thread_id)
                .map(|v| (t.thread_id, v.transcript))
        })
        .collect()
}

fn ignored(out: &StepOutput, op: OperationId, reason: IgnoredResultReason) -> bool {
    out.events.iter().any(|ev| ev.durability == DurabilityClass::Diagnostic
        && matches!(ev.payload, RuntimeEventPayload::IgnoredOperationResult { operation_id, reason: r, .. }
            if operation_id == op && r == reason))
}

fn failures(out: &StepOutput) -> Vec<&OperationError> {
    out.events
        .iter()
        .filter_map(|ev| match &ev.payload {
            RuntimeEventPayload::RunSettled {
                outcome: RunOutcome::Failed { error },
                ..
            } => Some(error),
            _ => None,
        })
        .collect()
}

fn settled(out: &StepOutput) {
    let n = out
        .events
        .iter()
        .filter(|ev| {
            matches!(
                ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Settled { .. },
                    ..
                }
            )
        })
        .count();
    assert_eq!(n, 1, "expected one Settled event: {:?}", out.events);
}

struct H {
    rt: Runtime,
    root: ThreadId,
    at: u64,
}

impl H {
    fn new(cfg: RuntimeConfig) -> Self {
        let mut rt = Runtime::new(cfg, ms(0)).unwrap();
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(root.clone()))
            .unwrap();
        Self { rt, root, at: 0 }
    }

    fn step(&mut self) -> StepOutput {
        self.at += 10;
        self.rt.step(ms(self.at)).unwrap()
    }

    fn prompt(&mut self, value: &str) -> RunModelOperation {
        self.at += 10;
        let id = CommandId::new(format!("p-{}", self.at));
        let root = self.root.clone();
        self.rt
            .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(id, root, value)))
            .unwrap();
        expect_op!(&self.rt.step(ms(self.at)).unwrap(), RunModel)
    }

    fn reply(&mut self, op: &RunModelOperation, response: ModelResponse) -> StepOutput {
        self.rt.ingest_result(ok(op, response)).unwrap();
        self.step()
    }

    fn allow(&mut self, auth: &AuthorizeToolOperation, canonical: Value) {
        let d = ToolAuthorizationDecision::allow(canonical).unwrap();
        let r = OperationResult::authorize_tool_ok(
            auth.runtime_incarnation,
            auth.operation_id,
            self.root.clone(),
            auth.run_id,
            auth.step_id,
            auth.call_id.clone(),
            d,
        );
        self.rt.ingest_result(r).unwrap();
    }

    fn tool_ok(&mut self, run: &RunToolOperation) {
        let r = OperationResult::tool_ok(
            run.runtime_incarnation,
            run.operation_id,
            self.root.clone(),
            run.run_id,
            run.step_id,
            run.call_id.clone(),
            json!({"ok": true}),
        );
        self.rt.ingest_result(r).unwrap();
    }

    fn view(&self) -> ThreadView {
        self.rt.inspect_thread(&self.root).unwrap()
    }

    fn last_assistant(&self) -> CanonicalMessage {
        self.view()
            .transcript
            .iter()
            .rev()
            .find_map(|e| match &e.kind {
                TranscriptEntryKind::Message { message }
                    if message.role == MessageRole::Assistant =>
                {
                    Some(message.clone())
                }
                _ => None,
            })
            .expect("assistant message")
    }
}

/// The recorded assistant message keeps the model's original attributes and adds the
/// runtime-derived call reference on each ordered ToolUse block.
fn history_assistant(message: &CanonicalMessage, session: &str) -> CanonicalMessage {
    let mut message = message.clone();
    let mut call_index = 0usize;
    for block in &mut message.content {
        if let ContentBlock::ToolUse { extra, .. } = block {
            extra.insert(
                "call_ref".to_string(),
                json!(CallRef::from_ids(
                    &SessionId::new(session),
                    &ThreadId::new("root"),
                    RunId(1),
                    StepId(1),
                    call_index,
                )),
            );
            call_index += 1;
        }
    }
    message
}

fn assert_conflict(h: &mut H, response: ModelResponse) {
    let op = h.prompt("run tools");
    let entries = h.view().entry_count;
    let out = h.reply(&op, response);
    assert!(
        out.state_changed
            && out.operations.is_empty()
            && out.new_entries.is_empty()
            && out.next_wakeup.is_none()
    );
    let failed = failures(&out);
    assert_eq!(failed.len(), 1);
    assert!(
        matches!(&failed[0].kind, OperationErrorKind::Model { failure_kind } if !failure_kind.is_retryable())
    );
    assert!(!out.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::MessageAppended { .. }
            | RuntimeEventPayload::ToolAuthorizationResolved { .. }
            | RuntimeEventPayload::ApprovalRequested { .. }
            | RuntimeEventPayload::ToolCallCompleted { .. }
            | RuntimeEventPayload::ModelRetryScheduled { .. }
    )));
    let view = h.view();
    assert_eq!(
        (view.status, view.active_run_id, view.entry_count),
        (ThreadStatus::Errored, None, entries)
    );
    assert!(view.pending_approvals.is_empty());
    assert!(matches!(
        view.last_run_outcome,
        Some(RunOutcome::Failed { .. })
    ));
}

#[test]
fn dual_representation_conflicts_settle_run_without_history_auth_or_retry() {
    let c0 = call("call-0", "read_file", json!({"path": "a.rs"}));
    let c1 = call("call-1", "read_file", json!({"path": "b.rs"}));
    let cases = [
        (vec![tool_use(&c0), tool_use(&c1)], vec![c0.clone()]),
        (vec![tool_use(&c0)], vec![c0.clone(), c1.clone()]),
        (vec![tool_use(&c0)], Vec::new()),
        (vec![ContentBlock::text("array only")], vec![c0.clone()]),
        (
            vec![tool_use(&c0), tool_use(&c1)],
            vec![c1.clone(), c0.clone()],
        ),
        (
            vec![tool_use(&c0)],
            vec![call("other", "read_file", json!({"path": "a.rs"}))],
        ),
        (
            vec![tool_use(&c0)],
            vec![call("call-0", "write_file", json!({"path": "a.rs"}))],
        ),
        (
            vec![tool_use(&c0), tool_use(&c1)],
            vec![
                c0.clone(),
                call("call-1", "read_file", json!({"path": "b.rs", "limit": 2})),
            ],
        ),
    ];
    for (i, (content, calls)) in cases.into_iter().enumerate() {
        let mut h = H::new(cfg(
            &format!("conflict-{i}"),
            vec![spec("read_file", false)],
        ));
        assert_conflict(&mut h, response(msg(content), calls));
    }
}

#[test]
fn conflicting_receipt_consumes_once_and_duplicates_do_not_fail_current_run() {
    let c0 = call("call-0", "read_file", json!({"path": "a.rs"}));
    let mut h = H::new(cfg("conflict-once", vec![spec("read_file", false)]));
    let op = h.prompt("run tool");
    let conflict = ok(&op, mismatch());
    h.rt.ingest_result(conflict.clone()).unwrap();
    h.rt.ingest_result(conflict).unwrap();
    let out = h.step();
    assert_eq!(failures(&out).len(), 1);
    assert!(ignored(
        &out,
        op.operation_id,
        IgnoredResultReason::Duplicate
    ));
    assert!(out.operations.is_empty() && out.new_entries.is_empty());
    assert_eq!(h.view().status, ThreadStatus::Errored);

    let op2 = h.prompt("again");
    let out = h.reply(&op2, dual(std::slice::from_ref(&c0)));
    let auth = expect_op!(out, AuthorizeTool);
    let duplicate = ok(
        &op2,
        response(
            msg([tool_use(&c0)]),
            vec![call("call-0", "read_file", json!({"path": "changed.rs"}))],
        ),
    );
    h.rt.ingest_result(duplicate).unwrap();
    let out = h.step();
    assert!(ignored(
        &out,
        op2.operation_id,
        IgnoredResultReason::Duplicate
    ));
    assert!(failures(&out).is_empty());
    assert!(out.operations.is_empty() && out.new_entries.is_empty());
    let view = h.view();
    assert_eq!(
        (view.status, view.run_phase),
        (ThreadStatus::Running, Some(RunPhase::AwaitAuthorize))
    );
    h.allow(&auth, c0.arguments.clone());
    assert_eq!(expect_op!(&h.step(), RunTool).call_id, c0.call_id);
}

#[test]
fn from_message_projection_and_multi_call_fidelity_survive_authorization() {
    let mut c0 = call(
        "c0",
        "write_file",
        json!({"path": "./a.txt", "content": "one"}),
    );
    let mut c1 = call(
        "c1",
        "write_file",
        json!({"path": "./b.txt", "content": "two"}),
    );
    c0.extra.insert("provider_seq".to_string(), json!(0));
    c1.extra.insert("provider_seq".to_string(), json!(1));
    let mut message = msg([
        ContentBlock::thinking("plan"),
        tool_use(&c0),
        ContentBlock::Unknown {
            raw: json!({"type": "vendor_note", "value": null}),
        },
        ContentBlock::text("between"),
        tool_use(&c1),
    ]);
    message.provider_metadata = BTreeMap::from([("anthropic".to_string(), json!({}))]);
    message.extra = BTreeMap::from([("trace".to_string(), json!("t1"))]);
    let projected = ModelResponse::from_message(message.clone());
    assert_eq!(projected.message, message);
    assert_eq!(projected.tool_calls, vec![c0.clone(), c1.clone()]);

    let mut h = H::new(cfg("fidelity", vec![spec("write_file", true)]));
    let op = h.prompt("write both");
    let expected_history = history_assistant(&message, "fidelity");
    let mut out = h.reply(&op, projected);
    for c in [&c0, &c1] {
        let auth = expect_op!(&out, AuthorizeTool);
        assert_eq!(
            (&auth.call_id, &auth.raw_arguments),
            (&c.call_id, &c.arguments)
        );
        assert_eq!(h.last_assistant(), expected_history);
        let canonical = json!({"path": format!("/workspace/{}", c.call_id),
            "content": c.arguments["content"], "mode": "0644"});
        h.allow(&auth, canonical.clone());
        let run = expect_op!(&h.step(), RunTool);
        assert_eq!(
            (&run.call_id, &run.canonical_arguments),
            (&c.call_id, &canonical)
        );
        h.tool_ok(&run);
        out = h.step();
    }
    let next = expect_op!(&out, RunModel);
    let assistant = next
        .messages
        .iter()
        .find(|m| m.role == MessageRole::Assistant);
    assert_eq!(assistant, Some(&message));
    let ids: Vec<_> = next
        .messages
        .iter()
        .filter_map(|m| match (&m.role, &m.content[0]) {
            (MessageRole::Tool, ContentBlock::ToolResult { call_id, .. }) => Some(call_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec![c0.call_id, c1.call_id]);
}

#[test]
fn legacy_array_only_is_rejected_and_explicit_entry_fills_content_and_positions() {
    let mut legacy = msg([
        ContentBlock::thinking("legacy"),
        ContentBlock::text("intro"),
        ContentBlock::Unknown {
            raw: json!({"type": "legacy_vendor"}),
        },
    ]);
    legacy.provider_metadata = BTreeMap::from([("provider".to_string(), json!({"id": 1}))]);
    legacy.extra = BTreeMap::from([("trace".to_string(), json!("legacy"))]);
    let mut calls = vec![
        call("legacy-0", "write_file", json!({"path": "./a.txt"})),
        call("legacy-1", "write_file", json!({"path": "./b.txt"})),
    ];
    calls[0].extra.insert("raw_index".to_string(), json!(0));
    calls[1].extra.insert("raw_index".to_string(), json!(1));
    let mut bad = H::new(cfg("legacy-raw", vec![spec("write_file", true)]));
    assert_conflict(&mut bad, response(legacy.clone(), calls.clone()));

    let converted = ModelResponse::from_legacy_tool_calls(legacy.clone(), calls.clone());
    let mut expected = legacy.content.clone();
    expected.extend(calls.iter().map(tool_use));
    assert_eq!(converted.message.content, expected);
    assert_eq!(
        converted.message.provider_metadata,
        legacy.provider_metadata
    );
    assert_eq!(converted.message.extra, legacy.extra);
    assert_eq!(converted.tool_calls, calls);

    let mut h = H::new(cfg("legacy-ok", vec![spec("write_file", true)]));
    let op = h.prompt("legacy");
    let auth = expect_op!(&h.reply(&op, converted.clone()), AuthorizeTool);
    assert_eq!(
        (auth.call_id, auth.raw_arguments),
        (calls[0].call_id.clone(), calls[0].arguments.clone())
    );
    assert_eq!(
        h.last_assistant(),
        history_assistant(&converted.message, "legacy-ok")
    );
}

#[test]
fn legal_dual_representation_keeps_per_item_failures_in_order() {
    let calls = vec![
        call("dup", "missing_tool", json!({"a": 1})),
        call("dup", "read_file", json!({"path": "x.rs"})),
        call("bad_args", "read_file", json!("not an object")),
        call("", "read_file", json!({"path": "y.rs"})),
    ];
    let mut h = H::new(cfg(
        "per-item",
        vec![spec("read_file", false), spec("write_file", true)],
    ));
    let op = h.prompt("bad batch");
    let out = h.reply(&op, dual(&calls));
    assert!(failures(&out).is_empty());
    assert_eq!(h.view().status, ThreadStatus::Running);
    let expected = [
        (0usize, "dup", "unknown_tool"),
        (1, "dup", "duplicate_tool_call_id"),
        (2, "bad_args", "malformed_arguments"),
        (3, "", "malformed_tool_call"),
    ];
    let done: Vec<_> = out
        .events
        .iter()
        .filter_map(|ev| match &ev.payload {
            RuntimeEventPayload::ToolCallCompleted {
                call_index,
                call_id,
                is_error: true,
                error_code: Some(code),
                ..
            } => Some((*call_index, call_id.as_str(), code.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(done, expected.to_vec());
    let next = expect_op!(out, RunModel);
    let results: Vec<_> = next
        .messages
        .iter()
        .filter_map(|m| match (&m.role, &m.content[0]) {
            (
                MessageRole::Tool,
                ContentBlock::ToolResult {
                    call_id,
                    is_error: true,
                    extra,
                    ..
                },
            ) => Some((call_id.as_str(), extra["error_code"].as_str().unwrap())),
            _ => None,
        })
        .collect();
    assert_eq!(
        results,
        expected
            .iter()
            .map(|(_, id, code)| (*id, *code))
            .collect::<Vec<_>>()
    );
}

#[test]
fn stale_and_expired_receipts_do_not_fail_the_current_run_as_conflicts() {
    let cfg_stale = cfg("stale", vec![spec("read_file", false)]);
    let mut h = H::new(cfg_stale.clone());
    let old_op = h.prompt("first");
    let (recovered, _) = Runtime::recover(
        cfg_stale,
        h.rt.checkpoint(),
        transcripts(&h.rt),
        ms(20),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .unwrap();
    let mut h = H {
        rt: recovered,
        root: h.root.clone(),
        at: 20,
    };
    let current = h.prompt("current");
    let stale = OperationResult::model_ok(
        RuntimeIncarnation::INITIAL,
        old_op.operation_id,
        h.root.clone(),
        old_op.run_id,
        old_op.step_id,
        old_op.attempt,
        false,
        mismatch(),
    );
    h.rt.ingest_result(stale).unwrap();
    let out = h.step();
    assert!(ignored(
        &out,
        old_op.operation_id,
        IgnoredResultReason::StaleIncarnation
    ));
    assert!(failures(&out).is_empty());
    let view = h.view();
    assert_eq!(
        (view.status, view.active_run_id),
        (ThreadStatus::Running, Some(current.run_id))
    );
    settled(&h.reply(&current, text("ok")));

    let mut cfg_exp = cfg("expired", vec![spec("read_file", false)]);
    cfg_exp.model_timeout_ms = Some(50);
    let mut h = H::new(cfg_exp);
    let old_op = h.prompt("timeout");
    h.at = 50;
    assert_eq!(failures(&h.step()).len(), 1);
    let current = h.prompt("new");
    h.rt.ingest_result(ok(&old_op, mismatch())).unwrap();
    let entries = h.view().entry_count;
    let out = h.step();
    assert!(ignored(
        &out,
        old_op.operation_id,
        IgnoredResultReason::Late
    ));
    assert!(failures(&out).is_empty());
    assert!(out.new_entries.is_empty() && out.operations.is_empty());
    let view = h.view();
    assert_eq!(
        (view.status, view.active_run_id, view.entry_count),
        (ThreadStatus::Running, Some(current.run_id), entries)
    );
    settled(&h.reply(&current, text("ok")));
}

#[test]
fn legal_model_call_flow_replays_deterministically() {
    fn scenario() -> (Vec<StepOutput>, CoreCheckpoint) {
        let mut h = H::new(cfg("deterministic", vec![spec("read_file", true)]));
        let mut outputs = Vec::new();
        let op = h.prompt("read");
        let out = h.reply(&op, dual(&[call("c0", "read_file", json!({"path": "a"}))]));
        let auth = expect_op!(&out, AuthorizeTool);
        h.allow(&auth, json!({"path": "/a"}));
        outputs.push(out);
        let out = h.step();
        let run = expect_op!(&out, RunTool);
        h.tool_ok(&run);
        outputs.push(out);
        let out = h.step();
        let next = expect_op!(&out, RunModel);
        h.rt.ingest_result(ok(&next, text("done"))).unwrap();
        outputs.push(out);
        outputs.push(h.step());
        (outputs, h.rt.checkpoint())
    }
    let first = scenario();
    let second = scenario();
    assert_eq!(first.0, second.0);
    assert_eq!(first.1, second.1);
    assert_eq!(
        jcs_canonicalize(&first.1).unwrap(),
        jcs_canonicalize(&second.1).unwrap()
    );
}
