use std::collections::BTreeMap;

use agentkit_runtime_core::*;
use serde_json::{Value, json};

fn at(t: u64) -> LogicalTime {
    LogicalTime::from_millis(t)
}

fn tid(id: &str) -> ThreadId {
    ThreadId::new(id)
}

fn attach(rt: &mut Runtime, id: &str, parent: Option<&str>) {
    let mut spec = AttachThreadSpec::new(tid(id));
    spec.parent_thread_id = parent.map(tid);
    rt.attach_thread(spec).unwrap();
}

fn prompt(rt: &mut Runtime, id: &str) {
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new(format!("p-{id}")),
        tid(id),
        "test",
    )))
    .unwrap();
}

fn model(out: &StepOutput, id: &str) -> RunModelOperation {
    out.operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == tid(id) => Some(m.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing RunModel for {id}"))
}

fn model_threads(out: &StepOutput) -> Vec<String> {
    out.operations
        .iter()
        .filter_map(|op| match op {
            Operation::RunModel(m) => Some(m.thread_id.as_str().to_string()),
            _ => None,
        })
        .collect()
}

fn reply_tool_calls(rt: &mut Runtime, m: RunModelOperation, calls: &[(&str, &str, Value)]) {
    let mut message = CanonicalMessage::text(MessageRole::Assistant, "go");
    let mut tool_calls = Vec::new();
    for (id, name, arguments) in calls {
        message.content.push(ContentBlock::ToolUse {
            call_id: ToolCallId::new(*id),
            name: (*name).to_string(),
            arguments: arguments.clone(),
            extra: BTreeMap::new(),
        });
        tool_calls.push(ToolCall {
            call_id: ToolCallId::new(*id),
            name: (*name).to_string(),
            arguments: arguments.clone(),
            extra: BTreeMap::new(),
        });
    }
    let mut reply = ModelResponse::from_message(message);
    reply.tool_calls = tool_calls;
    rt.ingest_result(OperationResult::model_ok(
        m.runtime_incarnation,
        m.operation_id,
        m.thread_id,
        m.run_id,
        m.step_id,
        m.attempt,
        false,
        reply,
    ))
    .unwrap();
}

fn reply_text(rt: &mut Runtime, m: RunModelOperation, text: &str) {
    rt.ingest_result(OperationResult::model_ok(
        m.runtime_incarnation,
        m.operation_id,
        m.thread_id,
        m.run_id,
        m.step_id,
        m.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, text)),
    ))
    .unwrap();
}

fn scheduling_config(main: usize, sub: usize) -> RuntimeConfig {
    RuntimeConfig::new(SessionId::new("sched"))
        .with_enable_collab_tools(true)
        .with_max_active_main_runs(main)
        .with_max_active_sub_runs(sub)
}

fn attach_three_layer(rt: &mut Runtime) {
    for (id, parent) in [("R", None), ("P", Some("R")), ("G", Some("P"))] {
        attach(rt, id, parent);
        prompt(rt, id);
    }
}

fn enter_wait_on_g(rt: &mut Runtime, begin: &StepOutput) -> RunModelOperation {
    let r_model = model(begin, "R");
    let p_model = model(begin, "P");
    reply_tool_calls(
        rt,
        r_model,
        &[(
            "w",
            "wait_agents",
            json!({"targets": ["G"], "timeout_ms": 50}),
        )],
    );
    let waiting = rt.step(at(20)).unwrap();
    assert_eq!(
        rt.inspect_thread(&tid("R")).unwrap().status,
        ThreadStatus::WaitingAgents
    );
    assert_eq!(waiting.next_wakeup, Some(at(70)));
    assert!(
        !model_threads(&waiting).iter().any(|id| id == "R"),
        "waiting root must not dispatch a model while still blocked"
    );
    p_model
}

fn wait_results(out: &StepOutput) -> Vec<WaitResult> {
    out.events
        .iter()
        .filter_map(|e| match &e.payload {
            RuntimeEventPayload::WaitCompleted { result, .. } => Some(result.clone()),
            _ => None,
        })
        .collect()
}

fn tool_result_block<'a>(transcript: &'a [TranscriptEntry], call_id: &str) -> (&'a Value, bool) {
    transcript
        .iter()
        .rev()
        .find_map(|entry| match &entry.kind {
            TranscriptEntryKind::Message { message } => tool_result_in_message(message, call_id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing tool result for {call_id}"))
}

fn tool_result_in_message<'a>(
    message: &'a CanonicalMessage,
    call_id: &str,
) -> Option<(&'a Value, bool)> {
    message.content.iter().find_map(|block| match block {
        ContentBlock::ToolResult {
            call_id: cid,
            content,
            is_error,
            ..
        } if cid.as_str() == call_id => Some((content, *is_error)),
        _ => None,
    })
}

fn tool_result_in_messages<'a>(
    messages: &'a [CanonicalMessage],
    call_id: &str,
) -> (&'a Value, bool) {
    messages
        .iter()
        .rev()
        .find_map(|message| tool_result_in_message(message, call_id))
        .unwrap_or_else(|| panic!("missing tool result for {call_id} in model messages"))
}

fn assert_quiescent_same_tick(rt: &mut Runtime, t: u64) -> StepOutput {
    let before = serde_json::to_string(&rt.checkpoint()).unwrap();
    let extra = rt.step(at(t)).unwrap();
    assert!(
        extra.operations.is_empty(),
        "same-tick extra step must not dispatch prefetched work: {:?}",
        extra.operations
    );
    assert!(
        !extra.state_changed,
        "same-tick extra step with unchanged inputs must not change durable state"
    );
    assert_eq!(
        before,
        serde_json::to_string(&rt.checkpoint()).unwrap(),
        "same-tick extra step must not mutate the checkpoint"
    );
    extra
}

fn run_three_layer_close_trace() -> (Vec<StepOutput>, String) {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);

    let begin = rt.step(at(10)).unwrap();
    let p_model = enter_wait_on_g(&mut rt, &begin);
    reply_tool_calls(
        &mut rt,
        p_model,
        &[("c", "close_agent", json!({"thread_id": "G"}))],
    );
    let done = rt.step(at(30)).unwrap();
    let extra = rt.step(at(30)).unwrap();
    (
        vec![begin, done, extra],
        serde_json::to_string(&rt.checkpoint()).unwrap(),
    )
}

#[test]
fn closing_queued_grandchild_promotes_waiting_root_in_the_same_step() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);

    let begin = rt.step(at(10)).unwrap();
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
    assert_eq!(
        rt.inspect_thread(&tid("G")).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    let p_model = enter_wait_on_g(&mut rt, &begin);
    reply_tool_calls(
        &mut rt,
        p_model,
        &[("c", "close_agent", json!({"thread_id": "G"}))],
    );

    let done = rt.step(at(30)).unwrap();
    assert_eq!(
        rt.inspect_thread(&tid("G")).unwrap().status,
        ThreadStatus::Closed
    );
    let waits = wait_results(&done);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::Completed);
    assert_eq!(waits[0].completed_targets, vec![tid("G")]);
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Closed);
    assert_eq!(model_threads(&done), vec!["P", "R"]);
    assert_eq!(done.next_wakeup, None);

    let r_model = model(&done, "R");
    let (wait_content, is_error) = tool_result_in_messages(&r_model.messages, "w");
    assert!(!is_error);
    assert_eq!(wait_content["status"], "completed");

    let r_view = rt.inspect_thread(&tid("R")).unwrap();
    assert_eq!(r_view.status, ThreadStatus::Running);
    assert_eq!(r_view.run_phase, Some(RunPhase::AwaitModel));
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);

    let _extra = assert_quiescent_same_tick(&mut rt, 30);
}

#[test]
fn external_close_thread_of_queued_grandchild_promotes_root_without_empty_step() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);
    let begin = rt.step(at(10)).unwrap();
    let _p_model = enter_wait_on_g(&mut rt, &begin);

    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-g"),
        thread_id: tid("G"),
    }))
    .unwrap();
    let done = rt.step(at(30)).unwrap();
    let waits = wait_results(&done);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::Completed);
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Closed);
    assert_eq!(model_threads(&done), vec!["R"]);
    assert_eq!(
        rt.inspect_thread(&tid("P")).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
    assert_eq!(done.next_wakeup, None);

    let _extra = assert_quiescent_same_tick(&mut rt, 30);
}

#[test]
fn external_close_of_parent_closes_subtree_parent_first_and_promotes_root() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);
    let begin = rt.step(at(10)).unwrap();
    let _p_model = enter_wait_on_g(&mut rt, &begin);

    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-p"),
        thread_id: tid("P"),
    }))
    .unwrap();
    let done = rt.step(at(30)).unwrap();
    let closed_order: Vec<ThreadId> = done
        .events
        .iter()
        .filter_map(|e| match &e.payload {
            RuntimeEventPayload::ThreadClosed => Some(e.thread_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(closed_order, vec![tid("P"), tid("G")]);
    let waits = wait_results(&done);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::Completed);
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Closed);
    assert_eq!(model_threads(&done), vec!["R"]);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 0);

    let _extra = assert_quiescent_same_tick(&mut rt, 30);
}

#[test]
fn larger_sub_pool_promotes_waiting_root_when_close_agent_frees_grandchild_slot() {
    let mut rt = Runtime::new(scheduling_config(1, 2), at(0)).unwrap();
    attach_three_layer(&mut rt);

    let begin = rt.step(at(10)).unwrap();
    assert_eq!(rt.inspect_graph().active_sub_runs, 2);
    let _g_model = model(&begin, "G");
    let p_model = enter_wait_on_g(&mut rt, &begin);
    reply_tool_calls(
        &mut rt,
        p_model,
        &[("c", "close_agent", json!({"thread_id": "G"}))],
    );

    let done = rt.step(at(30)).unwrap();
    let waits = wait_results(&done);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::Completed);
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Closed);
    assert!(
        model_threads(&done).iter().any(|id| id == "R"),
        "root must acquire the free main slot in the same step"
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
    assert_eq!(done.next_wakeup, None);

    let _extra = assert_quiescent_same_tick(&mut rt, 30);
}

#[test]
fn wait_deadline_at_closing_tick_keeps_timeout_semantics_and_still_promotes_root() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);
    let begin = rt.step(at(10)).unwrap();
    let p_model = enter_wait_on_g(&mut rt, &begin);
    reply_tool_calls(
        &mut rt,
        p_model,
        &[("c", "close_agent", json!({"thread_id": "G"}))],
    );

    let done = rt.step(at(70)).unwrap();
    let waits = wait_results(&done);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::TimedOut);
    assert!(waits[0].completed_targets.is_empty());
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Running);
    assert!(!waits[0].snapshots[0].ready);
    assert_eq!(
        rt.inspect_thread(&tid("G")).unwrap().status,
        ThreadStatus::Closed
    );
    assert!(
        model_threads(&done).iter().any(|id| id == "R"),
        "root must resume in the timeout tick with the timed-out WaitResult"
    );
    let r_model = model(&done, "R");
    let (wait_content, is_error) = tool_result_in_messages(&r_model.messages, "w");
    assert!(!is_error);
    assert_eq!(wait_content["status"], "timed_out");
    assert_eq!(done.next_wakeup, None);

    let _extra = assert_quiescent_same_tick(&mut rt, 70);
}

#[test]
fn aborting_waiting_root_keeps_aborted_wait_semantics_and_emits_no_model() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach_three_layer(&mut rt);
    let begin = rt.step(at(10)).unwrap();
    let _p_model = enter_wait_on_g(&mut rt, &begin);

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("abort-r"),
        thread_id: tid("R"),
        target: rt.control_target(&tid("R")).expect("active run target"),
        reason: Some("stop waiting".to_string()),
    }))
    .unwrap();
    let aborted = rt.step(at(30)).unwrap();
    let waits = wait_results(&aborted);
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0].status, WaitOutcomeStatus::Aborted);
    assert_eq!(waits[0].snapshots[0].status, ThreadStatus::Running);
    assert!(!model_threads(&aborted).iter().any(|id| id == "R"));
    assert!(aborted.operations.is_empty());
    let r_view = rt.inspect_thread(&tid("R")).unwrap();
    assert_eq!(r_view.status, ThreadStatus::Idle);
    assert_eq!(r_view.active_run_id, None);
    let (content, is_error) = tool_result_block(&r_view.transcript, "w");
    assert!(is_error);
    assert_eq!(content["code"], "aborted");
    assert_eq!(
        rt.inspect_thread(&tid("G")).unwrap().status,
        ThreadStatus::Running
    );

    let _extra = assert_quiescent_same_tick(&mut rt, 30);
}

#[test]
fn main_and_sub_slot_queues_stay_fifo_under_their_capacity_limits() {
    // Main-slot FIFO: prompt order Z then A, while deterministic thread order is A then Z.
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach(&mut rt, "Z-root", None);
    attach(&mut rt, "A-root", None);
    prompt(&mut rt, "Z-root");
    prompt(&mut rt, "A-root");
    let s10 = rt.step(at(10)).unwrap();
    assert_eq!(model_threads(&s10), vec!["Z-root"]);
    let z_model = model(&s10, "Z-root");
    let a_view = rt.inspect_thread(&tid("A-root")).unwrap();
    assert_eq!(a_view.status, ThreadStatus::Running);
    assert_eq!(a_view.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.checkpoint().main_slot_queue, vec![tid("A-root")]);

    reply_text(&mut rt, z_model, "done");
    let s20 = rt.step(at(20)).unwrap();
    assert_eq!(model_threads(&s20), vec!["A-root"]);
    assert_eq!(
        rt.inspect_thread(&tid("Z-root")).unwrap().status,
        ThreadStatus::Idle
    );
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert!(rt.checkpoint().main_slot_queue.is_empty());
    let _extra = assert_quiescent_same_tick(&mut rt, 20);

    // Sub-slot FIFO: prompt order Z-child then A-child while thread order is A then Z.
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach(&mut rt, "root", None);
    attach(&mut rt, "Z-child", Some("root"));
    attach(&mut rt, "A-child", Some("root"));
    prompt(&mut rt, "Z-child");
    prompt(&mut rt, "A-child");
    prompt(&mut rt, "root");
    let s10 = rt.step(at(10)).unwrap();
    assert_eq!(model_threads(&s10), vec!["Z-child", "root"]);
    let z_child_model = model(&s10, "Z-child");
    let a_child = rt.inspect_thread(&tid("A-child")).unwrap();
    assert_eq!(a_child.status, ThreadStatus::Running);
    assert_eq!(a_child.run_phase, Some(RunPhase::AwaitingSlot));
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert_eq!(rt.checkpoint().sub_slot_queue, vec![tid("A-child")]);

    reply_text(&mut rt, z_child_model, "done");
    let s20 = rt.step(at(20)).unwrap();
    assert_eq!(model_threads(&s20), vec!["A-child"]);
    assert_eq!(
        rt.inspect_thread(&tid("A-child")).unwrap().run_phase,
        Some(RunPhase::AwaitModel)
    );
    assert_eq!(rt.inspect_graph().active_sub_runs, 1);
    assert_eq!(rt.inspect_graph().active_main_runs, 1);
    assert!(rt.checkpoint().sub_slot_queue.is_empty());
    let _extra = assert_quiescent_same_tick(&mut rt, 20);
}

#[test]
fn closing_queued_waiter_cleans_persistent_queue_and_reports_step_output() {
    let mut rt = Runtime::new(scheduling_config(1, 1), at(0)).unwrap();
    attach(&mut rt, "Z-root", None);
    attach(&mut rt, "B-root", None);
    attach(&mut rt, "A-root", None);
    prompt(&mut rt, "Z-root");
    prompt(&mut rt, "B-root");
    prompt(&mut rt, "A-root");
    let s10 = rt.step(at(10)).unwrap();
    assert_eq!(
        rt.checkpoint().main_slot_queue,
        vec![tid("B-root"), tid("A-root")]
    );
    let z_model = model(&s10, "Z-root");

    rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
        command_id: CommandId::new("close-b"),
        thread_id: tid("B-root"),
    }))
    .unwrap();
    let closed = rt.step(at(15)).unwrap();
    assert!(closed.state_changed);
    assert_eq!(
        rt.inspect_thread(&tid("B-root")).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(rt.checkpoint().main_slot_queue, vec![tid("A-root")]);
    assert!(
        closed.events.iter().any(|e| e.thread_id == tid("B-root")
            && matches!(e.payload, RuntimeEventPayload::ThreadClosed))
    );
    assert!(closed.operations.is_empty());

    reply_text(&mut rt, z_model, "done");
    let s20 = rt.step(at(20)).unwrap();
    assert_eq!(model_threads(&s20), vec!["A-root"]);
    assert!(rt.checkpoint().main_slot_queue.is_empty());
    let _extra = assert_quiescent_same_tick(&mut rt, 20);
}

#[test]
fn approval_deadline_is_reported_as_next_wakeup_and_tick_is_idempotent() {
    let mut cfg = RuntimeConfig::new(SessionId::new("approval-sched")).with_tool(ToolSpec {
        name: "write_sample".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: None,
        metadata: BTreeMap::new(),
    });
    cfg.max_active_main_runs = 1;
    cfg.max_active_sub_runs = 1;
    let mut rt = Runtime::new(cfg, at(0)).unwrap();
    attach(&mut rt, "root", None);
    prompt(&mut rt, "root");

    let s10 = rt.step(at(10)).unwrap();
    let m10 = model(&s10, "root");
    reply_tool_calls(&mut rt, m10, &[("c", "write_sample", json!({"key": "a"}))]);
    let s20 = rt.step(at(20)).unwrap();
    let auth = match &s20.operations[0] {
        Operation::AuthorizeTool(a) => a.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };
    let decision = ToolAuthorizationDecision::require_approval(auth.raw_arguments.clone(), "v1")
        .unwrap()
        .with_approval_timeout_ms(50);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth.runtime_incarnation,
        auth.operation_id,
        auth.thread_id,
        auth.run_id,
        auth.step_id,
        auth.call_id,
        decision,
    ))
    .unwrap();
    let s30 = rt.step(at(30)).unwrap();
    assert_eq!(s30.next_wakeup, Some(at(80)));
    assert!(s30.operations.iter().any(|op| matches!(
        op,
        Operation::RequestApproval(r) if r.call_id == ToolCallId::new("c")
    )));
    assert_eq!(
        rt.inspect_thread(&tid("root")).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(rt.pending_approvals().len(), 1);
    let extra = assert_quiescent_same_tick(&mut rt, 30);
    assert_eq!(extra.next_wakeup, Some(at(80)));

    let expired = rt.step(at(80)).unwrap();
    assert!(rt.pending_approvals().is_empty());
    let root_view = rt.inspect_thread(&tid("root")).unwrap();
    let (content, is_error) = tool_result_block(&root_view.transcript, "c");
    assert!(is_error);
    assert_eq!(content["code"], "approval_expired");
    assert_eq!(
        expired.next_wakeup, None,
        "once the approval expires and the next model call is in flight, no timer remains"
    );
    assert_eq!(model_threads(&expired), vec!["root"]);
    let _extra = assert_quiescent_same_tick(&mut rt, 80);
}

#[test]
fn repeated_same_time_and_input_order_reproduces_dispatch_order_and_identifiers() {
    let (trace_a, checkpoint_a) = run_three_layer_close_trace();
    let (trace_b, checkpoint_b) = run_three_layer_close_trace();
    assert_eq!(trace_a, trace_b);
    assert_eq!(checkpoint_a, checkpoint_b);
    assert_eq!(
        model_threads(&trace_a[1]),
        vec!["P", "R"],
        "same input order must produce the same dispatch order"
    );
    assert!(
        trace_a[1]
            .operations
            .windows(2)
            .all(|pair| pair[0].operation_id() != pair[1].operation_id()),
        "dispatch identifiers must be unique within the step"
    );
    assert!(trace_a[2].operations.is_empty());
}
