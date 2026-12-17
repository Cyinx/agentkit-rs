use std::collections::BTreeMap;

use agentkit_runtime_core::{
    ApprovalDecision, ApprovalResolutionOutcome, AttachThreadSpec, CanonicalMessage,
    CloseThreadCommand, CommandId, CompactCommand, CompactionSummary, ContentBlock, CoreCheckpoint,
    DurabilityClass, EntryId, IgnoredResultReason, LogicalTime, MessageRole, ModelResponse,
    Operation, OperationKind, OperationResult, PromptCommand, RecoveryPolicy,
    ResolveApprovalCommand, RunOutcome, RunPhase, Runtime, RuntimeCommand, RuntimeConfig,
    RuntimeEventPayload, RuntimeIncarnation, SessionId, SideEffectStatus, TOOL_SPAWN_AGENT,
    TOOL_WAIT_AGENTS, ThreadId, ThreadStatus, ToolAuthorizationDecision, ToolAuthorizationMode,
    ToolCall, ToolCallId, ToolSpec, TranscriptEntry, TranscriptEntryKind, WaitCommand, WaitMode,
    WaitOutcomeStatus, WaitResult, jcs_canonicalize,
};
use serde_json::{Value, json};

fn read_tool(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn shared_write_tool(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        read_only: false,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }
}

fn seq_write_tool(name: &str) -> ToolSpec {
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

fn assert_zero_external_replay_ops(ops: &[Operation]) {
    for op in ops {
        assert!(
            !matches!(
                op,
                Operation::RunModel(_)
                    | Operation::AuthorizeTool(_)
                    | Operation::RunTool(_)
                    | Operation::CompactContext(_)
            ),
            "recover MUST NOT replay non-idempotent external work, emitted {op:?}"
        );
    }
}

fn extract_tool_results(
    transcript: &[TranscriptEntry],
) -> Vec<(ToolCallId, Value, bool, String, Option<String>)> {
    let mut out = Vec::new();
    for entry in transcript {
        if let TranscriptEntryKind::Message { message } = &entry.kind
            && message.role == MessageRole::Tool
        {
            for block in &message.content {
                if let ContentBlock::ToolResult {
                    call_id,
                    content,
                    is_error,
                    extra,
                } = block
                {
                    let se = extra
                        .get("side_effect_status")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let code = extra
                        .get("error_code")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    out.push((call_id.clone(), content.clone(), *is_error, se, code));
                }
            }
        }
    }
    out
}

/// The complete in-memory window of every thread, exactly what `Runtime::recover` expects as
/// `active_entries` (`view.transcript` of each thread; threads without a `leaf_id` have an
/// empty window).
fn collect_transcripts(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    let mut map = BTreeMap::new();
    for t in rt.inspect_graph().threads {
        if let Some(view) = rt.inspect_thread(&t.thread_id) {
            map.insert(t.thread_id, view.transcript);
        }
    }
    map
}

/// Pins that a `CoreCheckpoint` survives the public JCS + serde round trip unchanged, which is
/// how a real host carries it across a restart.
fn roundtrip_checkpoint(checkpoint: &CoreCheckpoint) -> CoreCheckpoint {
    let jcs = jcs_canonicalize(checkpoint).expect("JCS serialize checkpoint");
    CoreCheckpoint::from_json_str(&jcs).expect("reparse committed checkpoint")
}

fn find_model(
    ops: &[Operation],
    tid: &ThreadId,
) -> Option<agentkit_runtime_core::RunModelOperation> {
    ops.iter().find_map(|op| match op {
        Operation::RunModel(m) if &m.thread_id == tid => Some(m.clone()),
        _ => None,
    })
}

fn find_auths(
    ops: &[Operation],
    tid: &ThreadId,
) -> Vec<agentkit_runtime_core::AuthorizeToolOperation> {
    ops.iter()
        .filter_map(|op| match op {
            Operation::AuthorizeTool(a) if &a.thread_id == tid => Some(a.clone()),
            _ => None,
        })
        .collect()
}

fn find_run_tools(
    ops: &[Operation],
    tid: &ThreadId,
) -> Vec<agentkit_runtime_core::RunToolOperation> {
    ops.iter()
        .filter_map(|op| match op {
            Operation::RunTool(t) if &t.thread_id == tid => Some(t.clone()),
            _ => None,
        })
        .collect()
}

fn find_approvals(
    ops: &[Operation],
    tid: &ThreadId,
) -> Vec<agentkit_runtime_core::RequestApprovalOperation> {
    ops.iter()
        .filter_map(|op| match op {
            Operation::RequestApproval(r) if &r.thread_id == tid => Some(r.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn recover_increments_incarnation_preserves_all_monotonic_counters_and_forbids_external_replay() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-counters-monotonic"));
    config.enable_collab_tools = true;
    config.tools = vec![seq_write_tool("write_file")];
    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");

    // Drive one prompt + spawn a child so all 5 monotonic ID counters advance beyond 1.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "spawn helper",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(20)).expect("s1");
    let m1 = find_model(&s1.operations, &root).expect("m1");
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c-spawn"),
            name: TOOL_SPAWN_AGENT.to_string(),
            arguments: json!({"mode": "fresh"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model spawn");
    let s2 = rt.step(LogicalTime::from_millis(30)).expect("s2");
    // v0.2 spawn_agent is synchronous: the child thread is created inside the spawn step.
    assert!(
        s2.new_threads
            .iter()
            .any(|h| h.parent_thread_id.as_ref() == Some(&root)),
        "spawned child must appear in StepOutput::new_threads of the spawn step"
    );
    let m2 = find_model(&s2.operations, &root).expect("m2 in flight");

    // Capture counters right before crash while m2 is in-flight.
    let pre_checkpoint = rt.checkpoint();
    let pre_counters = pre_checkpoint.counters.clone();
    assert!(pre_counters.next_operation_id > 1);
    assert!(pre_counters.next_run_id > 1);
    assert!(pre_counters.next_step_id > 1);
    assert!(pre_counters.next_entry_id > 1);
    assert!(pre_counters.next_thread_seq > 1);

    // Recover 1 (Incarnation 1 -> 2): active RunModel interrupted with None, zero replay.
    let active_entries = collect_transcripts(&rt);
    let (mut rt2, out2) = Runtime::recover(
        config.clone(),
        pre_checkpoint,
        active_entries,
        LogicalTime::from_millis(40),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover 1->2");
    assert_zero_external_replay_ops(&out2.operations);
    assert!(
        out2.state_changed,
        "recovery must always report state_changed == true"
    );
    assert_eq!(out2.next_wakeup, None);
    assert_eq!(
        rt2.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(2)
    );
    assert_eq!(
        rt2.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(
        rt2.inspect_thread(&root).unwrap().last_run_outcome,
        Some(RunOutcome::Interrupted {
            reason: "interrupted during runtime recovery".to_string(),
            side_effect_status: SideEffectStatus::None,
        })
    );
    assert!(out2.events.iter().any(|ev| {
        ev.runtime_incarnation == RuntimeIncarnation(2)
            && matches!(
                &ev.payload,
                RuntimeEventPayload::RunSettled {
                    outcome: RunOutcome::Interrupted { .. },
                    ..
                }
            )
    }));

    let checkpoint2 = rt2.checkpoint();
    assert!(checkpoint2.counters.next_operation_id >= pre_counters.next_operation_id);
    assert!(checkpoint2.counters.next_run_id >= pre_counters.next_run_id);
    assert!(checkpoint2.counters.next_step_id >= pre_counters.next_step_id);
    assert!(checkpoint2.counters.next_entry_id >= pre_counters.next_entry_id);
    assert!(checkpoint2.counters.next_thread_seq >= pre_counters.next_thread_seq);

    // Recover 2 (Incarnation 2 -> 3) and start a new Prompt + Spawn -> all newly allocated IDs
    // MUST be strictly >= pre_counters (never rolling back or colliding!).
    let active_entries2 = collect_transcripts(&rt2);
    let (mut rt3, out3) = Runtime::recover(
        config,
        checkpoint2,
        active_entries2,
        LogicalTime::from_millis(50),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover 2->3");
    assert_zero_external_replay_ops(&out3.operations);
    assert_eq!(
        rt3.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(3)
    );

    rt3.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-post-recover"),
        root.clone(),
        "continue after two restarts",
    )))
    .expect("admit post-recover prompt from Errored");
    let s3 = rt3.step(LogicalTime::from_millis(60)).expect("s3");
    let m3 = find_model(&s3.operations, &root).expect("m3");

    assert_eq!(m3.runtime_incarnation, RuntimeIncarnation(3));
    assert!(m3.operation_id.0 >= pre_counters.next_operation_id);
    assert!(m3.run_id.0 >= pre_counters.next_run_id);
    assert!(m3.step_id.0 >= pre_counters.next_step_id);
    assert!(rt3.inspect_thread(&root).unwrap().leaf_id.unwrap().0 >= pre_counters.next_entry_id);

    // Spawn a second child after recovery -> must get a strictly newer unique child ThreadId.
    rt3.ingest_result(OperationResult::model_ok(
        m3.runtime_incarnation,
        m3.operation_id,
        root.clone(),
        m3.run_id,
        m3.step_id,
        m3.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("c-spawn-2"),
            name: TOOL_SPAWN_AGENT.to_string(),
            arguments: json!({"mode": "fresh"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model spawn 2");
    let s4 = rt3.step(LogicalTime::from_millis(70)).expect("s4");
    let new_child = s4
        .new_threads
        .iter()
        .find(|h| h.parent_thread_id.as_ref() == Some(&root))
        .map(|h| h.thread_id.clone())
        .expect("second child spawned");
    assert_eq!(new_child, ThreadId::new("root/child-2"));

    // Late m2 from incarnation 1 must be ignored diagnostically on rt2, as a pure no-op tick.
    rt2.ingest_result(OperationResult::model_ok(
        m2.runtime_incarnation,
        m2.operation_id,
        root.clone(),
        m2.run_id,
        m2.step_id,
        m2.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "late")),
    ))
    .expect("stale incarnation race accepted");
    let stale_step = rt2.step(LogicalTime::from_millis(45)).expect("stale step");
    assert!(
        !stale_step.state_changed,
        "a tick whose only output is a Diagnostic ignored-stale event is a pure no-op"
    );
    assert!(stale_step.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                &ev.payload,
                RuntimeEventPayload::IgnoredOperationResult {
                    operation_kind: OperationKind::RunModel,
                    result_incarnation: RuntimeIncarnation(1),
                    reason: IgnoredResultReason::StaleIncarnation,
                    ..
                }
            )
    }));
}

#[test]
fn waiting_approval_dual_branch_quiescent_preserved_expired_policy_and_slot_pool_collision() {
    // --- Branch 1a: Purely quiescent WaitingApproval (Sequential 2-call batch) ---
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-dual"));
    config.tools = vec![seq_write_tool("deploy"), seq_write_tool("notify")];
    config.max_active_main_runs = 1;
    config.run_timeout_ms = Some(10_000);
    config.default_approval_timeout_ms = Some(60_000);

    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(100)).expect("rt");
    let root = ThreadId::new("root");
    let other_root = ThreadId::new("root-2");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach root");
    rt.attach_thread(AttachThreadSpec::new(other_root.clone()))
        .expect("attach root-2");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-deploy"),
        root.clone(),
        "deploy then notify",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let m1 = find_model(&s1.operations, &root).expect("m1");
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
                call_id: ToolCallId::new("call-deploy"),
                name: "deploy".to_string(),
                arguments: json!({"env": "prod", "ver": "1.2"}),
                extra: BTreeMap::new(),
            },
            ToolCall {
                call_id: ToolCallId::new("call-notify"),
                name: "notify".to_string(),
                arguments: json!({"channel": "ops"}),
                extra: BTreeMap::new(),
            },
        ]),
    ))
    .expect("m1 ok");
    let s2 = rt.step(LogicalTime::from_millis(120)).expect("s2");
    let a1 = find_auths(&s2.operations, &root).remove(0);

    // Authorize returns RequireApproval with canonicalized args & frozen hash.
    let req_decision = ToolAuthorizationDecision::require_approval(
        json!({"ver": "1.2", "env": "prod"}),
        "deploy-pol-v1",
    )
    .expect("require_approval")
    .with_target_scope("cluster:prod")
    .with_approval_timeout_ms(50_000);
    let expected_hash = match &req_decision {
        ToolAuthorizationDecision::RequireApproval { args_hash, .. } => args_hash.clone(),
        _ => unreachable!(),
    };
    rt.ingest_result(OperationResult::authorize_tool_ok(
        a1.runtime_incarnation,
        a1.operation_id,
        root.clone(),
        a1.run_id,
        a1.step_id,
        a1.call_id,
        req_decision,
    ))
    .expect("auth ok");
    // v0.2 has no WAL barrier: RequestApproval is emitted in the same step as the authorize
    // result (approval_deadline = 150 + 50_000 = 50_150).
    let s3 = rt.step(LogicalTime::from_millis(150)).expect("s3");
    let orig_appr_op = find_approvals(&s3.operations, &root).remove(0);
    assert_eq!(
        orig_appr_op.approval_deadline,
        LogicalTime::from_millis(50_150)
    );
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Recover from a JCS-roundtripped checkpoint at t = 20_000 (< 50_150).
    let (mut restored, restore_out) = Runtime::recover(
        config.clone(),
        roundtrip_checkpoint(&rt.checkpoint()),
        collect_transcripts(&rt),
        LogicalTime::from_millis(20_000),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover quiescent WaitingApproval");
    assert_zero_external_replay_ops(&restore_out.operations);
    assert!(restore_out.state_changed);
    assert_eq!(
        restored.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(2)
    );
    assert_eq!(
        restored.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(restored.inspect_graph().active_main_runs, 0);
    // Recovered runs hold no slot and slot queues start empty; the next step re-grants slots.
    let restored_cp = restored.checkpoint();
    assert!(restored_cp.main_slot_queue.is_empty());
    assert!(restored_cp.sub_slot_queue.is_empty());
    assert_eq!(
        restored
            .inspect_thread(&root)
            .unwrap()
            .pending_approvals
            .len(),
        1
    );
    assert_eq!(
        restore_out.next_wakeup,
        Some(LogicalTime::from_millis(50_150))
    );

    let re_emitted_approvals = find_approvals(&restore_out.operations, &root);
    assert_eq!(re_emitted_approvals.len(), 1);
    let new_appr = &re_emitted_approvals[0];
    assert_eq!(new_appr.runtime_incarnation, RuntimeIncarnation(2));
    assert_ne!(new_appr.operation_id, orig_appr_op.operation_id);
    assert_eq!(new_appr.call_id, ToolCallId::new("call-deploy"));
    assert_eq!(new_appr.args_hash, expected_hash);
    assert_eq!(new_appr.policy_version, "deploy-pol-v1");
    assert_eq!(new_appr.target_scope.as_deref(), Some("cluster:prod"));
    assert_eq!(new_appr.approval_deadline, LogicalTime::from_millis(50_150));
    assert!(restore_out.events.iter().any(|ev| matches!(
        &ev.payload,
        RuntimeEventPayload::ApprovalRequested {
            operation_id,
            call_id,
            args_hash,
            ..
        } if *operation_id == new_appr.operation_id
            && *call_id == ToolCallId::new("call-deploy")
            && args_hash == &expected_hash
    )));

    // Cross-seam collision: Fill the single main run slot with `root-2` BEFORE approving `root`!
    restored
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-fill-slot"),
            other_root.clone(),
            "occupy main slot",
        )))
        .expect("prompt root-2");
    let sr1 = restored
        .step(LogicalTime::from_millis(20_100))
        .expect("sr1");
    let m_other = find_model(&sr1.operations, &other_root).expect("root-2 model");
    assert_eq!(restored.inspect_graph().active_main_runs, 1);

    // Stale incarnation-1 ResolveApproval MUST be synchronously rejected.
    let stale_err = restored
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cmd-stale-appr"),
            thread_id: root.clone(),
            runtime_incarnation: RuntimeIncarnation(1),
            operation_id: orig_appr_op.operation_id,
            call_id: ToolCallId::new("call-deploy"),
            args_hash: expected_hash.clone(),
            policy_version: "deploy-pol-v1".to_string(),
            decision: ApprovalDecision::Approve,
            reason: None,
        }))
        .expect_err("stale incarnation resolve must fail");
    assert_eq!(stale_err.code(), "stale_runtime_incarnation");

    // Valid incarnation-2 ResolveApproval(Approve) enters AwaitingSlot cleanly while slot is full!
    restored
        .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
            command_id: CommandId::new("cmd-approve-v2"),
            thread_id: root.clone(),
            runtime_incarnation: RuntimeIncarnation(2),
            operation_id: new_appr.operation_id,
            call_id: ToolCallId::new("call-deploy"),
            args_hash: expected_hash.clone(),
            policy_version: "deploy-pol-v1".to_string(),
            decision: ApprovalDecision::Approve,
            reason: Some("approved after restart".to_string()),
        }))
        .expect("admit approve");
    let sr2 = restored
        .step(LogicalTime::from_millis(20_200))
        .expect("sr2");
    assert_eq!(
        restored.inspect_thread(&root).unwrap().status,
        ThreadStatus::Running
    );
    assert_eq!(
        restored.inspect_thread(&root).unwrap().run_phase,
        Some(RunPhase::AwaitingSlot)
    );
    assert!(find_run_tools(&sr2.operations, &root).is_empty());
    assert!(
        find_auths(&sr2.operations, &root).is_empty(),
        "an approval preserved across recovery is never authorized a second time: {:?}",
        sr2.operations
    );

    // Complete `root-2` -> `root` acquires the freed slot and runs `deploy` with frozen args
    // (zero re-authorization!) in the SAME step: v0.2 has no WAL barrier between the approval
    // resolution and the RunTool dispatch.
    restored
        .ingest_result(OperationResult::model_ok(
            m_other.runtime_incarnation,
            m_other.operation_id,
            other_root.clone(),
            m_other.run_id,
            m_other.step_id,
            m_other.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "other done",
            )),
        ))
        .expect("other done");
    let sr3 = restored
        .step(LogicalTime::from_millis(20_300))
        .expect("sr3");
    let deploy_ops = find_run_tools(&sr3.operations, &root);
    assert_eq!(deploy_ops.len(), 1);
    assert_eq!(deploy_ops[0].call_id, ToolCallId::new("call-deploy"));
    assert_eq!(
        find_auths(&sr3.operations, &root)
            .iter()
            .filter(|op| op.call_id == ToolCallId::new("call-deploy"))
            .count(),
        0,
        "`deploy` must run on the approval granted before the crash, not on a new authorization"
    );
    assert_eq!(
        deploy_ops[0].canonical_arguments,
        json!({"env": "prod", "ver": "1.2"})
    );
    assert_eq!(deploy_ops[0].runtime_incarnation, RuntimeIncarnation(2));

    // Complete deploy -> next sequential item `call-notify` authorizes!
    restored
        .ingest_result(OperationResult::tool_ok(
            deploy_ops[0].runtime_incarnation,
            deploy_ops[0].operation_id,
            root.clone(),
            deploy_ops[0].run_id,
            deploy_ops[0].step_id,
            deploy_ops[0].call_id.clone(),
            json!({"deployed": true}),
        ))
        .expect("deploy ok");
    let sr4 = restored
        .step(LogicalTime::from_millis(20_320))
        .expect("sr4");
    let auth_notify = find_auths(&sr4.operations, &root).remove(0);
    assert_eq!(auth_notify.call_id, ToolCallId::new("call-notify"));

    // --- Branch 1b: Exact deadline (now == approval_deadline) AND RecoveryPolicy::ExpireApprovals ---
    for (label, restore_time, policy) in [
        (
            "exact_deadline",
            LogicalTime::from_millis(50_150),
            RecoveryPolicy::PreserveValidApprovals,
        ),
        (
            "policy_expire_approvals",
            LogicalTime::from_millis(20_000),
            RecoveryPolicy::ExpireApprovals,
        ),
    ] {
        let (exp_rt, exp_out) = Runtime::recover(
            config.clone(),
            roundtrip_checkpoint(&rt.checkpoint()),
            collect_transcripts(&rt),
            restore_time,
            policy,
        )
        .expect("recover expired approval");
        assert_zero_external_replay_ops(&exp_out.operations);
        assert!(
            find_approvals(&exp_out.operations, &root).is_empty(),
            "{label}: expired approval must not re-emit RequestApproval"
        );
        let view = exp_rt.inspect_thread(&root).unwrap();
        assert_eq!(view.status, ThreadStatus::Errored, "{label}");
        assert!(view.pending_approvals.is_empty(), "{label}");
        assert!(
            matches!(
                view.last_run_outcome,
                Some(RunOutcome::Interrupted {
                    side_effect_status: SideEffectStatus::None,
                    ..
                })
            ),
            "{label}: expected Interrupted(None), got {:?}",
            view.last_run_outcome
        );
        assert!(
            exp_out.events.iter().any(|ev| matches!(
                &ev.payload,
                RuntimeEventPayload::ApprovalResolved {
                    outcome: ApprovalResolutionOutcome::Expired,
                    ..
                }
            )),
            "{label}: must emit ApprovalResolved(Expired)"
        );
        let results = extract_tool_results(&view.transcript);
        assert_eq!(results.len(), 2, "{label}: both sequential calls paired");
        assert_eq!(results[0].0, ToolCallId::new("call-deploy"));
        assert_eq!(results[0].3, "none");
        assert_eq!(results[0].4.as_deref(), Some("approval_expired"));
        assert_eq!(results[1].0, ToolCallId::new("call-notify"));
        assert_eq!(results[1].3, "none");
        assert_eq!(results[1].4.as_deref(), Some("interrupted"));
    }

    // --- Branch 2: Half-crashed all-shared mixed batch -> NEVER half-crashed/half-approval! ---
    {
        let mut shared_cfg = RuntimeConfig::new(SessionId::new("sess-half-crashed-mixed"));
        shared_cfg.tools = vec![shared_write_tool("tool_a"), shared_write_tool("tool_b")];
        let mut srt = Runtime::new(shared_cfg.clone(), LogicalTime::from_millis(0)).expect("rt");
        let tid = ThreadId::new("root");
        srt.attach_thread(AttachThreadSpec::new(tid.clone()))
            .expect("attach");
        srt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-mix"),
            tid.clone(),
            "run shared batch",
        )))
        .expect("prompt");
        let s1 = srt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &tid).expect("m1");
        srt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            tid.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![
                ToolCall {
                    call_id: ToolCallId::new("c-run"),
                    name: "tool_a".to_string(),
                    arguments: json!({"k": 1}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c-appr"),
                    name: "tool_b".to_string(),
                    arguments: json!({"k": 2}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("m1 ok");
        let s2 = srt.step(LogicalTime::from_millis(20)).expect("s2");
        let auths = find_auths(&s2.operations, &tid);
        assert_eq!(auths.len(), 2);

        // Sub-case 2A: c-run is STILL Authorizing while c-appr already got RequireApproval!
        srt.ingest_result(OperationResult::authorize_tool_ok(
            auths[1].runtime_incarnation,
            auths[1].operation_id,
            tid.clone(),
            auths[1].run_id,
            auths[1].step_id,
            auths[1].call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"k": 2}), "pol-v1")
                .unwrap()
                .with_approval_timeout_ms(60_000),
        ))
        .expect("auth c-appr");
        let s3 = srt.step(LogicalTime::from_millis(30)).expect("s3");
        assert_eq!(find_approvals(&s3.operations, &tid).len(), 1);
        let (r_auth, out_auth) = Runtime::recover(
            shared_cfg.clone(),
            srt.checkpoint(),
            collect_transcripts(&srt),
            LogicalTime::from_millis(40),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover half-authorizing mixed batch");
        assert_zero_external_replay_ops(&out_auth.operations);
        assert!(find_approvals(&out_auth.operations, &tid).is_empty());
        let v_auth = r_auth.inspect_thread(&tid).unwrap();
        assert_eq!(v_auth.status, ThreadStatus::Errored);
        assert!(v_auth.pending_approvals.is_empty());
        assert!(matches!(
            v_auth.last_run_outcome,
            Some(RunOutcome::Interrupted {
                side_effect_status: SideEffectStatus::None,
                ..
            })
        ));
        let res_auth = extract_tool_results(&v_auth.transcript);
        assert_eq!(res_auth.len(), 2);
        assert_eq!(res_auth[0].0, ToolCallId::new("c-run"));
        assert_eq!(res_auth[0].3, "none");
        assert_eq!(res_auth[0].4.as_deref(), Some("interrupted"));
        assert_eq!(res_auth[1].0, ToolCallId::new("c-appr"));
        assert_eq!(res_auth[1].3, "none");
        assert_eq!(res_auth[1].4.as_deref(), Some("interrupted"));

        // Sub-case 2B: Now c-run gets Allow -> RunTool in flight while c-appr is AwaitingApproval!
        srt.ingest_result(OperationResult::authorize_tool_ok(
            auths[0].runtime_incarnation,
            auths[0].operation_id,
            tid.clone(),
            auths[0].run_id,
            auths[0].step_id,
            auths[0].call_id.clone(),
            ToolAuthorizationDecision::allow(json!({"k": 1})).unwrap(),
        ))
        .expect("auth c-run");
        let s4 = srt.step(LogicalTime::from_millis(50)).expect("s4");
        assert_eq!(find_run_tools(&s4.operations, &tid).len(), 1);
        assert_eq!(srt.pending_approvals().len(), 1);

        // Crash right now (c-run is Running, c-appr is AwaitingApproval)!
        let (r_mix, out_mix) = Runtime::recover(
            shared_cfg,
            srt.checkpoint(),
            collect_transcripts(&srt),
            LogicalTime::from_millis(70),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover half-crashed shared batch");
        assert_zero_external_replay_ops(&out_mix.operations);
        assert!(
            find_approvals(&out_mix.operations, &tid).is_empty(),
            "half-crashed shared batch MUST NOT preserve sibling pending approval"
        );
        let v_mix = r_mix.inspect_thread(&tid).unwrap();
        assert_eq!(v_mix.status, ThreadStatus::Errored);
        assert!(v_mix.pending_approvals.is_empty());
        assert!(matches!(
            v_mix.last_run_outcome,
            Some(RunOutcome::Interrupted {
                side_effect_status: SideEffectStatus::Unknown,
                ..
            })
        ));
        let res_mix = extract_tool_results(&v_mix.transcript);
        assert_eq!(res_mix.len(), 2);
        assert_eq!(res_mix[0].0, ToolCallId::new("c-run"));
        assert_eq!(res_mix[0].3, "unknown");
        assert_eq!(res_mix[0].4.as_deref(), Some("interrupted"));
        assert_eq!(res_mix[1].0, ToolCallId::new("c-appr"));
        assert_eq!(res_mix[1].3, "none");
        assert_eq!(res_mix[1].4.as_deref(), Some("interrupted"));
    }

    // --- Branch 1c: Shared multi-approval batch with 1 expired + 1 still-valid approval ---
    {
        let mut multi_cfg = RuntimeConfig::new(SessionId::new("sess-partial-expiry-shared"));
        multi_cfg.tools = vec![shared_write_tool("op_short"), shared_write_tool("op_long")];
        let mut mrt = Runtime::new(multi_cfg.clone(), LogicalTime::from_millis(0)).expect("rt");
        let tid = ThreadId::new("root");
        mrt.attach_thread(AttachThreadSpec::new(tid.clone()))
            .expect("attach");
        mrt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-multi"),
            tid.clone(),
            "two approvals",
        )))
        .expect("prompt");
        let s1 = mrt.step(LogicalTime::from_millis(100)).expect("s1");
        let m1 = find_model(&s1.operations, &tid).expect("m1");
        mrt.ingest_result(OperationResult::model_ok(
            m1.runtime_incarnation,
            m1.operation_id,
            tid.clone(),
            m1.run_id,
            m1.step_id,
            m1.attempt,
            false,
            assistant_tool_calls(vec![
                ToolCall {
                    call_id: ToolCallId::new("c-short"),
                    name: "op_short".to_string(),
                    arguments: json!({"id": 1}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c-long"),
                    name: "op_long".to_string(),
                    arguments: json!({"id": 2}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("m1 ok");
        let s2 = mrt.step(LogicalTime::from_millis(100)).expect("s2");
        let auths = find_auths(&s2.operations, &tid);
        mrt.ingest_result(OperationResult::authorize_tool_ok(
            auths[0].runtime_incarnation,
            auths[0].operation_id,
            tid.clone(),
            auths[0].run_id,
            auths[0].step_id,
            auths[0].call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"id": 1}), "pol-short")
                .unwrap()
                .with_approval_timeout_ms(500), // deadline = 600
        ))
        .expect("auth short");
        mrt.ingest_result(OperationResult::authorize_tool_ok(
            auths[1].runtime_incarnation,
            auths[1].operation_id,
            tid.clone(),
            auths[1].run_id,
            auths[1].step_id,
            auths[1].call_id.clone(),
            ToolAuthorizationDecision::require_approval(json!({"id": 2}), "pol-long")
                .unwrap()
                .with_approval_timeout_ms(5_000), // deadline = 5100
        ))
        .expect("auth long");
        let s3 = mrt.step(LogicalTime::from_millis(100)).expect("s3");
        assert_eq!(find_approvals(&s3.operations, &tid).len(), 2);
        assert_eq!(mrt.pending_approvals().len(), 2);

        // Recover at t = 600 (exact deadline for c-short, still valid for c-long):
        let (r_part, out_part) = Runtime::recover(
            multi_cfg,
            mrt.checkpoint(),
            collect_transcripts(&mrt),
            LogicalTime::from_millis(600),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover partial expiry");
        assert_zero_external_replay_ops(&out_part.operations);
        assert_eq!(
            r_part.inspect_thread(&tid).unwrap().status,
            ThreadStatus::WaitingApproval
        );
        let preserved = find_approvals(&out_part.operations, &tid);
        assert_eq!(preserved.len(), 1);
        assert_eq!(preserved[0].call_id, ToolCallId::new("c-long"));
        assert_eq!(
            preserved[0].approval_deadline,
            LogicalTime::from_millis(5_100)
        );
        assert_eq!(out_part.next_wakeup, Some(LogicalTime::from_millis(5_100)));
        assert!(out_part.events.iter().any(|ev| matches!(
            &ev.payload,
            RuntimeEventPayload::ApprovalResolved {
                call_id,
                outcome: ApprovalResolutionOutcome::Expired,
                ..
            } if *call_id == ToolCallId::new("c-short")
        )));
    }
}

#[test]
fn multi_agent_and_interrupted_compaction_recovery_invariants() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-multi-compact-recover"));
    config.enable_collab_tools = true;
    config.tools = vec![read_tool("read_file"), seq_write_tool("danger")];
    config.compaction_policy.keep_recent_messages = 1;
    config.default_approval_timeout_ms = Some(60_000);

    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("rt");
    let root = ThreadId::new("root");
    let c_model_active = ThreadId::new("root/child-model-active");
    let c_tool_active = ThreadId::new("root/child-tool-active");
    let c_appr = ThreadId::new("root/child-appr");
    let c_compact = ThreadId::new("root/child-compact");
    let c_compact_sub = ThreadId::new("root/child-compact/sub");

    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("root");
    for (tid, parent) in [
        (&c_model_active, &root),
        (&c_tool_active, &root),
        (&c_appr, &root),
        (&c_compact, &root),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone());
        spec.parent_thread_id = Some(parent.clone());
        rt.attach_thread(spec).expect("attach child");
    }
    let mut sub_spec = AttachThreadSpec::new(c_compact_sub.clone());
    sub_spec.parent_thread_id = Some(c_compact.clone());
    rt.attach_thread(sub_spec).expect("attach sub");

    // 1. Seed c_compact with 2 completed messages + 1 background ChildNotice, then start
    //    Compaction and queue 2 Prompts while Compacting!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-cc-1"),
        c_compact.clone(),
        "seed history",
    )))
    .expect("p cc");
    let s = rt.step(LogicalTime::from_millis(20)).expect("s");
    let m_cc = find_model(&s.operations, &c_compact).expect("m_cc");
    rt.ingest_result(OperationResult::model_ok(
        m_cc.runtime_incarnation,
        m_cc.operation_id,
        c_compact.clone(),
        m_cc.run_id,
        m_cc.step_id,
        m_cc.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "seeded")),
    ))
    .expect("cc settled");
    rt.step(LogicalTime::from_millis(30)).expect("s");

    // Run c_compact_sub to settle so a ChildNotice queues on c_compact!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-sub-notice"),
        c_compact_sub.clone(),
        "sub work",
    )))
    .expect("p sub");
    let s = rt.step(LogicalTime::from_millis(40)).expect("s");
    let m_sub = find_model(&s.operations, &c_compact_sub).expect("m_sub");
    rt.ingest_result(OperationResult::model_ok(
        m_sub.runtime_incarnation,
        m_sub.operation_id,
        c_compact_sub.clone(),
        m_sub.run_id,
        m_sub.step_id,
        m_sub.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(
            MessageRole::Assistant,
            "retained sub notice payload",
        )),
    ))
    .expect("sub settled");
    rt.step(LogicalTime::from_millis(50)).expect("s");
    assert_eq!(
        rt.inspect_thread(&c_compact)
            .unwrap()
            .pending_child_notices
            .len(),
        1
    );

    // Start manual compaction on c_compact and queue 2 Prompts.
    rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
        command_id: CommandId::new("cmd-compact-start"),
        thread_id: c_compact.clone(),
    }))
    .expect("compact");
    let s_comp = rt.step(LogicalTime::from_millis(60)).expect("s_comp");
    let comp_op = s_comp
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::CompactContext(c) => Some(c.clone()),
            _ => None,
        })
        .expect("CompactContext op");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-queued-p1"),
        c_compact.clone(),
        "queued prompt 1",
    )))
    .expect("q1");
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-queued-p2"),
        c_compact.clone(),
        "queued prompt 2",
    )))
    .expect("q2");
    rt.step(LogicalTime::from_millis(70)).expect("s");
    assert_eq!(
        rt.inspect_thread(&c_compact).unwrap().status,
        ThreadStatus::Compacting
    );

    // 2. Drive c_model_active into Running(AwaitModel), c_tool_active into an in-flight
    //    RunTool, and c_appr into a purely quiescent WaitingApproval!
    for (tid, cmd_id, text) in [
        (&c_model_active, "p-ma", "model active"),
        (&c_tool_active, "p-ta", "tool active"),
        (&c_appr, "p-appr", "approval child"),
    ] {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(cmd_id),
            tid.clone(),
            text,
        )))
        .expect("prompt child");
    }
    let s = rt.step(LogicalTime::from_millis(80)).expect("s");
    // Left deliberately unanswered below: c_model_active crashes with this RunModel in flight.
    find_model(&s.operations, &c_model_active).expect("m_model");
    let m_tool = find_model(&s.operations, &c_tool_active).expect("m_tool");
    let m_appr = find_model(&s.operations, &c_appr).expect("m_appr");
    // Leave m_model unanswered: c_model_active crashes with a RunModel in flight.
    rt.ingest_result(OperationResult::model_ok(
        m_tool.runtime_incarnation,
        m_tool.operation_id,
        c_tool_active.clone(),
        m_tool.run_id,
        m_tool.step_id,
        m_tool.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("tool-call"),
            name: "read_file".to_string(),
            arguments: json!({"path": "x"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m_tool ok");
    rt.ingest_result(OperationResult::model_ok(
        m_appr.runtime_incarnation,
        m_appr.operation_id,
        c_appr.clone(),
        m_appr.run_id,
        m_appr.step_id,
        m_appr.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("child-danger-call"),
            name: "danger".to_string(),
            arguments: json!({"op": "rm"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m_appr ok");
    let s = rt.step(LogicalTime::from_millis(90)).expect("s");
    let a_tool = find_auths(&s.operations, &c_tool_active).remove(0);
    let a_appr = find_auths(&s.operations, &c_appr).remove(0);
    rt.ingest_result(OperationResult::authorize_tool_ok(
        a_tool.runtime_incarnation,
        a_tool.operation_id,
        c_tool_active.clone(),
        a_tool.run_id,
        a_tool.step_id,
        a_tool.call_id,
        ToolAuthorizationDecision::allow(json!({"path": "x"})).unwrap(),
    ))
    .expect("auth tool child");
    rt.ingest_result(OperationResult::authorize_tool_ok(
        a_appr.runtime_incarnation,
        a_appr.operation_id,
        c_appr.clone(),
        a_appr.run_id,
        a_appr.step_id,
        a_appr.call_id,
        ToolAuthorizationDecision::require_approval(json!({"op": "rm"}), "child-pol-v1")
            .unwrap()
            .with_approval_timeout_ms(60_000),
    ))
    .expect("auth child appr");
    let s = rt.step(LogicalTime::from_millis(100)).expect("s");
    assert_eq!(find_run_tools(&s.operations, &c_tool_active).len(), 1);
    let appr_op = find_approvals(&s.operations, &c_appr).remove(0);
    assert_eq!(appr_op.approval_deadline, LogicalTime::from_millis(60_100));
    assert_eq!(
        rt.inspect_thread(&c_appr).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // 3. Drive the root parent into WaitingAgents via the built-in `wait_agents` ToolCall!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-root-wait"),
        root.clone(),
        "wait on all three children",
    )))
    .expect("root prompt");
    let s = rt.step(LogicalTime::from_millis(120)).expect("s");
    let m_root = find_model(&s.operations, &root).expect("m_root");
    let orig_wait_call_id = ToolCallId::new("call-wait-orig-77");
    rt.ingest_result(OperationResult::model_ok(
        m_root.runtime_incarnation,
        m_root.operation_id,
        root.clone(),
        m_root.run_id,
        m_root.step_id,
        m_root.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: orig_wait_call_id.clone(),
            name: TOOL_WAIT_AGENTS.to_string(),
            arguments: json!({
                "targets": [
                    c_model_active.as_str(),
                    c_tool_active.as_str(),
                    c_appr.as_str(),
                ],
                "mode": "all",
                "timeout_ms": 90_000
            }),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m_root wait");
    rt.step(LogicalTime::from_millis(130)).expect("s");
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // 4. Recover the whole multi-agent graph. v0.2 has ONE semantics for every thread: a child
    //    with an active run recovers to Errored, and only a quiescent WaitingApproval survives.
    let (mut restored, restore_out) = Runtime::recover(
        config,
        rt.checkpoint(),
        collect_transcripts(&rt),
        LogicalTime::from_millis(500),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover multi-agent graph");
    assert_zero_external_replay_ops(&restore_out.operations);
    assert!(restore_out.state_changed);

    // Verify child statuses:
    assert_eq!(
        restored.inspect_thread(&c_model_active).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(
        restored
            .inspect_thread(&c_model_active)
            .unwrap()
            .last_run_outcome,
        Some(RunOutcome::Interrupted {
            reason: "interrupted during runtime recovery".to_string(),
            side_effect_status: SideEffectStatus::None,
        })
    );
    assert_eq!(
        restored.inspect_thread(&c_tool_active).unwrap().status,
        ThreadStatus::Errored
    );
    let tool_child_results =
        extract_tool_results(&restored.inspect_thread(&c_tool_active).unwrap().transcript);
    assert_eq!(tool_child_results.len(), 1);
    assert_eq!(tool_child_results[0].0, ToolCallId::new("tool-call"));
    assert_eq!(tool_child_results[0].3, "unknown");
    assert_eq!(tool_child_results[0].4.as_deref(), Some("interrupted"));
    assert_eq!(
        restored.inspect_thread(&c_appr).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    let preserved_appr = find_approvals(&restore_out.operations, &c_appr);
    assert_eq!(preserved_appr.len(), 1);
    assert_ne!(preserved_appr[0].operation_id, appr_op.operation_id);
    assert_eq!(
        preserved_appr[0].approval_deadline,
        LogicalTime::from_millis(60_100)
    );

    // Verify parent WaitingAgents recovered with original ToolCallId & WaitOutcomeStatus::Recovered!
    assert_eq!(
        restored.inspect_thread(&root).unwrap().status,
        ThreadStatus::Errored
    );
    let wait_ev = restore_out
        .events
        .iter()
        .find_map(|ev| match &ev.payload {
            RuntimeEventPayload::WaitCompleted { call_id, result } if ev.thread_id == root => {
                Some((call_id.clone(), result.clone()))
            }
            _ => None,
        })
        .expect("WaitCompleted recovered event");
    assert_eq!(wait_ev.0, Some(orig_wait_call_id.clone()));
    assert_eq!(wait_ev.1.status, WaitOutcomeStatus::Recovered);
    assert_eq!(
        wait_ev.1.targets,
        vec![
            c_model_active.clone(),
            c_tool_active.clone(),
            c_appr.clone()
        ]
    );
    assert_eq!(
        wait_ev.1.completed_targets,
        vec![c_model_active.clone(), c_tool_active.clone()],
        "WaitingApproval child MUST NOT be marked completed/wakeable in recovered WaitResult"
    );
    assert_eq!(wait_ev.1.snapshots[0].status, ThreadStatus::Errored);
    assert_eq!(wait_ev.1.snapshots[1].status, ThreadStatus::Errored);
    assert_eq!(wait_ev.1.snapshots[2].status, ThreadStatus::WaitingApproval);

    let root_tool_results =
        extract_tool_results(&restored.inspect_thread(&root).unwrap().transcript);
    assert_eq!(root_tool_results.len(), 1);
    assert_eq!(root_tool_results[0].0, orig_wait_call_id);
    assert!(!root_tool_results[0].2);
    let parsed_wait: WaitResult =
        serde_json::from_value(root_tool_results[0].1.clone()).expect("WaitResult JSON");
    assert_eq!(parsed_wait.status, WaitOutcomeStatus::Recovered);
    assert!(matches!(
        restored
            .inspect_thread(&root)
            .unwrap()
            .last_run_outcome,
        Some(RunOutcome::Interrupted {
            reason,
            side_effect_status: SideEffectStatus::None,
        }) if reason == "interrupted during runtime recovery (wait recovered)"
    ));

    // Verify Compaction recovery: invalidated, queued prompts settled terminally, ChildNotice retained!
    assert_eq!(
        restored.inspect_thread(&c_compact).unwrap().status,
        ThreadStatus::Errored
    );
    assert!(restore_out.events.iter().any(|ev| {
        ev.thread_id == c_compact
            && matches!(ev.payload, RuntimeEventPayload::CompactionFailed { .. })
    }));
    for q_cmd in ["cmd-queued-p1", "cmd-queued-p2"] {
        assert!(
            restore_out.events.iter().any(|ev| {
                ev.thread_id == c_compact
                    && ev.command_id.as_ref().map(CommandId::as_str) == Some(q_cmd)
                    && matches!(
                        &ev.payload,
                        RuntimeEventPayload::RunSettled {
                            outcome: RunOutcome::Failed { error },
                            ..
                        } if error.code == "compaction_failed"
                    )
            }),
            "queued prompt `{q_cmd}` MUST reach explicit Failed(CompactionFailed) terminal outcome"
        );
    }
    assert_eq!(
        restored
            .inspect_thread(&c_compact)
            .unwrap()
            .pending_child_notices
            .len(),
        1,
        "pending ChildNotices MUST be retained across interrupted Compaction recovery"
    );

    // Late stale-incarnation CompactionOperationResult must be ignored cleanly!
    restored
        .ingest_result(OperationResult::compaction_ok(
            RuntimeIncarnation(1),
            comp_op.operation_id,
            c_compact.clone(),
            comp_op.source_leaf_id,
            comp_op.context_hash,
            CompactionSummary::from_text("stale summary from dead process"),
        ))
        .expect("stale compaction race");
    // Also send a new Prompt on c_compact to verify the retained ChildNotice is delivered!
    restored
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-cc-after-recover"),
            c_compact.clone(),
            "next prompt",
        )))
        .expect("prompt c_compact");
    let s_after = restored
        .step(LogicalTime::from_millis(520))
        .expect("s_after");
    assert!(s_after.events.iter().any(|ev| matches!(
        ev.payload,
        RuntimeEventPayload::IgnoredOperationResult {
            operation_kind: OperationKind::CompactContext,
            result_incarnation: RuntimeIncarnation(1),
            reason: IgnoredResultReason::StaleIncarnation,
            ..
        }
    )));
    let m_cc_after = find_model(&s_after.operations, &c_compact).expect("m_cc_after");
    assert!(
        m_cc_after.messages.iter().any(|m| {
            m.content.iter().any(|b| match b {
                ContentBlock::Text { text, .. } => text.contains("retained sub notice payload"),
                _ => false,
            })
        }),
        "retained ChildNotice must be delivered in next RunModel"
    );

    // Also verify RuntimeCommand::Wait (non-tool wait) recovery -> WaitCompleted(Recovered) -> Idle!
    let w_cfg = RuntimeConfig::new(SessionId::new("sess-wait-cmd-recover"));
    let mut wrt = Runtime::new(w_cfg.clone(), LogicalTime::from_millis(0)).expect("wrt");
    wrt.attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("root");
    let mut cspec = AttachThreadSpec::new(c_model_active.clone());
    cspec.parent_thread_id = Some(root.clone());
    wrt.attach_thread(cspec).expect("child");
    wrt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-c"),
        c_model_active.clone(),
        "run",
    )))
    .expect("p-c");
    wrt.step(LogicalTime::from_millis(10)).expect("s");
    wrt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("cmd-wait-standalone"),
        thread_id: root.clone(),
        targets: vec![c_model_active.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(10_000),
    }))
    .expect("wait cmd");
    wrt.step(LogicalTime::from_millis(20)).expect("s");
    let (w_restored, w_out) = Runtime::recover(
        w_cfg,
        wrt.checkpoint(),
        collect_transcripts(&wrt),
        LogicalTime::from_millis(30),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("recover wait cmd");
    assert_eq!(
        w_restored.inspect_thread(&root).unwrap().status,
        ThreadStatus::Idle
    );
    assert!(w_out.events.iter().any(|ev| {
        ev.thread_id == root
            && matches!(
                &ev.payload,
                RuntimeEventPayload::WaitCompleted {
                    call_id: None,
                    result,
                } if result.status == WaitOutcomeStatus::Recovered
                    && result.snapshots[0].status == ThreadStatus::Errored
            )
    }));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrashPoint {
    /// Crash while the thread is `Idle` after a fully settled turn.
    IdleSettledTurn,
    /// Crash with an in-flight `RunModel`.
    AwaitingModel,
    /// Crash with an in-flight `AuthorizeTool`.
    AwaitingAuthorize,
    /// Crash with an in-flight `RunTool`.
    RunningTool,
    /// Crash while the thread is purely quiescent in `WaitingApproval`.
    QuiescentWaitingApproval,
    /// Crash while the thread is `WaitingAgents` behind a `wait_agents` tool call.
    WaitingAgentsToolCall,
    /// Crash while the thread is `Compacting` with prompts queued on the compaction.
    Compacting,
    /// Crash while the thread is `Closed` with prompts still queued on it. The live close
    /// workflow settles queued prompts in the same step, so this checkpoint pins the recovery
    /// contract for a crash between a host commit of the close and that settlement: the queued
    /// prompt must settle explicitly instead of being dropped.
    ClosedWithQueuedPrompts,
}

struct CrashPointCase {
    point: CrashPoint,
    name: &'static str,
    recovery_policy: RecoveryPolicy,
    expected_root_status: ThreadStatus,
    expected_side_effect: Option<SideEffectStatus>,
    expect_reemitted_approval: bool,
}

#[test]
fn table_driven_crash_recovery_matrix_and_stale_incarnation_fencing() {
    let cases = [
        CrashPointCase {
            point: CrashPoint::IdleSettledTurn,
            name: "idle_settled_turn_preserved",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Idle,
            expected_side_effect: None,
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::AwaitingModel,
            name: "awaiting_model_interrupted_none",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::AwaitingAuthorize,
            name: "awaiting_authorize_interrupted_none",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::RunningTool,
            name: "running_tool_interrupted_unknown",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::Unknown),
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::QuiescentWaitingApproval,
            name: "quiescent_waiting_approval_preserved",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::WaitingApproval,
            expected_side_effect: None,
            expect_reemitted_approval: true,
        },
        CrashPointCase {
            point: CrashPoint::QuiescentWaitingApproval,
            name: "quiescent_waiting_approval_expire_policy",
            recovery_policy: RecoveryPolicy::ExpireApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::WaitingAgentsToolCall,
            name: "waiting_agents_tool_call_recovered",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::Compacting,
            name: "compacting_fails_and_settles_queued_prompts",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: None,
            expect_reemitted_approval: false,
        },
        CrashPointCase {
            point: CrashPoint::ClosedWithQueuedPrompts,
            name: "closed_with_queued_prompts_settled_explicitly",
            recovery_policy: RecoveryPolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Closed,
            expected_side_effect: None,
            expect_reemitted_approval: false,
        },
    ];

    for case in cases {
        let mut config = RuntimeConfig::new(SessionId::new(format!("sess-matrix-{}", case.name)));
        config.enable_collab_tools = true;
        config.tools = vec![seq_write_tool("edit_file")];
        config.default_approval_timeout_ms = Some(60_000);
        config.compaction_policy.keep_recent_messages = 1;

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(root.clone()))
            .expect("attach");

        let mut stale_results: Vec<OperationResult> = Vec::new();
        let mut stale_approval_cmd: Option<ResolveApprovalCommand> = None;
        let mut checkpoint: Option<CoreCheckpoint> = None;

        match case.point {
            CrashPoint::IdleSettledTurn => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "turn 1",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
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
                        "turn 1 settled",
                    )),
                ))
                .unwrap();
                rt.step(LogicalTime::from_millis(30)).unwrap();
                stale_results.push(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "late duplicate",
                    )),
                ));
            }
            CrashPoint::AwaitingModel => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "start work",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                stale_results.push(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "late response",
                    )),
                ));
            }
            CrashPoint::AwaitingAuthorize => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "edit file",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-edit"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "lib.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                stale_results.push(OperationResult::authorize_tool_ok(
                    a1.runtime_incarnation,
                    a1.operation_id,
                    root.clone(),
                    a1.run_id,
                    a1.step_id,
                    a1.call_id,
                    ToolAuthorizationDecision::allow(json!({"path": "lib.rs"})).unwrap(),
                ));
                stale_results.push(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "dup",
                    )),
                ));
            }
            CrashPoint::RunningTool => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "edit file",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-edit"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "lib.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                rt.ingest_result(OperationResult::authorize_tool_ok(
                    a1.runtime_incarnation,
                    a1.operation_id,
                    root.clone(),
                    a1.run_id,
                    a1.step_id,
                    a1.call_id,
                    ToolAuthorizationDecision::allow(json!({"path": "lib.rs"})).unwrap(),
                ))
                .unwrap();
                let s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
                let t1 = find_run_tools(&s3.operations, &root).remove(0);
                stale_results.push(OperationResult::tool_ok(
                    t1.runtime_incarnation,
                    t1.operation_id,
                    root.clone(),
                    t1.run_id,
                    t1.step_id,
                    t1.call_id,
                    json!({"written": true}),
                ));
            }
            CrashPoint::QuiescentWaitingApproval => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "approve edit",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-appr"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "main.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                let dec = ToolAuthorizationDecision::require_approval(
                    json!({"path": "main.rs"}),
                    "pol-matrix",
                )
                .unwrap()
                .with_approval_timeout_ms(60_000);
                let hash = match &dec {
                    ToolAuthorizationDecision::RequireApproval { args_hash, .. } => {
                        args_hash.clone()
                    }
                    _ => unreachable!(),
                };
                rt.ingest_result(OperationResult::authorize_tool_ok(
                    a1.runtime_incarnation,
                    a1.operation_id,
                    root.clone(),
                    a1.run_id,
                    a1.step_id,
                    a1.call_id,
                    dec,
                ))
                .unwrap();
                let s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
                let appr_op = find_approvals(&s3.operations, &root).remove(0);
                assert_eq!(
                    rt.inspect_thread(&root).unwrap().status,
                    ThreadStatus::WaitingApproval
                );
                stale_approval_cmd = Some(ResolveApprovalCommand {
                    command_id: CommandId::new("stale-resolve"),
                    thread_id: root.clone(),
                    runtime_incarnation: RuntimeIncarnation(1),
                    operation_id: appr_op.operation_id,
                    call_id: appr_op.call_id,
                    args_hash: hash,
                    policy_version: "pol-matrix".to_string(),
                    decision: ApprovalDecision::Approve,
                    reason: None,
                });
                stale_results.push(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "dup",
                    )),
                ));
            }
            CrashPoint::WaitingAgentsToolCall => {
                let child = ThreadId::new("root/child");
                let mut cspec = AttachThreadSpec::new(child.clone());
                cspec.parent_thread_id = Some(root.clone());
                rt.attach_thread(cspec).unwrap();
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p-child"),
                    child.clone(),
                    "run",
                )))
                .unwrap();
                let s_child = rt.step(LogicalTime::from_millis(15)).unwrap();
                let m_child = find_model(&s_child.operations, &child).unwrap();
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "wait for child",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(25)).unwrap();
                let m_root = find_model(&s1.operations, &root).unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m_root.runtime_incarnation,
                    m_root.operation_id,
                    root.clone(),
                    m_root.run_id,
                    m_root.step_id,
                    m_root.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-wait"),
                        name: TOOL_WAIT_AGENTS.to_string(),
                        arguments: json!({
                            "targets": [child.as_str()],
                            "mode": "all",
                            "timeout_ms": 60_000
                        }),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                rt.step(LogicalTime::from_millis(35)).unwrap();
                assert_eq!(
                    rt.inspect_thread(&root).unwrap().status,
                    ThreadStatus::WaitingAgents
                );
                stale_results.push(OperationResult::model_ok(
                    m_root.runtime_incarnation,
                    m_root.operation_id,
                    root.clone(),
                    m_root.run_id,
                    m_root.step_id,
                    m_root.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "dup",
                    )),
                ));
                stale_results.push(OperationResult::model_ok(
                    m_child.runtime_incarnation,
                    m_child.operation_id,
                    child.clone(),
                    m_child.run_id,
                    m_child.step_id,
                    m_child.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "late child",
                    )),
                ));
            }
            CrashPoint::Compacting => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "seed history",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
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
                        "seeded",
                    )),
                ))
                .unwrap();
                rt.step(LogicalTime::from_millis(30)).unwrap();
                rt.ingest_command(RuntimeCommand::Compact(CompactCommand {
                    command_id: CommandId::new("cmd-compact-start"),
                    thread_id: root.clone(),
                }))
                .unwrap();
                let s_comp = rt.step(LogicalTime::from_millis(40)).unwrap();
                let comp_op = s_comp
                    .operations
                    .iter()
                    .find_map(|op| match op {
                        Operation::CompactContext(c) => Some(c.clone()),
                        _ => None,
                    })
                    .expect("CompactContext op");
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("cmd-queued-p1"),
                    root.clone(),
                    "queued prompt 1",
                )))
                .unwrap();
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("cmd-queued-p2"),
                    root.clone(),
                    "queued prompt 2",
                )))
                .unwrap();
                rt.step(LogicalTime::from_millis(50)).unwrap();
                stale_results.push(OperationResult::compaction_ok(
                    RuntimeIncarnation(1),
                    comp_op.operation_id,
                    root.clone(),
                    comp_op.source_leaf_id,
                    comp_op.context_hash,
                    CompactionSummary::from_text("stale summary from dead process"),
                ));
            }
            CrashPoint::ClosedWithQueuedPrompts => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "long running turn",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                rt.ingest_command(RuntimeCommand::CloseThread(CloseThreadCommand {
                    command_id: CommandId::new("cmd-close"),
                    thread_id: root.clone(),
                }))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                assert_eq!(
                    rt.inspect_thread(&root).unwrap().status,
                    ThreadStatus::Closed
                );
                assert!(
                    s2.events
                        .iter()
                        .any(|ev| matches!(ev.payload, RuntimeEventPayload::ThreadClosed)),
                    "live close must land the thread in Closed inside the same step"
                );
                // The live close already settled its queued prompt; re-queue one prompt
                // directly in the checkpoint so the recovery contract for a Closed thread with
                // unsettled queued prompts stays pinned (explicit settlement, never a drop).
                let mut cp = rt.checkpoint();
                for t in &mut cp.threads {
                    if t.thread_id == root {
                        t.queued_prompts.push(PromptCommand::text(
                            CommandId::new("cmd-queued-at-close"),
                            root.clone(),
                            "unsettled at crash",
                        ));
                    }
                }
                checkpoint = Some(cp);
                stale_results.push(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "late after close",
                    )),
                ));
            }
        }

        // --- Execute Recover for this Crash Point ---
        let checkpoint = checkpoint.unwrap_or_else(|| rt.checkpoint());
        let active_entries = collect_transcripts(&rt);
        let (mut restored, restore_out) = Runtime::recover(
            config,
            checkpoint,
            active_entries,
            LogicalTime::from_millis(200),
            case.recovery_policy,
        )
        .unwrap_or_else(|e| panic!("{}: recover failed: {e}", case.name));

        assert_zero_external_replay_ops(&restore_out.operations);
        assert!(restore_out.state_changed, "{}", case.name);
        assert_eq!(
            restored.inspect_graph().runtime_incarnation,
            RuntimeIncarnation(2),
            "{}",
            case.name
        );

        let root_view = restored.inspect_thread(&root).unwrap();
        assert_eq!(root_view.status, case.expected_root_status, "{}", case.name);

        if let Some(expected_se) = case.expected_side_effect {
            match &root_view.last_run_outcome {
                Some(RunOutcome::Interrupted {
                    side_effect_status, ..
                }) => {
                    assert_eq!(*side_effect_status, expected_se, "{}", case.name);
                }
                other => panic!(
                    "{}: expected RunOutcome::Interrupted({expected_se:?}), got {other:?}",
                    case.name
                ),
            }
        }

        assert_eq!(
            !find_approvals(&restore_out.operations, &root).is_empty(),
            case.expect_reemitted_approval,
            "{}",
            case.name
        );

        // Verify per-crash-point invariants.
        match case.point {
            CrashPoint::IdleSettledTurn => {
                assert_eq!(
                    root_view.entry_count, 2,
                    "{}: only turn 1 entries exist",
                    case.name
                );
                assert_eq!(
                    root_view.last_run_outcome,
                    Some(RunOutcome::Settled {
                        final_entry_id: Some(EntryId(2)),
                    }),
                    "{}",
                    case.name
                );
            }
            CrashPoint::AwaitingModel => {
                assert!(
                    matches!(
                        &root_view.last_run_outcome,
                        Some(RunOutcome::Interrupted { reason, .. })
                            if reason == "interrupted during runtime recovery"
                    ),
                    "{}",
                    case.name
                );
                assert!(
                    extract_tool_results(&root_view.transcript).is_empty(),
                    "{}: no tool calls were in flight",
                    case.name
                );
            }
            CrashPoint::AwaitingAuthorize => {
                let tr = extract_tool_results(&root_view.transcript);
                assert_eq!(tr.len(), 1, "{}", case.name);
                assert_eq!(tr[0].0, ToolCallId::new("c-edit"), "{}", case.name);
                assert_eq!(tr[0].3, "none", "{}", case.name);
                assert_eq!(tr[0].4.as_deref(), Some("interrupted"), "{}", case.name);
            }
            CrashPoint::RunningTool => {
                let tr = extract_tool_results(&root_view.transcript);
                assert_eq!(tr.len(), 1, "{}", case.name);
                assert_eq!(tr[0].0, ToolCallId::new("c-edit"), "{}", case.name);
                assert_eq!(tr[0].3, "unknown", "{}", case.name);
                assert_eq!(tr[0].4.as_deref(), Some("interrupted"), "{}", case.name);
            }
            CrashPoint::QuiescentWaitingApproval => {
                if case.recovery_policy == RecoveryPolicy::PreserveValidApprovals {
                    let appr = &find_approvals(&restore_out.operations, &root)[0];
                    assert_eq!(
                        appr.runtime_incarnation,
                        RuntimeIncarnation(2),
                        "{}",
                        case.name
                    );
                    assert_eq!(appr.call_id, ToolCallId::new("c-appr"), "{}", case.name);
                    assert_eq!(
                        appr.approval_deadline,
                        LogicalTime::from_millis(60_040),
                        "{}: frozen approval deadline must be preserved verbatim",
                        case.name
                    );
                    assert_eq!(root_view.pending_approvals.len(), 1, "{}", case.name);
                } else {
                    assert!(
                        restore_out.events.iter().any(|ev| matches!(
                            &ev.payload,
                            RuntimeEventPayload::ApprovalResolved {
                                outcome: ApprovalResolutionOutcome::Expired,
                                ..
                            }
                        )),
                        "{}",
                        case.name
                    );
                    let tr = extract_tool_results(&root_view.transcript);
                    assert_eq!(tr.len(), 1, "{}", case.name);
                    assert_eq!(tr[0].3, "none", "{}", case.name);
                    assert_eq!(
                        tr[0].4.as_deref(),
                        Some("approval_expired"),
                        "{}",
                        case.name
                    );
                }
            }
            CrashPoint::WaitingAgentsToolCall => {
                let wait_ev = restore_out
                    .events
                    .iter()
                    .find_map(|ev| match &ev.payload {
                        RuntimeEventPayload::WaitCompleted { call_id, result }
                            if ev.thread_id == root =>
                        {
                            Some((call_id.clone(), result.clone()))
                        }
                        _ => None,
                    })
                    .expect("WaitCompleted recovered event");
                assert_eq!(wait_ev.0, Some(ToolCallId::new("c-wait")), "{}", case.name);
                assert_eq!(
                    wait_ev.1.status,
                    WaitOutcomeStatus::Recovered,
                    "{}",
                    case.name
                );
                assert_eq!(
                    wait_ev.1.snapshots[0].status,
                    ThreadStatus::Errored,
                    "{}",
                    case.name
                );
                let tr = extract_tool_results(&root_view.transcript);
                assert_eq!(tr.len(), 1, "{}", case.name);
                let parsed: WaitResult =
                    serde_json::from_value(tr[0].1.clone()).expect("WaitResult JSON");
                assert_eq!(parsed.status, WaitOutcomeStatus::Recovered, "{}", case.name);
            }
            CrashPoint::Compacting => {
                assert!(
                    matches!(
                        &root_view.last_run_outcome,
                        Some(RunOutcome::Failed { error }) if error.code == "compaction_failed"
                    ),
                    "{}",
                    case.name
                );
                assert!(
                    restore_out.events.iter().any(|ev| {
                        ev.thread_id == root
                            && matches!(ev.payload, RuntimeEventPayload::CompactionFailed { .. })
                    }),
                    "{}",
                    case.name
                );
                for q_cmd in ["cmd-queued-p1", "cmd-queued-p2"] {
                    assert!(
                        restore_out.events.iter().any(|ev| {
                            ev.thread_id == root
                                && ev.command_id.as_ref().map(CommandId::as_str) == Some(q_cmd)
                                && matches!(
                                    &ev.payload,
                                    RuntimeEventPayload::RunSettled {
                                        outcome: RunOutcome::Failed { error },
                                        ..
                                    } if error.code == "compaction_failed"
                                )
                        }),
                        "{}: queued prompt `{q_cmd}` MUST reach explicit Failed(CompactionFailed) terminal outcome",
                        case.name
                    );
                }
            }
            CrashPoint::ClosedWithQueuedPrompts => {
                assert!(
                    restore_out.events.iter().any(|ev| {
                        ev.thread_id == root
                            && ev.command_id.as_ref()
                                == Some(&CommandId::new("cmd-queued-at-close"))
                            && matches!(
                                &ev.payload,
                                RuntimeEventPayload::RunSettled {
                                    outcome: RunOutcome::Interrupted {
                                        reason,
                                        side_effect_status: SideEffectStatus::None,
                                    },
                                    ..
                                } if reason == "thread closed during runtime recovery"
                            )
                    }),
                    "{}: prompt queued on an already-closed thread must settle explicitly",
                    case.name
                );
            }
        }

        // Verify ALL late results from prior RuntimeIncarnation(1) are fenced/ignored cleanly!
        let leaf_before_stale = restored.inspect_thread(&root).unwrap().leaf_id;
        let expected_stale_count = stale_results.len();
        for res in stale_results {
            restored
                .ingest_result(res)
                .unwrap_or_else(|e| panic!("{}: stale result race failed: {e}", case.name));
        }
        let s_stale = restored
            .step(LogicalTime::from_millis(210))
            .expect("step stale");
        let ignored_count = s_stale
            .events
            .iter()
            .filter(|ev| {
                ev.durability == DurabilityClass::Diagnostic
                    && matches!(
                        &ev.payload,
                        RuntimeEventPayload::IgnoredOperationResult {
                            result_incarnation: RuntimeIncarnation(1),
                            reason: IgnoredResultReason::StaleIncarnation,
                            ..
                        }
                    )
            })
            .count();
        assert_eq!(
            ignored_count, expected_stale_count,
            "{}: every stale incarnation-1 receipt must emit IgnoredOperationResult(StaleIncarnation)",
            case.name
        );
        assert_eq!(
            restored.inspect_thread(&root).unwrap().leaf_id,
            leaf_before_stale,
            "{}: stale receipts must cause ZERO transcript mutation",
            case.name
        );

        if let Some(stale_cmd) = stale_approval_cmd {
            let err = restored
                .ingest_command(RuntimeCommand::ResolveApproval(stale_cmd))
                .expect_err("stale incarnation ResolveApproval must fail");
            assert_eq!(err.code(), "stale_runtime_incarnation", "{}", case.name);
        }
    }
}

#[test]
fn sequential_waiting_approval_with_trailing_collab_unknown_tool_and_skip_in_tests_recovers_quiescently()
 {
    // Subcase A: Sequential batch [deploy (RequireApproval), spawn_agent (PendingCollab)].
    {
        let mut config = RuntimeConfig::new(SessionId::new("seq-quiescent-trailing-collab"));
        config.enable_collab_tools = true;
        config.tools = vec![seq_write_tool("deploy")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(root.clone()))
            .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-a"),
            root.clone(),
            "deploy then spawn",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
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
                    call_id: ToolCallId::new("c-deploy"),
                    name: "deploy".to_string(),
                    arguments: json!({"env": "staging"}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c-spawn"),
                    name: TOOL_SPAWN_AGENT.to_string(),
                    arguments: json!({"mode": "fresh"}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let a1 = find_auths(&s2.operations, &root).remove(0);

        let decision =
            ToolAuthorizationDecision::require_approval(json!({"env": "staging"}), "pol-v1")
                .expect("require_approval");
        rt.ingest_result(OperationResult::authorize_tool_ok(
            a1.runtime_incarnation,
            a1.operation_id,
            root.clone(),
            a1.run_id,
            a1.step_id,
            a1.call_id,
            decision,
        ))
        .expect("auth ok");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        assert_eq!(find_approvals(&s3.operations, &root).len(), 1);

        // Crash right after the approval request; recover at t=100 (< 60_030).
        let (mut restored, out) = Runtime::recover(
            config,
            roundtrip_checkpoint(&rt.checkpoint()),
            collect_transcripts(&rt),
            LogicalTime::from_millis(100),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch with trailing PendingCollab MUST recover into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted RequestApproval");

        // Approve deploy -> RunTool -> complete -> trailing spawn_agent executes cleanly!
        restored
            .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
                command_id: CommandId::new("appr-a"),
                thread_id: root.clone(),
                runtime_incarnation: req.runtime_incarnation,
                operation_id: req.operation_id,
                call_id: req.call_id,
                args_hash: req.args_hash,
                policy_version: req.policy_version,
                decision: ApprovalDecision::Approve,
                reason: None,
            }))
            .expect("approve");
        // v0.2 has no WAL barrier: the approved call runs in the same step the approval resolves.
        let sr1 = restored.step(LogicalTime::from_millis(110)).expect("sr1");
        let run_tool = find_run_tools(&sr1.operations, &root).remove(0);
        restored
            .ingest_result(OperationResult::tool_ok(
                run_tool.runtime_incarnation,
                run_tool.operation_id,
                root.clone(),
                run_tool.run_id,
                run_tool.step_id,
                run_tool.call_id,
                json!({"deployed": true}),
            ))
            .expect("tool ok");
        let sr2 = restored.step(LogicalTime::from_millis(120)).expect("sr2");
        assert!(
            sr2.events
                .iter()
                .any(|e| matches!(&e.payload, RuntimeEventPayload::ThreadSpawned { .. })),
            "trailing spawn_agent must execute cleanly after approved call completes"
        );
        assert!(
            sr2.new_threads
                .iter()
                .any(|h| h.parent_thread_id.as_ref() == Some(&root)),
            "spawned child must be created synchronously in the same step"
        );
        assert!(
            find_model(&sr2.operations, &root).is_some(),
            "parent continues reasoning after the tool batch commits"
        );
    }

    // Subcase B: Sequential batch [deploy (RequireApproval), bogus_tool (pre-settled unknown_tool)].
    {
        let mut config = RuntimeConfig::new(SessionId::new("seq-quiescent-trailing-unknown"));
        config.tools = vec![seq_write_tool("deploy")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(root.clone()))
            .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-b"),
            root.clone(),
            "deploy then unknown",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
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
                    call_id: ToolCallId::new("c-deploy"),
                    name: "deploy".to_string(),
                    arguments: json!({"env": "prod"}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c-unknown"),
                    name: "nonexistent_tool".to_string(),
                    arguments: json!({}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let a1 = find_auths(&s2.operations, &root).remove(0);

        let decision =
            ToolAuthorizationDecision::require_approval(json!({"env": "prod"}), "pol-v1")
                .expect("require_approval");
        rt.ingest_result(OperationResult::authorize_tool_ok(
            a1.runtime_incarnation,
            a1.operation_id,
            root.clone(),
            a1.run_id,
            a1.step_id,
            a1.call_id,
            decision,
        ))
        .expect("auth ok");
        let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
        assert_eq!(find_approvals(&s3.operations, &root).len(), 1);

        let (mut restored, out) = Runtime::recover(
            config,
            roundtrip_checkpoint(&rt.checkpoint()),
            collect_transcripts(&rt),
            LogicalTime::from_millis(100),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch with trailing pre-settled unknown_tool MUST recover into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted RequestApproval");

        // Approve deploy -> run -> completes -> both deploy and unknown_tool results commit in order!
        restored
            .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
                command_id: CommandId::new("appr-b"),
                thread_id: root.clone(),
                runtime_incarnation: req.runtime_incarnation,
                operation_id: req.operation_id,
                call_id: req.call_id,
                args_hash: req.args_hash,
                policy_version: req.policy_version,
                decision: ApprovalDecision::Approve,
                reason: None,
            }))
            .expect("approve");
        let sr1 = restored.step(LogicalTime::from_millis(110)).expect("sr1");
        let run_tool = find_run_tools(&sr1.operations, &root).remove(0);
        restored
            .ingest_result(OperationResult::tool_ok(
                run_tool.runtime_incarnation,
                run_tool.operation_id,
                root.clone(),
                run_tool.run_id,
                run_tool.step_id,
                run_tool.call_id,
                json!({"deployed": true}),
            ))
            .expect("tool ok");
        let sr2 = restored.step(LogicalTime::from_millis(120)).expect("sr2");
        assert!(find_model(&sr2.operations, &root).is_some());
        let tr = extract_tool_results(&restored.inspect_thread(&root).unwrap().transcript);
        assert_eq!(tr.len(), 2);
        assert_eq!(tr[0].0, ToolCallId::new("c-deploy"));
        assert!(!tr[0].2);
        assert_eq!(tr[1].0, ToolCallId::new("c-unknown"));
        assert!(tr[1].2);
        assert_eq!(tr[1].4.as_deref(), Some("unknown_tool"));
    }

    // Subcase C: SkipInTests + require_approval_for_spawn -> [spawn_agent (AwaitingApproval), write_file (ReadyToRun)].
    {
        let mut config = RuntimeConfig::new(SessionId::new("seq-quiescent-skip-in-tests-spawn"));
        config.enable_collab_tools = true;
        config.require_approval_for_spawn = true;
        config.tool_authorization_mode = ToolAuthorizationMode::SkipInTests;
        config.tools = vec![seq_write_tool("write_file")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(root.clone()))
            .expect("attach");

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-c"),
            root.clone(),
            "spawn then write",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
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
                    call_id: ToolCallId::new("c-spawn"),
                    name: TOOL_SPAWN_AGENT.to_string(),
                    arguments: json!({"mode": "fresh"}),
                    extra: BTreeMap::new(),
                },
                ToolCall {
                    call_id: ToolCallId::new("c-write"),
                    name: "write_file".to_string(),
                    arguments: json!({"path": "out.txt"}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let spawn_appr = find_approvals(&s2.operations, &root).remove(0);
        assert_eq!(
            spawn_appr.policy_version,
            agentkit_runtime_core::SPAWN_APPROVAL_POLICY_VERSION
        );

        let (mut restored, out) = Runtime::recover(
            config,
            roundtrip_checkpoint(&rt.checkpoint()),
            collect_transcripts(&rt),
            LogicalTime::from_millis(100),
            RecoveryPolicy::PreserveValidApprovals,
        )
        .expect("recover");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch under SkipInTests + require_approval_for_spawn with trailing ReadyToRun MUST recover into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted spawn RequestApproval");
        assert_eq!(
            req.policy_version,
            agentkit_runtime_core::SPAWN_APPROVAL_POLICY_VERSION
        );

        // Approve spawn_agent -> spawns child synchronously -> advances to the write_file
        // RunTool in the same step (no WAL barrier in v0.2)!
        restored
            .ingest_command(RuntimeCommand::ResolveApproval(ResolveApprovalCommand {
                command_id: CommandId::new("appr-c"),
                thread_id: root.clone(),
                runtime_incarnation: req.runtime_incarnation,
                operation_id: req.operation_id,
                call_id: req.call_id,
                args_hash: req.args_hash,
                policy_version: req.policy_version,
                decision: ApprovalDecision::Approve,
                reason: None,
            }))
            .expect("approve spawn");
        let sr1 = restored.step(LogicalTime::from_millis(110)).expect("sr1");
        assert!(
            sr1.events
                .iter()
                .any(|e| matches!(&e.payload, RuntimeEventPayload::ThreadSpawned { .. }))
        );
        let run_tool = find_run_tools(&sr1.operations, &root).remove(0);
        assert_eq!(run_tool.call_id, ToolCallId::new("c-write"));
    }
}
