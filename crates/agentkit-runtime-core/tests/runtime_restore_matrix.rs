use std::collections::BTreeMap;

use agentkit_runtime_core::{
    ApprovalDecision, ApprovalResolutionOutcome, AttachThreadSpec, CanonicalMessage, CommandId,
    CompactCommand, CompactionSummary, ContentBlock, DurabilityClass, EntryId, FollowUpCommand,
    IgnoredResultReason, LogicalTime, MessageRole, ModelResponse, Operation, OperationError,
    OperationId, OperationKind, OperationResult, PersistenceMode, PromptCommand,
    ResolveApprovalCommand, RestorePolicy, RunOutcome, RunPhase, Runtime, RuntimeCommand,
    RuntimeConfig, RuntimeEventPayload, RuntimeIncarnation, RuntimeSnapshot, SessionId,
    SideEffectStatus, StorageFailureKind, TOOL_SPAWN_AGENT, TOOL_WAIT_AGENTS, ThreadId,
    ThreadStatus, ToolAuthorizationDecision, ToolAuthorizationMode, ToolCall, ToolCallId, ToolSpec,
    TranscriptEntry, TranscriptEntryKind, WaitCommand, WaitMode, WaitOutcomeStatus, WaitResult,
    jcs_canonicalize,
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
                    | Operation::LoadThread(_)
                    | Operation::CreateThread(_)
                    | Operation::ForkThread(_)
            ),
            "restore MUST NOT replay non-idempotent external work, emitted {op:?}"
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

fn collect_transcripts(rt: &Runtime) -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    let mut map = BTreeMap::new();
    for t in rt.inspect_graph().threads {
        if let Some(view) = rt.inspect_thread(&t.thread_id) {
            map.insert(t.thread_id, view.transcript);
        }
    }
    map
}

fn find_persist(ops: &[Operation]) -> Option<agentkit_runtime_core::PersistCommitBatchOperation> {
    ops.iter().find_map(|op| match op {
        Operation::PersistCommitBatch(p) => Some(p.clone()),
        _ => None,
    })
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

/// Minimal in-test durable checkpoint+log simulator strictly using public `CommitBatch`
/// payloads emitted by `Runtime::step` so the 7-point matrix tests real committed snapshots
/// without pulling `agentkit-runtime-store` into `agentkit-runtime-core`.
#[derive(Default)]
struct SimulatedDisk {
    checkpoint: Option<RuntimeSnapshot>,
    transcripts: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
    disk_orphans: Vec<ThreadId>,
}

impl SimulatedDisk {
    fn commit(&mut self, op: &agentkit_runtime_core::PersistCommitBatchOperation) {
        for cut in &op.batch.dirty_cuts {
            let log = self.transcripts.entry(cut.thread_id.clone()).or_default();
            log.extend(cut.entries.iter().cloned());
        }
        self.checkpoint = Some(op.batch.snapshot.clone());
    }

    fn record_orphan_thread(&mut self, tid: ThreadId) {
        if !self.disk_orphans.contains(&tid) {
            self.disk_orphans.push(tid);
        }
    }

    fn snapshot_roundtrip(&self) -> RuntimeSnapshot {
        let snap = self.checkpoint.as_ref().expect("committed checkpoint");
        let jcs = jcs_canonicalize(snap).expect("JCS serialize snapshot");
        RuntimeSnapshot::from_json_str(&jcs).expect("reparse committed snapshot")
    }
}

#[test]
fn restore_increments_incarnation_preserves_all_monotonic_counters_and_forbids_external_replay() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-counters-monotonic"));
    config.enable_collab_tools = true;
    config.tools = vec![seq_write_tool("write_file")];
    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach");

    // Drive one prompt + spawn a child + commit so all 6 ID counters advance beyond 1.
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "spawn helper",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(20)).expect("s1");
    let m1 = find_model(&s1.operations, &root).expect("m1");
    let p1 = find_persist(&s1.operations).expect("p1");
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .expect("persist ack");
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
            arguments: json!({"mode": "fresh", "persistence_mode": "ephemeral"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model spawn");
    let s2 = rt.step(LogicalTime::from_millis(30)).expect("s2");
    let m2 = find_model(&s2.operations, &root).expect("m2");
    let p2 = find_persist(&s2.operations).expect("p2");
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .expect("p2 ack");
    rt.step(LogicalTime::from_millis(35)).expect("apply p2 ack");

    // Capture counters right before crash while m2 is in-flight.
    let pre_snap = rt.snapshot();
    let pre_counters = pre_snap.counters.clone();
    assert!(pre_counters.next_operation_id > 1);
    assert!(pre_counters.next_run_id > 1);
    assert!(pre_counters.next_step_id > 1);
    assert!(pre_counters.next_entry_id > 1);
    assert!(pre_counters.next_thread_seq > 1);
    assert!(pre_counters.next_checkpoint_id > 1);

    // Restore 1 (Incarnation 1 -> 2): active RunModel interrupted with None, zero replay.
    let (mut rt2, out2) = Runtime::restore(
        config.clone(),
        pre_snap,
        collect_transcripts(&rt),
        LogicalTime::from_millis(40),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore 1->2");
    assert_zero_external_replay_ops(&out2.operations);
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
            reason: "interrupted during runtime restore".to_string(),
            side_effect_status: SideEffectStatus::None,
        })
    );

    let snap2 = rt2.snapshot();
    assert!(snap2.counters.next_operation_id >= pre_counters.next_operation_id);
    assert!(snap2.counters.next_run_id >= pre_counters.next_run_id);
    assert!(snap2.counters.next_step_id >= pre_counters.next_step_id);
    assert!(snap2.counters.next_entry_id >= pre_counters.next_entry_id);
    assert!(snap2.counters.next_thread_seq >= pre_counters.next_thread_seq);
    assert!(snap2.counters.next_checkpoint_id >= pre_counters.next_checkpoint_id);

    // Restore 2 (Incarnation 2 -> 3) and start new Prompt + Spawn -> all newly allocated IDs
    // MUST be strictly >= pre_counters (never rolling back or colliding!).
    let (mut rt3, out3) = Runtime::restore(
        config,
        snap2,
        collect_transcripts(&rt2),
        LogicalTime::from_millis(50),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore 2->3");
    assert_zero_external_replay_ops(&out3.operations);
    if let Some(p_restore) = find_persist(&out3.operations) {
        rt3.ingest_result(OperationResult::persist_ok(
            p_restore.runtime_incarnation,
            p_restore.operation_id,
            p_restore.thread_id,
            p_restore.batch.checkpoint_id,
        ))
        .expect("ack restore 2->3 persist");
    }
    assert_eq!(
        rt3.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(3)
    );

    rt3.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-post-restore"),
        root.clone(),
        "continue after two restarts",
    )))
    .expect("admit post-restore prompt from Errored");
    let s3 = rt3.step(LogicalTime::from_millis(60)).expect("s3");
    let m3 = find_model(&s3.operations, &root).expect("m3");
    let p3 = find_persist(&s3.operations).expect("p3");

    assert_eq!(m3.runtime_incarnation, RuntimeIncarnation(3));
    assert!(m3.operation_id.0 >= pre_counters.next_operation_id);
    assert!(m3.run_id.0 >= pre_counters.next_run_id);
    assert!(m3.step_id.0 >= pre_counters.next_step_id);
    assert!(p3.batch.checkpoint_id.0 >= pre_counters.next_checkpoint_id);
    assert!(rt3.inspect_thread(&root).unwrap().leaf_id.unwrap().0 >= pre_counters.next_entry_id);

    // Spawn a second child after restore -> must get a strictly newer unique child ThreadId.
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
            arguments: json!({"mode": "fresh", "persistence_mode": "ephemeral"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("model spawn 2");
    let s4 = rt3.step(LogicalTime::from_millis(70)).expect("s4");
    let new_child = s4
        .events
        .iter()
        .find_map(|ev| match &ev.payload {
            RuntimeEventPayload::ThreadSpawned {
                child_thread_id, ..
            } => Some(child_thread_id.clone()),
            _ => None,
        })
        .expect("second child spawned");
    assert_eq!(new_child, ThreadId::new("root/child-2"));

    // Late m2 from incarnation 1 must be ignored diagnostically on rt2 and rt3.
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
    assert!(stale_step.events.iter().any(|ev| {
        ev.durability == DurabilityClass::Diagnostic
            && matches!(
                ev.payload,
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
    // --- Branch 1a: Purely quiescent WaitingApproval (Sequential 2-call batch via committed WAL) ---
    let mut config = RuntimeConfig::new(SessionId::new("sess-approval-dual"));
    config.tools = vec![seq_write_tool("deploy"), seq_write_tool("notify")];
    config.max_active_main_runs = 1;
    config.run_timeout_ms = Some(10_000);
    config.default_approval_timeout_ms = Some(60_000);

    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(100)).expect("rt");
    let root = ThreadId::new("root");
    let other_root = ThreadId::new("root-2");
    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach root");
    rt.attach_thread(AttachThreadSpec::new(
        other_root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("attach root-2");

    let mut disk = SimulatedDisk::default();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-deploy"),
        root.clone(),
        "deploy then notify",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(100)).expect("s1");
    let m1 = find_model(&s1.operations, &root).expect("m1");
    let p1 = find_persist(&s1.operations).expect("p1");
    disk.commit(&p1);
    rt.ingest_result(OperationResult::persist_ok(
        p1.runtime_incarnation,
        p1.operation_id,
        p1.thread_id,
        p1.batch.checkpoint_id,
    ))
    .expect("p1 ok");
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
    let p2 = find_persist(&s2.operations).expect("p2");
    disk.commit(&p2);
    rt.ingest_result(OperationResult::persist_ok(
        p2.runtime_incarnation,
        p2.operation_id,
        p2.thread_id,
        p2.batch.checkpoint_id,
    ))
    .expect("p2 ok");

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
    let s3 = rt.step(LogicalTime::from_millis(150)).expect("s3");
    // WAL ApprovalRequested committed here! (approval_deadline = 150 + 50_000 = 50_150)
    let p3 = find_persist(&s3.operations).expect("p3 WAL ApprovalRequested");
    disk.commit(&p3);
    assert!(
        find_approvals(&s3.operations, &root).is_empty(),
        "WAL barrier must commit before emitting RequestApproval"
    );

    // Also advance past p3 ack so live runtime enters WaitingApproval.
    rt.ingest_result(OperationResult::persist_ok(
        p3.runtime_incarnation,
        p3.operation_id,
        p3.thread_id,
        p3.batch.checkpoint_id,
    ))
    .expect("p3 ok");
    let s4 = rt.step(LogicalTime::from_millis(160)).expect("s4");
    let orig_appr_op = find_approvals(&s4.operations, &root).remove(0);
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // Restore from COMMITTED DISK SNAPSHOT (where item was AwaitingWalForApproval with
    // persisted_watermark >= required_watermark!) at t = 20_000 (< 50_150):
    let (mut restored, restore_out) = Runtime::restore(
        config.clone(),
        disk.snapshot_roundtrip(),
        disk.transcripts.clone(),
        LogicalTime::from_millis(20_000),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore quiescent WaitingApproval from committed WAL");
    assert_zero_external_replay_ops(&restore_out.operations);
    if let Some(p_restore) = find_persist(&restore_out.operations) {
        disk.commit(&p_restore);
        restored
            .ingest_result(OperationResult::persist_ok(
                p_restore.runtime_incarnation,
                p_restore.operation_id,
                p_restore.thread_id,
                p_restore.batch.checkpoint_id,
            ))
            .expect("ack restore snapshot-only persist");
    }
    assert_eq!(
        restored.inspect_graph().runtime_incarnation,
        RuntimeIncarnation(2)
    );
    assert_eq!(
        restored.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(restored.inspect_graph().active_main_runs, 0);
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
    if let Some(p) = find_persist(&sr1.operations) {
        restored
            .ingest_result(OperationResult::persist_ok(
                p.runtime_incarnation,
                p.operation_id,
                p.thread_id,
                p.batch.checkpoint_id,
            ))
            .expect("ack");
    }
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
    if let Some(p) = find_persist(&sr2.operations) {
        restored
            .ingest_result(OperationResult::persist_ok(
                p.runtime_incarnation,
                p.operation_id,
                p.thread_id,
                p.batch.checkpoint_id,
            ))
            .expect("ack approval_resolved");
    }

    // Complete `root-2` -> `root` acquires slot, writes ToolStarted WAL, runs `deploy` with frozen
    // args (zero re-authorization!), then authorizes & runs `call-notify`, and settles!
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
    // WAL barrier for deploy ToolStarted!
    let p_wal = find_persist(&sr3.operations).expect("WAL ToolStarted for deploy");
    assert!(find_run_tools(&sr3.operations, &root).is_empty());
    assert!(find_auths(&sr3.operations, &root).is_empty());
    restored
        .ingest_result(OperationResult::persist_ok(
            p_wal.runtime_incarnation,
            p_wal.operation_id,
            p_wal.thread_id,
            p_wal.batch.checkpoint_id,
        ))
        .expect("ack deploy WAL");
    let sr4 = restored
        .step(LogicalTime::from_millis(20_310))
        .expect("sr4");
    let deploy_ops = find_run_tools(&sr4.operations, &root);
    assert_eq!(deploy_ops.len(), 1);
    assert_eq!(deploy_ops[0].call_id, ToolCallId::new("call-deploy"));
    assert_eq!(
        deploy_ops[0].canonical_arguments,
        json!({"env": "prod", "ver": "1.2"})
    );

    // Complete deploy -> next sequential item `call-notify` authorizes & runs!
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
    let sr5 = restored
        .step(LogicalTime::from_millis(20_320))
        .expect("sr5");
    let auth_notify = find_auths(&sr5.operations, &root).remove(0);
    assert_eq!(auth_notify.call_id, ToolCallId::new("call-notify"));

    // --- Branch 1b: Exact deadline (now == approval_deadline) AND RestorePolicy::ExpireApprovals ---
    for (label, restore_time, policy) in [
        (
            "exact_deadline",
            LogicalTime::from_millis(50_150),
            RestorePolicy::PreserveValidApprovals,
        ),
        (
            "policy_expire_approvals",
            LogicalTime::from_millis(20_000),
            RestorePolicy::ExpireApprovals,
        ),
    ] {
        let (exp_rt, exp_out) = Runtime::restore(
            config.clone(),
            disk.snapshot_roundtrip(),
            disk.transcripts.clone(),
            restore_time,
            policy,
        )
        .expect("restore expired approval");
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
                ev.payload,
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
        srt.attach_thread(AttachThreadSpec::new(tid.clone(), PersistenceMode::Durable))
            .expect("attach");
        srt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-mix"),
            tid.clone(),
            "run shared batch",
        )))
        .expect("prompt");
        let s1 = srt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &tid).expect("m1");
        let p1 = find_persist(&s1.operations).expect("p1");
        srt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id.clone(),
            p1.batch.checkpoint_id,
        ))
        .expect("p1 ok");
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
        let p2 = find_persist(&s2.operations).expect("p2");
        srt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id.clone(),
            p2.batch.checkpoint_id,
        ))
        .expect("p2 ok");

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
        let p3 = find_persist(&s3.operations).expect("p3");
        let mut half_auth_disk = SimulatedDisk::default();
        half_auth_disk.commit(&p1);
        half_auth_disk.commit(&p2);
        half_auth_disk.commit(&p3);
        let (r_auth, out_auth) = Runtime::restore(
            shared_cfg.clone(),
            half_auth_disk.snapshot_roundtrip(),
            half_auth_disk.transcripts.clone(),
            LogicalTime::from_millis(40),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore half-authorizing mixed batch");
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

        // Sub-case 2B: Now c-run gets Allow -> WAL ToolStarted commits -> RunTool in flight
        // while c-appr is in AwaitingApproval!
        srt.ingest_result(OperationResult::persist_ok(
            p3.runtime_incarnation,
            p3.operation_id,
            p3.thread_id,
            p3.batch.checkpoint_id,
        ))
        .expect("p3 ok");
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
        let p4 = find_persist(&s4.operations).expect("p4 WAL ToolStarted for c-run");
        srt.ingest_result(OperationResult::persist_ok(
            p4.runtime_incarnation,
            p4.operation_id,
            p4.thread_id,
            p4.batch.checkpoint_id,
        ))
        .expect("p4 ok");
        let s5 = srt.step(LogicalTime::from_millis(60)).expect("s5");
        assert_eq!(find_run_tools(&s5.operations, &tid).len(), 1);
        assert_eq!(srt.pending_approvals().len(), 1);

        // Crash right now (c-run is Running, c-appr is AwaitingApproval)!
        let (r_mix, out_mix) = Runtime::restore(
            shared_cfg,
            srt.snapshot(),
            collect_transcripts(&srt),
            LogicalTime::from_millis(70),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore half-crashed shared batch");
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
        mrt.attach_thread(AttachThreadSpec::new(
            tid.clone(),
            PersistenceMode::Ephemeral,
        ))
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
        mrt.step(LogicalTime::from_millis(100)).expect("s3");
        assert_eq!(mrt.pending_approvals().len(), 2);

        // Restore at t = 600 (exact deadline for c-short, still valid for c-long):
        let (r_part, out_part) = Runtime::restore(
            multi_cfg,
            mrt.snapshot(),
            collect_transcripts(&mrt),
            LogicalTime::from_millis(600),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore partial expiry");
        assert_zero_external_replay_ops(&out_part.operations);
        assert_eq!(
            r_part.inspect_thread(&tid).unwrap().status,
            ThreadStatus::WaitingApproval
        );
        let preserved = find_approvals(&out_part.operations, &tid);
        assert_eq!(preserved.len(), 1);
        assert_eq!(preserved[0].call_id, ToolCallId::new("c-long"));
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
fn multi_agent_compaction_and_disk_orphan_restore_invariants() {
    let mut config = RuntimeConfig::new(SessionId::new("sess-multi-compact-orphan"));
    config.enable_collab_tools = true;
    config.tools = vec![read_tool("read_file"), seq_write_tool("danger")];
    config.compaction_policy.keep_recent_messages = 1;
    config.default_approval_timeout_ms = Some(60_000);
    config.max_persist_retries = 2;

    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("rt");
    let root = ThreadId::new("root");
    let c_dur_active = ThreadId::new("root/child-dur-active");
    let c_eph_active = ThreadId::new("root/child-eph-active");
    let c_dur_appr = ThreadId::new("root/child-dur-appr");
    let c_compact = ThreadId::new("root/child-compact");
    let c_compact_done_sub = ThreadId::new("root/child-compact/sub");

    rt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("root");
    for (tid, parent, mode) in [
        (&c_dur_active, &root, PersistenceMode::Durable),
        (&c_eph_active, &root, PersistenceMode::Ephemeral),
        (&c_dur_appr, &root, PersistenceMode::Durable),
        (&c_compact, &root, PersistenceMode::Durable),
        (&c_compact_done_sub, &c_compact, PersistenceMode::Ephemeral),
    ] {
        let mut spec = AttachThreadSpec::new(tid.clone(), mode);
        spec.parent_thread_id = Some(parent.clone());
        rt.attach_thread(spec).expect("attach child");
    }

    // 1. Seed c_compact with 2 completed messages + 1 background ChildNotice, then start Compaction
    //    and queue 2 Prompts while Compacting!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-cc-1"),
        c_compact.clone(),
        "seed history",
    )))
    .expect("p cc");
    let s = rt.step(LogicalTime::from_millis(20)).expect("s");
    let m_cc = find_model(&s.operations, &c_compact).expect("m_cc");
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }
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
    let s = rt.step(LogicalTime::from_millis(30)).expect("s");
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }

    // Run c_compact_done_sub to settle so a ChildNotice queues on c_compact!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-sub-notice"),
        c_compact_done_sub.clone(),
        "sub work",
    )))
    .expect("p sub");
    let s = rt.step(LogicalTime::from_millis(40)).expect("s");
    let m_sub = find_model(&s.operations, &c_compact_done_sub).expect("m_sub");
    rt.ingest_result(OperationResult::model_ok(
        m_sub.runtime_incarnation,
        m_sub.operation_id,
        c_compact_done_sub.clone(),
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

    // 2. Drive c_dur_active into Running(AwaitModel), c_eph_active into Running(AwaitTools),
    //    and c_dur_appr into purely quiescent WaitingApproval!
    for (tid, cmd_id, text) in [
        (&c_dur_active, "p-da", "durable active"),
        (&c_eph_active, "p-ea", "ephemeral active"),
        (&c_dur_appr, "p-dappr", "durable approval"),
    ] {
        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new(cmd_id),
            tid.clone(),
            text,
        )))
        .expect("prompt child");
    }
    let s = rt.step(LogicalTime::from_millis(80)).expect("s");
    let m_eph = find_model(&s.operations, &c_eph_active).expect("m_eph");
    let m_appr = find_model(&s.operations, &c_dur_appr).expect("m_appr");
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }
    rt.ingest_result(OperationResult::model_ok(
        m_eph.runtime_incarnation,
        m_eph.operation_id,
        c_eph_active.clone(),
        m_eph.run_id,
        m_eph.step_id,
        m_eph.attempt,
        false,
        assistant_tool_calls(vec![ToolCall {
            call_id: ToolCallId::new("eph-call"),
            name: "read_file".to_string(),
            arguments: json!({"path": "x"}),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m_eph ok");
    rt.ingest_result(OperationResult::model_ok(
        m_appr.runtime_incarnation,
        m_appr.operation_id,
        c_dur_appr.clone(),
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
    let a_appr = find_auths(&s.operations, &c_dur_appr).remove(0);
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }
    rt.ingest_result(OperationResult::authorize_tool_ok(
        a_appr.runtime_incarnation,
        a_appr.operation_id,
        c_dur_appr.clone(),
        a_appr.run_id,
        a_appr.step_id,
        a_appr.call_id,
        ToolAuthorizationDecision::require_approval(json!({"op": "rm"}), "child-pol-v1")
            .unwrap()
            .with_approval_timeout_ms(60_000),
    ))
    .expect("auth child appr");
    let s = rt.step(LogicalTime::from_millis(100)).expect("s");
    let p_wal_appr = find_persist(&s.operations).expect("WAL child approval");
    rt.ingest_result(OperationResult::persist_ok(
        p_wal_appr.runtime_incarnation,
        p_wal_appr.operation_id,
        p_wal_appr.thread_id,
        p_wal_appr.batch.checkpoint_id,
    ))
    .expect("ack wal");
    rt.step(LogicalTime::from_millis(110)).expect("s");
    assert_eq!(
        rt.inspect_thread(&c_dur_appr).unwrap().status,
        ThreadStatus::WaitingApproval
    );

    // 3. Drive root parent into WaitingAgents via built-in `wait_agents` ToolCall!
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-root-wait"),
        root.clone(),
        "wait on all three children",
    )))
    .expect("root prompt");
    let s = rt.step(LogicalTime::from_millis(120)).expect("s");
    let m_root = find_model(&s.operations, &root).expect("m_root");
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }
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
                    c_dur_active.as_str(),
                    c_eph_active.as_str(),
                    c_dur_appr.as_str(),
                ],
                "mode": "all",
                "timeout_ms": 90_000
            }),
            extra: BTreeMap::new(),
        }]),
    ))
    .expect("m_root wait");
    let s = rt.step(LogicalTime::from_millis(130)).expect("s");
    if let Some(p) = find_persist(&s.operations) {
        rt.ingest_result(OperationResult::persist_ok(
            p.runtime_incarnation,
            p.operation_id,
            p.thread_id,
            p.batch.checkpoint_id,
        ))
        .expect("ack");
    }
    assert_eq!(
        rt.inspect_thread(&root).unwrap().status,
        ThreadStatus::WaitingAgents
    );

    // 4. Restore with an unattached disk orphan from `scan_orphan_threads()`!
    let disk_orphan = ThreadId::new("root/unattached-disk-orphan-42");
    let (mut restored, restore_out) = Runtime::restore_with_orphans(
        config,
        rt.snapshot(),
        collect_transcripts(&rt),
        vec![disk_orphan.clone()],
        LogicalTime::from_millis(500),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore multi-agent graph");
    assert_zero_external_replay_ops(&restore_out.operations);

    // Verify child statuses:
    assert_eq!(
        restored.inspect_thread(&c_dur_active).unwrap().status,
        ThreadStatus::Errored
    );
    assert_eq!(
        restored.inspect_thread(&c_eph_active).unwrap().status,
        ThreadStatus::Closed
    );
    assert_eq!(
        restored.inspect_thread(&c_dur_appr).unwrap().status,
        ThreadStatus::WaitingApproval
    );
    assert_eq!(
        find_approvals(&restore_out.operations, &c_dur_appr).len(),
        1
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
            c_dur_active.clone(),
            c_eph_active.clone(),
            c_dur_appr.clone()
        ]
    );
    assert_eq!(
        wait_ev.1.completed_targets,
        vec![c_dur_active.clone(), c_eph_active.clone()],
        "WaitingApproval child MUST NOT be marked completed/wakeable in recovered WaitResult"
    );
    assert_eq!(wait_ev.1.snapshots[0].status, ThreadStatus::Errored);
    assert_eq!(wait_ev.1.snapshots[1].status, ThreadStatus::Closed);
    assert_eq!(wait_ev.1.snapshots[2].status, ThreadStatus::WaitingApproval);

    let root_tool_results =
        extract_tool_results(&restored.inspect_thread(&root).unwrap().transcript);
    assert_eq!(root_tool_results.len(), 1);
    assert_eq!(root_tool_results[0].0, orig_wait_call_id);
    assert!(!root_tool_results[0].2);
    let parsed_wait: WaitResult =
        serde_json::from_value(root_tool_results[0].1.clone()).expect("WaitResult JSON");
    assert_eq!(parsed_wait.status, WaitOutcomeStatus::Recovered);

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
                            outcome: RunOutcome::Failed { error }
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
        "pending ChildNotices MUST be retained across interrupted Compaction restore"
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
            CommandId::new("cmd-cc-after-restore"),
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

    // Verify disk orphan DeleteThread emitted + retry on transient error + clean completion!
    let del_op = restore_out
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == disk_orphan => Some(d.clone()),
            _ => None,
        })
        .expect("DeleteThread emitted for unattached disk orphan");
    assert!(restored.snapshot().known_thread_ids.contains(&disk_orphan));
    // Transient error -> schedules retry backoff in next_wakeup (default initial 100ms -> 530 + 100 = 630ms)
    // -> succeeds on retry.
    restored
        .ingest_result(OperationResult::delete_thread_err(
            del_op.runtime_incarnation,
            del_op.operation_id,
            disk_orphan.clone(),
            OperationError::storage(StorageFailureKind::Transient, "busy").with_retry_after_ms(50),
        ))
        .expect("del transient");
    let s_retry_wait = restored
        .step(LogicalTime::from_millis(530))
        .expect("retry wait");
    assert_eq!(
        s_retry_wait.next_wakeup,
        Some(LogicalTime::from_millis(630))
    );
    let s_retry_emit = restored
        .step(LogicalTime::from_millis(630))
        .expect("retry emit");
    let del_op2 = s_retry_emit
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::DeleteThread(d) if d.thread_id == disk_orphan => Some(d.clone()),
            _ => None,
        })
        .expect("retry DeleteThread");
    restored
        .ingest_result(OperationResult::delete_thread_ok(
            del_op2.runtime_incarnation,
            del_op2.operation_id,
            disk_orphan.clone(),
        ))
        .expect("del ok");
    restored.step(LogicalTime::from_millis(640)).expect("done");
    assert!(restored.snapshot().pending_orphan_deletions.is_empty());

    // Also verify RuntimeCommand::Wait (non-tool wait) recovery -> WaitCompleted(Recovered) -> Idle!
    let w_cfg = RuntimeConfig::new(SessionId::new("sess-wait-cmd-restore"));
    let mut wrt = Runtime::new(w_cfg.clone(), LogicalTime::from_millis(0)).expect("wrt");
    wrt.attach_thread(AttachThreadSpec::new(
        root.clone(),
        PersistenceMode::Durable,
    ))
    .expect("root");
    let mut cspec = AttachThreadSpec::new(c_dur_active.clone(), PersistenceMode::Durable);
    cspec.parent_thread_id = Some(root.clone());
    wrt.attach_thread(cspec).expect("child");
    wrt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p-c"),
        c_dur_active.clone(),
        "run",
    )))
    .expect("p-c");
    wrt.step(LogicalTime::from_millis(10)).expect("s");
    wrt.ingest_command(RuntimeCommand::Wait(WaitCommand {
        command_id: CommandId::new("cmd-wait-standalone"),
        thread_id: root.clone(),
        targets: vec![c_dur_active.clone()],
        mode: WaitMode::All,
        timeout_ms: Some(10_000),
    }))
    .expect("wait cmd");
    wrt.step(LogicalTime::from_millis(20)).expect("s");
    let (w_restored, w_out) = Runtime::restore(
        w_cfg,
        wrt.snapshot(),
        collect_transcripts(&wrt),
        LogicalTime::from_millis(30),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect("restore wait cmd");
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

#[derive(Debug, Clone, Copy)]
enum CrashPoint {
    Point1WalToolStartedBeforeResult,
    Point2AssistantResponseBeforeTurnEnd,
    Point3CommandCommittedBeforeRunModel,
    Point4CommitBatchMidTransactionRollback,
    Point5CreateOrForkPersistedBeforeParentUpdate,
    Point5bPendingCreateInCheckpoint,
    Point6WalApprovalRequestedBeforeResolve,
    Point7ResolveApprovalApproveWalToolStartedBeforeResult,
}

struct CrashPointCase {
    point: CrashPoint,
    name: &'static str,
    restore_policy: RestorePolicy,
    expected_root_status: ThreadStatus,
    expected_side_effect: Option<SideEffectStatus>,
    expect_reemitted_approval: bool,
    expect_delete_orphan: bool,
}

#[test]
fn seven_point_table_driven_crash_recovery_matrix_and_stale_incarnation_fencing() {
    let cases = [
        CrashPointCase {
            point: CrashPoint::Point1WalToolStartedBeforeResult,
            name: "point_1_wal_tool_started_before_tool_result",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::Unknown),
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point2AssistantResponseBeforeTurnEnd,
            name: "point_2_assistant_response_before_turn_end",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point3CommandCommittedBeforeRunModel,
            name: "point_3_command_committed_before_run_model",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point4CommitBatchMidTransactionRollback,
            name: "point_4_commit_batch_mid_tx_rollback",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Idle,
            expected_side_effect: None,
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point5CreateOrForkPersistedBeforeParentUpdate,
            name: "point_5_create_fork_persisted_before_parent_update",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
            expect_delete_orphan: true,
        },
        CrashPointCase {
            point: CrashPoint::Point5bPendingCreateInCheckpoint,
            name: "point_5b_pending_create_in_checkpoint",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::Unknown),
            expect_reemitted_approval: false,
            expect_delete_orphan: true,
        },
        CrashPointCase {
            point: CrashPoint::Point6WalApprovalRequestedBeforeResolve,
            name: "point_6_wal_approval_requested_before_resolve_preserve",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::WaitingApproval,
            expected_side_effect: None,
            expect_reemitted_approval: true,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point6WalApprovalRequestedBeforeResolve,
            name: "point_6b_wal_approval_requested_before_resolve_expire_policy",
            restore_policy: RestorePolicy::ExpireApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::None),
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
        CrashPointCase {
            point: CrashPoint::Point7ResolveApprovalApproveWalToolStartedBeforeResult,
            name: "point_7_resolve_approve_wal_tool_started_before_result",
            restore_policy: RestorePolicy::PreserveValidApprovals,
            expected_root_status: ThreadStatus::Errored,
            expected_side_effect: Some(SideEffectStatus::Unknown),
            expect_reemitted_approval: false,
            expect_delete_orphan: false,
        },
    ];

    for case in cases {
        let mut config = RuntimeConfig::new(SessionId::new(format!("sess-matrix-{}", case.name)));
        config.enable_collab_tools = true;
        config.tools = vec![seq_write_tool("edit_file")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(10)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach");

        let mut disk = SimulatedDisk::default();
        let mut stale_results: Vec<OperationResult> = Vec::new();
        let mut stale_approval_cmd: Option<ResolveApprovalCommand> = None;

        match case.point {
            CrashPoint::Point1WalToolStartedBeforeResult => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "edit file",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id.clone(),
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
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
                let p2 = find_persist(&s2.operations).unwrap();
                disk.commit(&p2);
                rt.ingest_result(OperationResult::persist_ok(
                    p2.runtime_incarnation,
                    p2.operation_id,
                    p2.thread_id,
                    p2.batch.checkpoint_id,
                ))
                .unwrap();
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
                let p3 = find_persist(&s3.operations).expect("WAL ToolStarted");
                disk.commit(&p3);
                rt.ingest_result(OperationResult::persist_ok(
                    p3.runtime_incarnation,
                    p3.operation_id,
                    p3.thread_id.clone(),
                    p3.batch.checkpoint_id,
                ))
                .unwrap();
                let s4 = rt.step(LogicalTime::from_millis(50)).unwrap();
                let t1 = find_run_tools(&s4.operations, &root).remove(0);
                stale_results.push(OperationResult::tool_ok(
                    t1.runtime_incarnation,
                    t1.operation_id,
                    root.clone(),
                    t1.run_id,
                    t1.step_id,
                    t1.call_id,
                    json!({"written": true}),
                ));
                stale_results.push(OperationResult::persist_ok(
                    p3.runtime_incarnation,
                    p3.operation_id,
                    p3.thread_id,
                    p3.batch.checkpoint_id,
                ));
            }
            CrashPoint::Point2AssistantResponseBeforeTurnEnd => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "analyze then edit",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
                // Queue a FollowUp OR return tool_calls -> assistant response persisted before turn ends.
                rt.ingest_command(RuntimeCommand::FollowUp(FollowUpCommand::text(
                    CommandId::new("fu-1"),
                    root.clone(),
                    "and summarize",
                )))
                .unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-auth-only"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "a.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                let p2 = find_persist(&s2.operations).expect("assistant response committed");
                disk.commit(&p2);
                stale_results.push(OperationResult::authorize_tool_ok(
                    a1.runtime_incarnation,
                    a1.operation_id,
                    root.clone(),
                    a1.run_id,
                    a1.step_id,
                    a1.call_id,
                    ToolAuthorizationDecision::allow(json!({"path": "a.rs"})).unwrap(),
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
            CrashPoint::Point3CommandCommittedBeforeRunModel => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "start work",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).expect("prompt committed");
                disk.commit(&p1);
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
                stale_results.push(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ));
            }
            CrashPoint::Point4CommitBatchMidTransactionRollback => {
                // Commit Checkpoint 1 cleanly (Idle settled turn).
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "turn 1",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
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
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let p2 = find_persist(&s2.operations).unwrap();
                disk.commit(&p2);
                rt.ingest_result(OperationResult::persist_ok(
                    p2.runtime_incarnation,
                    p2.operation_id,
                    p2.thread_id,
                    p2.batch.checkpoint_id,
                ))
                .unwrap();

                // Start turn 2 -> CommitBatch rolls back mid-transaction (NEVER commits to disk!).
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p2-rolled-back"),
                    root.clone(),
                    "turn 2 rolled back",
                )))
                .unwrap();
                let s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
                let p3_rolled_back = find_persist(&s3.operations).unwrap();
                let m2 = find_model(&s3.operations, &root).unwrap();
                // Do NOT call disk.commit(&p3_rolled_back) -> disk atomically stays at p2!
                stale_results.push(OperationResult::persist_ok(
                    p3_rolled_back.runtime_incarnation,
                    p3_rolled_back.operation_id,
                    p3_rolled_back.thread_id,
                    p3_rolled_back.batch.checkpoint_id,
                ));
                stale_results.push(OperationResult::model_ok(
                    m2.runtime_incarnation,
                    m2.operation_id,
                    root.clone(),
                    m2.run_id,
                    m2.step_id,
                    m2.attempt,
                    false,
                    ModelResponse::from_message(CanonicalMessage::text(
                        MessageRole::Assistant,
                        "rolled back model",
                    )),
                ));
            }
            CrashPoint::Point5CreateOrForkPersistedBeforeParentUpdate => {
                // Start turn 1 and immediately return `spawn_agent(fork, durable)` BEFORE p1 is
                // acknowledged so parent hits the WAL barrier (`AwaitingWalForFork`) in s2, commits
                // p2 atomically, then emits `ForkThread` in s3. `ForkThread` lands on disk BEFORE
                // parent's next CommitBatch updates checkpoint!
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "seed before fork",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-fork"),
                        name: TOOL_SPAWN_AGENT.to_string(),
                        arguments: json!({"mode": "fork", "persistence_mode": "durable"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                // Still before p1 ack -> hits AwaitingWalForFork.
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                assert!(
                    !s2.operations
                        .iter()
                        .any(|op| matches!(op, Operation::ForkThread(_))),
                    "ForkThread must wait for WAL commit before dispatching"
                );
                // Ack p1 (now persisted_watermark == EntryId(1) == safe fork seed!) and step ->
                // emits ForkThread AND commits p2 (with assistant entry + PendingChildCreate)!
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
                let s3 = rt.step(LogicalTime::from_millis(40)).unwrap();
                let fork_op = s3
                    .operations
                    .iter()
                    .find_map(|op| match op {
                        Operation::ForkThread(f) => Some(f.clone()),
                        _ => None,
                    })
                    .expect("ForkThread op");
                // Crash AFTER ForkThread landed on disk, BEFORE parent's p3 checkpoint update!
                // Wait: disk has p1 (before child existed in checkpoint) PLUS the disk orphan child,
                // OR p2 (before parent got fork_thread_ok). Here p2 commits parent's assistant message
                // with `PendingChildCreate` — let's test BOTH:
                // 1) Disk checkpoint BEFORE child was recorded in checkpoint (`disk.checkpoint` = p1,
                //    `disk.disk_orphans` = [fork_op.thread_id]) -> disk orphan DeleteThread emitted!
                // 2) For this matrix row we also keep `p2` uncommitted to test classic Crash Point 5
                //    ("CreateThread/ForkThread persisted before parent checkpoint updated")!
                // Note: with p1 on disk (root in AwaitModel), root's side effect is None while
                // disk orphan cleanup emits DeleteThread!
                disk.record_orphan_thread(fork_op.thread_id.clone());
                stale_results.push(OperationResult::fork_thread_ok(
                    fork_op.runtime_incarnation,
                    fork_op.operation_id,
                    fork_op.thread_id.clone(),
                ));
                stale_results.push(OperationResult::create_thread_ok(
                    RuntimeIncarnation(1),
                    OperationId(999),
                    fork_op.thread_id,
                ));
            }
            CrashPoint::Point5bPendingCreateInCheckpoint => {
                // Durable parent spawns a Fresh durable child -> CreateThread is in flight AND
                // parent's CommitBatch commits with child in PendingCreate + parent PendingChildCreate!
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "spawn durable fresh child",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-create"),
                        name: TOOL_SPAWN_AGENT.to_string(),
                        arguments: json!({"mode": "fresh", "persistence_mode": "durable"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let create_op = s2
                    .operations
                    .iter()
                    .find_map(|op| match op {
                        Operation::CreateThread(c) => Some(c.clone()),
                        _ => None,
                    })
                    .expect("CreateThread op");
                let p2 = find_persist(&s2.operations).expect("p2 with PendingCreate");
                disk.commit(&p2);
                stale_results.push(OperationResult::create_thread_ok(
                    create_op.runtime_incarnation,
                    create_op.operation_id,
                    create_op.thread_id,
                ));
            }
            CrashPoint::Point6WalApprovalRequestedBeforeResolve => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "approve edit",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-appr-6"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "main.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                let p2 = find_persist(&s2.operations).unwrap();
                disk.commit(&p2);
                rt.ingest_result(OperationResult::persist_ok(
                    p2.runtime_incarnation,
                    p2.operation_id,
                    p2.thread_id,
                    p2.batch.checkpoint_id,
                ))
                .unwrap();
                let dec = ToolAuthorizationDecision::require_approval(
                    json!({"path": "main.rs"}),
                    "pol-6",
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
                let p3 = find_persist(&s3.operations).expect("WAL ApprovalRequested");
                disk.commit(&p3);
                rt.ingest_result(OperationResult::persist_ok(
                    p3.runtime_incarnation,
                    p3.operation_id,
                    p3.thread_id.clone(),
                    p3.batch.checkpoint_id,
                ))
                .unwrap();
                let s4 = rt.step(LogicalTime::from_millis(50)).unwrap();
                let appr_op = find_approvals(&s4.operations, &root).remove(0);
                stale_approval_cmd = Some(ResolveApprovalCommand {
                    command_id: CommandId::new("stale-resolve-6"),
                    thread_id: root.clone(),
                    runtime_incarnation: RuntimeIncarnation(1),
                    operation_id: appr_op.operation_id,
                    call_id: appr_op.call_id,
                    args_hash: hash,
                    policy_version: "pol-6".to_string(),
                    decision: ApprovalDecision::Approve,
                    reason: None,
                });
                stale_results.push(OperationResult::persist_ok(
                    p3.runtime_incarnation,
                    p3.operation_id,
                    p3.thread_id,
                    p3.batch.checkpoint_id,
                ));
            }
            CrashPoint::Point7ResolveApprovalApproveWalToolStartedBeforeResult => {
                rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
                    CommandId::new("p1"),
                    root.clone(),
                    "approve then crash mid tool",
                )))
                .unwrap();
                let s1 = rt.step(LogicalTime::from_millis(20)).unwrap();
                let m1 = find_model(&s1.operations, &root).unwrap();
                let p1 = find_persist(&s1.operations).unwrap();
                disk.commit(&p1);
                rt.ingest_result(OperationResult::persist_ok(
                    p1.runtime_incarnation,
                    p1.operation_id,
                    p1.thread_id,
                    p1.batch.checkpoint_id,
                ))
                .unwrap();
                rt.ingest_result(OperationResult::model_ok(
                    m1.runtime_incarnation,
                    m1.operation_id,
                    root.clone(),
                    m1.run_id,
                    m1.step_id,
                    m1.attempt,
                    false,
                    assistant_tool_calls(vec![ToolCall {
                        call_id: ToolCallId::new("c-appr-7"),
                        name: "edit_file".to_string(),
                        arguments: json!({"path": "danger.rs"}),
                        extra: BTreeMap::new(),
                    }]),
                ))
                .unwrap();
                let s2 = rt.step(LogicalTime::from_millis(30)).unwrap();
                let a1 = find_auths(&s2.operations, &root).remove(0);
                let p2 = find_persist(&s2.operations).unwrap();
                disk.commit(&p2);
                rt.ingest_result(OperationResult::persist_ok(
                    p2.runtime_incarnation,
                    p2.operation_id,
                    p2.thread_id,
                    p2.batch.checkpoint_id,
                ))
                .unwrap();
                let dec = ToolAuthorizationDecision::require_approval(
                    json!({"path": "danger.rs"}),
                    "pol-7",
                )
                .unwrap()
                .with_approval_timeout_ms(60_000);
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
                let p3 = find_persist(&s3.operations).unwrap();
                disk.commit(&p3);
                rt.ingest_result(OperationResult::persist_ok(
                    p3.runtime_incarnation,
                    p3.operation_id,
                    p3.thread_id,
                    p3.batch.checkpoint_id,
                ))
                .unwrap();
                let s4 = rt.step(LogicalTime::from_millis(50)).unwrap();
                let appr_op = find_approvals(&s4.operations, &root).remove(0);

                // User approves -> WAL commits ApprovalResolved(Approved) + ToolStarted!
                let resolve_cmd = ResolveApprovalCommand {
                    command_id: CommandId::new("cmd-approve-7"),
                    thread_id: root.clone(),
                    runtime_incarnation: appr_op.runtime_incarnation,
                    operation_id: appr_op.operation_id,
                    call_id: appr_op.call_id.clone(),
                    args_hash: appr_op.args_hash.clone(),
                    policy_version: appr_op.policy_version.clone(),
                    decision: ApprovalDecision::Approve,
                    reason: None,
                };
                stale_approval_cmd = Some(resolve_cmd.clone());
                rt.ingest_command(RuntimeCommand::ResolveApproval(resolve_cmd))
                    .unwrap();
                let s5 = rt.step(LogicalTime::from_millis(60)).unwrap();
                let p5 = find_persist(&s5.operations).expect("WAL ApprovalResolved + ToolStarted");
                disk.commit(&p5);
                rt.ingest_result(OperationResult::persist_ok(
                    p5.runtime_incarnation,
                    p5.operation_id,
                    p5.thread_id.clone(),
                    p5.batch.checkpoint_id,
                ))
                .unwrap();
                let s6 = rt.step(LogicalTime::from_millis(70)).unwrap();
                let t7 = find_run_tools(&s6.operations, &root).remove(0);
                stale_results.push(OperationResult::tool_ok(
                    t7.runtime_incarnation,
                    t7.operation_id,
                    root.clone(),
                    t7.run_id,
                    t7.step_id,
                    t7.call_id,
                    json!({"mutated": true}),
                ));
                stale_results.push(OperationResult::persist_ok(
                    p5.runtime_incarnation,
                    p5.operation_id,
                    p5.thread_id,
                    p5.batch.checkpoint_id,
                ));
            }
        }

        // --- Execute Restore for this Crash Point ---
        let (mut restored, restore_out) = Runtime::restore_with_orphans(
            config,
            disk.snapshot_roundtrip(),
            disk.transcripts.clone(),
            disk.disk_orphans.clone(),
            LogicalTime::from_millis(200),
            case.restore_policy,
        )
        .unwrap_or_else(|e| panic!("{}: restore failed: {e}", case.name));

        assert_zero_external_replay_ops(&restore_out.operations);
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
        assert_eq!(
            restore_out
                .operations
                .iter()
                .any(|op| matches!(op, Operation::DeleteThread(_))),
            case.expect_delete_orphan,
            "{}",
            case.name
        );

        // Verify paired ToolResult invariants for tool-bearing crash points.
        match case.point {
            CrashPoint::Point1WalToolStartedBeforeResult
            | CrashPoint::Point7ResolveApprovalApproveWalToolStartedBeforeResult => {
                let tr = extract_tool_results(&root_view.transcript);
                assert_eq!(tr.len(), 1, "{}", case.name);
                assert_eq!(tr[0].3, "unknown", "{}", case.name);
                assert_eq!(tr[0].4.as_deref(), Some("interrupted"), "{}", case.name);
            }
            CrashPoint::Point2AssistantResponseBeforeTurnEnd => {
                let tr = extract_tool_results(&root_view.transcript);
                assert_eq!(tr.len(), 1, "{}", case.name);
                assert_eq!(tr[0].3, "none", "{}", case.name);
                assert_eq!(tr[0].4.as_deref(), Some("interrupted"), "{}", case.name);
            }
            CrashPoint::Point4CommitBatchMidTransactionRollback => {
                assert_eq!(root_view.entry_count, 2, "only turn 1 entries exist");
                assert_eq!(
                    root_view.last_run_outcome,
                    Some(RunOutcome::Settled {
                        final_entry_id: Some(EntryId(2)),
                    })
                );
            }
            _ => {}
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
                        ev.payload,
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
fn sequential_waiting_approval_with_trailing_collab_unknown_tool_and_skip_in_tests_restores_quiescently()
 {
    // Subcase A: Sequential batch [deploy (RequireApproval), spawn_agent (PendingCollab)].
    {
        let mut config = RuntimeConfig::new(SessionId::new("seq-quiescent-trailing-collab"));
        config.enable_collab_tools = true;
        config.tools = vec![seq_write_tool("deploy")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach");
        let mut disk = SimulatedDisk::default();

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-a"),
            root.clone(),
            "deploy then spawn",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
        let p1 = find_persist(&s1.operations).expect("p1");
        disk.commit(&p1);
        rt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id,
            p1.batch.checkpoint_id,
        ))
        .expect("p1 ok");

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
                    arguments: json!({"mode": "fresh", "persistence_mode": "ephemeral"}),
                    extra: BTreeMap::new(),
                },
            ]),
        ))
        .expect("model ok");
        let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
        let a1 = find_auths(&s2.operations, &root).remove(0);
        let p2 = find_persist(&s2.operations).expect("p2");
        disk.commit(&p2);
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .expect("p2 ok");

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
        let p3 = find_persist(&s3.operations).expect("p3 WAL");
        disk.commit(&p3);

        // Crash right after approval_requested WAL commit; restore at t=100 (< 60_030).
        let (mut restored, out) = Runtime::restore(
            config,
            disk.snapshot_roundtrip(),
            disk.transcripts.clone(),
            LogicalTime::from_millis(100),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch with trailing PendingCollab MUST restore into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted RequestApproval");
        if let Some(p_restore) = find_persist(&out.operations) {
            restored
                .ingest_result(OperationResult::persist_ok(
                    p_restore.runtime_incarnation,
                    p_restore.operation_id,
                    p_restore.thread_id,
                    p_restore.batch.checkpoint_id,
                ))
                .expect("ack restore persist");
        }

        // Approve deploy -> WAL -> RunTool -> complete -> trailing spawn_agent executes cleanly!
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
        let sr1 = restored.step(LogicalTime::from_millis(110)).expect("sr1");
        let p_wal = find_persist(&sr1.operations).expect("tool WAL");
        restored
            .ingest_result(OperationResult::persist_ok(
                p_wal.runtime_incarnation,
                p_wal.operation_id,
                p_wal.thread_id,
                p_wal.batch.checkpoint_id,
            ))
            .expect("wal ok");
        let sr2 = restored.step(LogicalTime::from_millis(120)).expect("sr2");
        let run_tool = find_run_tools(&sr2.operations, &root).remove(0);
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
        let sr3 = restored.step(LogicalTime::from_millis(130)).expect("sr3");
        assert!(
            sr3.events
                .iter()
                .any(|e| matches!(e.payload, RuntimeEventPayload::ThreadSpawned { .. })),
            "trailing spawn_agent must execute cleanly after approved call completes"
        );
    }

    // Subcase B: Sequential batch [deploy (RequireApproval), bogus_tool (pre-settled unknown_tool)].
    {
        let mut config = RuntimeConfig::new(SessionId::new("seq-quiescent-trailing-unknown"));
        config.tools = vec![seq_write_tool("deploy")];
        config.default_approval_timeout_ms = Some(60_000);

        let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).expect("rt");
        let root = ThreadId::new("root");
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach");
        let mut disk = SimulatedDisk::default();

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-b"),
            root.clone(),
            "deploy then unknown",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
        let p1 = find_persist(&s1.operations).expect("p1");
        disk.commit(&p1);
        rt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id,
            p1.batch.checkpoint_id,
        ))
        .expect("p1 ok");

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
        let p2 = find_persist(&s2.operations).expect("p2");
        disk.commit(&p2);
        rt.ingest_result(OperationResult::persist_ok(
            p2.runtime_incarnation,
            p2.operation_id,
            p2.thread_id,
            p2.batch.checkpoint_id,
        ))
        .expect("p2 ok");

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
        let p3 = find_persist(&s3.operations).expect("p3 WAL");
        disk.commit(&p3);

        let (mut restored, out) = Runtime::restore(
            config,
            disk.snapshot_roundtrip(),
            disk.transcripts.clone(),
            LogicalTime::from_millis(100),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch with trailing pre-settled unknown_tool MUST restore into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted RequestApproval");
        if let Some(p_restore) = find_persist(&out.operations) {
            restored
                .ingest_result(OperationResult::persist_ok(
                    p_restore.runtime_incarnation,
                    p_restore.operation_id,
                    p_restore.thread_id,
                    p_restore.batch.checkpoint_id,
                ))
                .expect("ack restore persist");
        }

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
        let p_wal = find_persist(&sr1.operations).expect("tool WAL");
        restored
            .ingest_result(OperationResult::persist_ok(
                p_wal.runtime_incarnation,
                p_wal.operation_id,
                p_wal.thread_id,
                p_wal.batch.checkpoint_id,
            ))
            .expect("wal ok");
        let sr2 = restored.step(LogicalTime::from_millis(120)).expect("sr2");
        let run_tool = find_run_tools(&sr2.operations, &root).remove(0);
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
        let sr3 = restored.step(LogicalTime::from_millis(130)).expect("sr3");
        assert!(find_model(&sr3.operations, &root).is_some());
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
        rt.attach_thread(AttachThreadSpec::new(
            root.clone(),
            PersistenceMode::Durable,
        ))
        .expect("attach");
        let mut disk = SimulatedDisk::default();

        rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("p-c"),
            root.clone(),
            "spawn then write",
        )))
        .expect("prompt");
        let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
        let m1 = find_model(&s1.operations, &root).expect("m1");
        let p1 = find_persist(&s1.operations).expect("p1");
        disk.commit(&p1);
        rt.ingest_result(OperationResult::persist_ok(
            p1.runtime_incarnation,
            p1.operation_id,
            p1.thread_id,
            p1.batch.checkpoint_id,
        ))
        .expect("p1 ok");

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
                    arguments: json!({"mode": "fresh", "persistence_mode": "ephemeral"}),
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
        let p2 = find_persist(&s2.operations).expect("p2 approval WAL");
        disk.commit(&p2);

        let (mut restored, out) = Runtime::restore(
            config,
            disk.snapshot_roundtrip(),
            disk.transcripts.clone(),
            LogicalTime::from_millis(100),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect("restore");
        assert_zero_external_replay_ops(&out.operations);
        assert_eq!(
            restored.inspect_thread(&root).unwrap().status,
            ThreadStatus::WaitingApproval,
            "Sequential batch under SkipInTests + require_approval_for_spawn with trailing ReadyToRun MUST restore into preserved WaitingApproval"
        );
        let req = find_approvals(&out.operations, &root)
            .pop()
            .expect("re-emitted spawn RequestApproval");
        if let Some(p_restore) = find_persist(&out.operations) {
            restored
                .ingest_result(OperationResult::persist_ok(
                    p_restore.runtime_incarnation,
                    p_restore.operation_id,
                    p_restore.thread_id,
                    p_restore.batch.checkpoint_id,
                ))
                .expect("ack restore persist");
        }

        // Approve spawn_agent -> spawns child -> advances to write_file WAL -> RunTool!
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
                .any(|e| matches!(e.payload, RuntimeEventPayload::ThreadSpawned { .. }))
        );
        let p_wal = find_persist(&sr1.operations).expect("write_file WAL");
        restored
            .ingest_result(OperationResult::persist_ok(
                p_wal.runtime_incarnation,
                p_wal.operation_id,
                p_wal.thread_id,
                p_wal.batch.checkpoint_id,
            ))
            .expect("wal ok");
        let sr2 = restored.step(LogicalTime::from_millis(120)).expect("sr2");
        let run_tool = find_run_tools(&sr2.operations, &root).remove(0);
        assert_eq!(run_tool.call_id, ToolCallId::new("c-write"));
    }
}
