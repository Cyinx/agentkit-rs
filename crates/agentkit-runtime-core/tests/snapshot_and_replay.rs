use std::collections::{BTreeMap, BTreeSet};

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, BlobRef, CanonicalMessage, ColdThreadSpec, CommandId,
    ContentBlock, CoreError, EntryId, IdCounters, LogicalTime, MessageRole, ModelFailureKind,
    ModelResponse, ModelRetryPolicy, Operation, OperationError, OperationResult, PersistenceMode,
    PromptCommand, RestorePolicy, Runtime, RuntimeCommand, RuntimeConfig, RuntimeIncarnation,
    RuntimeSnapshot, SCHEMA_VERSION, SessionId, SetSystemPromptCommand, SideEffectStatus,
    SystemPrompt, ThreadId, ThreadSnapshot, ThreadStatus, TokenUsage, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, jcs_canonicalize, jcs_sha256_hex,
};
use serde_json::json;

fn valid_snapshot() -> RuntimeSnapshot {
    let root = ThreadId::new("root");
    let mut known_thread_ids = BTreeSet::new();
    known_thread_ids.insert(root.clone());

    RuntimeSnapshot {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new("session-snap"),
        runtime_incarnation: RuntimeIncarnation(1),
        last_logical_time: LogicalTime::from_millis(100),
        counters: IdCounters {
            next_operation_id: 2,
            next_run_id: 2,
            next_step_id: 2,
            next_entry_id: 3,
            next_thread_seq: 1,
            next_checkpoint_id: 2,
        },
        known_thread_ids,
        threads: vec![ThreadSnapshot {
            leaf_id: Some(EntryId(2)),
            persisted_watermark: Some(EntryId(2)),
            ..ThreadSnapshot::new(root, PersistenceMode::Durable, ThreadStatus::Idle)
        }],
        owner_fenced: false,
        pending_orphan_deletions: Vec::new(),
    }
}

fn entry(id: u64, parent: Option<u64>, text: &str) -> TranscriptEntry {
    TranscriptEntry {
        entry_id: EntryId(id),
        parent_entry_id: parent.map(EntryId),
        logical_time: LogicalTime::from_millis(id * 10),
        run_id: None,
        step_id: None,
        kind: TranscriptEntryKind::Message {
            message: CanonicalMessage::text(MessageRole::User, text),
        },
    }
}

#[test]
fn unsupported_schema_version_returns_machine_readable_core_error_without_silent_downgrade() {
    let config = RuntimeConfig::new(SessionId::new("session-snap"));

    for bad_version in [0u32, 2, 99, u32::MAX] {
        let mut snap = valid_snapshot();
        snap.schema_version = bad_version;

        let err = Runtime::restore(
            config.clone(),
            snap,
            BTreeMap::new(),
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("unsupported schema version must fail restore");

        assert_eq!(
            err,
            CoreError::UnsupportedSchemaVersion {
                expected: SCHEMA_VERSION,
                actual: bad_version,
            }
        );
        assert_eq!(err.code(), "unsupported_schema_version");
        assert_eq!(err.side_effect_status(), SideEffectStatus::None);
    }

    // Even when a future v2 JSON snapshot changes field layout completely,
    // `RuntimeSnapshot::from_json_str` MUST surface `UnsupportedSchemaVersion` first.
    let breaking_v2_json = r#"{"schema_version": 2, "threads_v2": [{"id": "root"}]}"#;
    let err = RuntimeSnapshot::from_json_str(breaking_v2_json)
        .expect_err("breaking v2 JSON must return UnsupportedSchemaVersion");
    assert_eq!(
        err,
        CoreError::UnsupportedSchemaVersion {
            expected: SCHEMA_VERSION,
            actual: 2,
        }
    );
    assert_eq!(err.code(), "unsupported_schema_version");

    // Missing, null, wrong-typed schema_version, or broken JSON -> CorruptedSnapshot.
    for broken_json in [
        "{not valid json",
        r#"{"session_id": "s1"}"#,
        r#"{"schema_version": null}"#,
        r#"{"schema_version": "1"}"#,
        r#"{"schema_version": -1}"#,
        r#"[]"#,
    ] {
        let err = RuntimeSnapshot::from_json_str(broken_json)
            .expect_err("corrupted snapshot JSON must fail");
        assert!(
            matches!(err, CoreError::CorruptedSnapshot { .. }),
            "expected CorruptedSnapshot for `{broken_json}`, got {err:?}"
        );
        assert_eq!(err.code(), "corrupted_snapshot");
    }
}

#[test]
fn corrupted_thread_ids_and_duplicates_are_rejected_across_attach_cold_and_restore() {
    let config = RuntimeConfig::new(SessionId::new("session-snap"));
    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(0)).unwrap();

    // 1. Empty and whitespace ThreadIds rejected on attach_thread and register_cold_thread.
    for bad_id in ["", "   ", "\t\n"] {
        let err = rt
            .attach_thread(AttachThreadSpec::new(
                ThreadId::new(bad_id),
                PersistenceMode::Durable,
            ))
            .expect_err("empty/whitespace thread_id must fail");
        assert_eq!(err.code(), "invalid_thread_id");

        let err = rt
            .register_cold_thread(ColdThreadSpec {
                thread_id: ThreadId::new(bad_id),
                parent_thread_id: None,
                persisted_watermark: None,
                leaf_id: None,
            })
            .expect_err("empty/whitespace cold thread_id must fail");
        assert_eq!(err.code(), "invalid_thread_id");
    }

    // 2. Self-parent and dangling parent rejected on attach_thread and register_cold_thread.
    let mut self_parent_spec =
        AttachThreadSpec::new(ThreadId::new("self-root"), PersistenceMode::Durable);
    self_parent_spec.parent_thread_id = Some(ThreadId::new("self-root"));
    let err = rt
        .attach_thread(self_parent_spec)
        .expect_err("self-parent must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let mut dangling_spec =
        AttachThreadSpec::new(ThreadId::new("orphan-child"), PersistenceMode::Durable);
    dangling_spec.parent_thread_id = Some(ThreadId::new("nonexistent-parent"));
    let err = rt
        .attach_thread(dangling_spec)
        .expect_err("dangling parent must fail");
    assert_eq!(err.code(), "thread_not_found");

    let mut empty_parent_spec = AttachThreadSpec::new(
        ThreadId::new("empty-parent-child"),
        PersistenceMode::Durable,
    );
    empty_parent_spec.parent_thread_id = Some(ThreadId::new("  "));
    let err = rt
        .attach_thread(empty_parent_spec)
        .expect_err("empty parent must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let err = rt
        .register_cold_thread(ColdThreadSpec {
            thread_id: ThreadId::new("cold-self"),
            parent_thread_id: Some(ThreadId::new("cold-self")),
            persisted_watermark: None,
            leaf_id: None,
        })
        .expect_err("cold self-parent must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let err = rt
        .register_cold_thread(ColdThreadSpec {
            thread_id: ThreadId::new("cold-orphan"),
            parent_thread_id: Some(ThreadId::new("missing-parent")),
            persisted_watermark: None,
            leaf_id: None,
        })
        .expect_err("cold dangling parent must fail");
    assert_eq!(err.code(), "thread_not_found");

    // 3. Duplicate ThreadId rejected across attach_thread and register_cold_thread.
    rt.attach_thread(AttachThreadSpec::new(
        ThreadId::new("root"),
        PersistenceMode::Durable,
    ))
    .unwrap();
    let dup_err = rt
        .attach_thread(AttachThreadSpec::new(
            ThreadId::new("root"),
            PersistenceMode::Durable,
        ))
        .expect_err("duplicate attach must fail");
    assert_eq!(dup_err.code(), "duplicate_thread_id");

    let cold_dup_err = rt
        .register_cold_thread(ColdThreadSpec {
            thread_id: ThreadId::new("root"),
            parent_thread_id: None,
            persisted_watermark: None,
            leaf_id: None,
        })
        .expect_err("duplicate cold register must fail");
    assert_eq!(cold_dup_err.code(), "duplicate_thread_id");

    // 4. Restore rejects duplicate ThreadId, empty ThreadId in threads, known_thread_ids,
    //    parent_thread_id, and attached_transcripts.
    let mut dup_snap = valid_snapshot();
    dup_snap.threads.push(dup_snap.threads[0].clone());
    let err = Runtime::restore(
        config.clone(),
        dup_snap.clone(),
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("duplicate thread in snapshot must fail");
    assert_eq!(err.code(), "duplicate_thread_id");

    let dup_json = serde_json::to_string(&dup_snap).unwrap();
    let err = RuntimeSnapshot::from_json_str(&dup_json)
        .expect_err("from_json_str must also reject duplicate thread_id");
    assert_eq!(err.code(), "duplicate_thread_id");

    let mut empty_tid_snap = valid_snapshot();
    empty_tid_snap.threads[0].thread_id = ThreadId::new("  ");
    let err = Runtime::restore(
        config.clone(),
        empty_tid_snap,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("empty thread_id in snapshot must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let mut empty_known_snap = valid_snapshot();
    empty_known_snap.known_thread_ids.insert(ThreadId::new(""));
    let err = Runtime::restore(
        config.clone(),
        empty_known_snap,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("empty thread_id in known_thread_ids must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let mut empty_parent_snap = valid_snapshot();
    empty_parent_snap.threads[0].parent_thread_id = Some(ThreadId::new(" "));
    let err = Runtime::restore(
        config.clone(),
        empty_parent_snap,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("empty parent_thread_id in snapshot must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let mut transcripts_with_empty_key = BTreeMap::new();
    transcripts_with_empty_key.insert(ThreadId::new(""), vec![]);
    let err = Runtime::restore(
        config,
        valid_snapshot(),
        transcripts_with_empty_key,
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("empty key in attached_transcripts must fail");
    assert_eq!(err.code(), "invalid_thread_id");
}

#[test]
fn corrupted_snapshot_graph_and_invariants_return_corrupted_snapshot_error() {
    let config = RuntimeConfig::new(SessionId::new("session-snap"));

    // 1. Self-parent cycle (root -> root)
    let mut self_cycle = valid_snapshot();
    self_cycle.threads[0].parent_thread_id = Some(ThreadId::new("root"));
    let err = Runtime::restore(
        config.clone(),
        self_cycle,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("self-parent in snapshot must fail");
    assert_eq!(err.code(), "corrupted_snapshot");

    // 2. Multi-node parent cycle (a -> b -> c -> a)
    let mut multi_cycle = valid_snapshot();
    multi_cycle.known_thread_ids = ["a", "b", "c"].into_iter().map(ThreadId::new).collect();
    multi_cycle.threads = vec![
        ThreadSnapshot {
            parent_thread_id: Some(ThreadId::new("c")),
            ..ThreadSnapshot::new(
                ThreadId::new("a"),
                PersistenceMode::Durable,
                ThreadStatus::Idle,
            )
        },
        ThreadSnapshot {
            parent_thread_id: Some(ThreadId::new("a")),
            ..ThreadSnapshot::new(
                ThreadId::new("b"),
                PersistenceMode::Durable,
                ThreadStatus::Idle,
            )
        },
        ThreadSnapshot {
            parent_thread_id: Some(ThreadId::new("b")),
            ..ThreadSnapshot::new(
                ThreadId::new("c"),
                PersistenceMode::Durable,
                ThreadStatus::Idle,
            )
        },
    ];
    let err = Runtime::restore(
        config.clone(),
        multi_cycle.clone(),
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("parent cycle must fail");
    assert_eq!(err.code(), "corrupted_snapshot");
    assert_eq!(
        RuntimeSnapshot::from_json_value(serde_json::to_value(&multi_cycle).unwrap())
            .expect_err("from_json_value must reject cycle")
            .code(),
        "corrupted_snapshot"
    );

    // 3. Dangling parent reference
    let mut dangling_parent = valid_snapshot();
    dangling_parent.threads[0].parent_thread_id = Some(ThreadId::new("ghost"));
    let err = Runtime::restore(
        config.clone(),
        dangling_parent,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("dangling parent must fail");
    assert_eq!(err.code(), "corrupted_snapshot");

    // 4. Thread present in `threads` but absent from `known_thread_ids`
    let mut missing_known = valid_snapshot();
    missing_known.known_thread_ids.clear();
    let err = Runtime::restore(
        config.clone(),
        missing_known,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("thread missing from known_thread_ids must fail");
    assert_eq!(err.code(), "corrupted_snapshot");

    // 5. Mismatched session_id and empty session_id
    let mut wrong_session = valid_snapshot();
    wrong_session.session_id = SessionId::new("other-session");
    let err = Runtime::restore(
        config.clone(),
        wrong_session,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("mismatched session_id must fail");
    assert_eq!(err.code(), "corrupted_snapshot");

    let mut empty_session = valid_snapshot();
    empty_session.session_id = SessionId::new("  ");
    assert_eq!(
        RuntimeSnapshot::from_json_value(serde_json::to_value(&empty_session).unwrap())
            .expect_err("empty session_id must fail")
            .code(),
        "corrupted_snapshot"
    );

    // 6. Zero runtime_incarnation or zero IdCounters
    let mut zero_inc = valid_snapshot();
    zero_inc.runtime_incarnation = RuntimeIncarnation(0);
    let err = Runtime::restore(
        config.clone(),
        zero_inc,
        BTreeMap::new(),
        LogicalTime::from_millis(200),
        RestorePolicy::PreserveValidApprovals,
    )
    .expect_err("zero runtime_incarnation must fail");
    assert_eq!(err.code(), "corrupted_snapshot");

    for field in [
        "next_operation_id",
        "next_run_id",
        "next_step_id",
        "next_entry_id",
        "next_thread_seq",
        "next_checkpoint_id",
    ] {
        let mut snap_val = serde_json::to_value(valid_snapshot()).unwrap();
        snap_val["counters"][field] = json!(0);
        let err = RuntimeSnapshot::from_json_value(snap_val)
            .expect_err("zero counter must fail snapshot validation");
        assert_eq!(err.code(), "corrupted_snapshot", "for counter `{field}`");
    }

    // 7. Corrupted watermarks & entry counter bounds
    let mut wm_gt_leaf = valid_snapshot();
    wm_gt_leaf.threads[0].leaf_id = Some(EntryId(1));
    wm_gt_leaf.threads[0].persisted_watermark = Some(EntryId(2));
    assert_eq!(
        Runtime::restore(
            config.clone(),
            wm_gt_leaf,
            BTreeMap::new(),
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("watermark > leaf_id must fail")
        .code(),
        "corrupted_snapshot"
    );

    let mut wm_without_leaf = valid_snapshot();
    wm_without_leaf.threads[0].leaf_id = None;
    wm_without_leaf.threads[0].persisted_watermark = Some(EntryId(1));
    assert_eq!(
        Runtime::restore(
            config.clone(),
            wm_without_leaf,
            BTreeMap::new(),
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("watermark without leaf_id must fail")
        .code(),
        "corrupted_snapshot"
    );

    let mut leaf_ge_next = valid_snapshot();
    leaf_ge_next.threads[0].leaf_id = Some(EntryId(3)); // counters.next_entry_id is 3
    leaf_ge_next.threads[0].persisted_watermark = Some(EntryId(3));
    assert_eq!(
        Runtime::restore(
            config.clone(),
            leaf_ge_next,
            BTreeMap::new(),
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("leaf_id >= next_entry_id must fail")
        .code(),
        "corrupted_snapshot"
    );

    // 8. Attached transcripts with unknown thread_id or non-increasing entry_ids
    let mut unknown_tx = BTreeMap::new();
    unknown_tx.insert(ThreadId::new("unlisted-thread"), vec![entry(1, None, "hi")]);
    assert_eq!(
        Runtime::restore(
            config.clone(),
            valid_snapshot(),
            unknown_tx,
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("transcript for unlisted thread must fail")
        .code(),
        "corrupted_snapshot"
    );

    let mut dup_entries = BTreeMap::new();
    dup_entries.insert(
        ThreadId::new("root"),
        vec![entry(1, None, "a"), entry(1, Some(1), "dup")],
    );
    assert_eq!(
        Runtime::restore(
            config,
            valid_snapshot(),
            dup_entries,
            LogicalTime::from_millis(200),
            RestorePolicy::PreserveValidApprovals,
        )
        .expect_err("non-increasing entry_ids in transcript must fail")
        .code(),
        "corrupted_snapshot"
    );
}

#[derive(Debug, PartialEq, Eq)]
struct ReplayTranscript {
    step_outputs_jcs: Vec<String>,
    step_outputs_sha256: Vec<String>,
    snapshots_jcs: Vec<String>,
    snapshots_sha256: Vec<String>,
    graph_views_jcs: Vec<String>,
    emitted_op_ids: Vec<u64>,
    final_incarnation: RuntimeIncarnation,
    final_counters: IdCounters,
}

fn execute_deterministic_replay_trace() -> ReplayTranscript {
    let mut config = RuntimeConfig::new(SessionId::new("session-deterministic-replay"));
    config.default_system_prompt = Some(SystemPrompt::new("Base deterministic system prompt."));
    config.model_retry_policy = ModelRetryPolicy::default()
        .with_max_retries(2)
        .with_initial_backoff_ms(200)
        .with_max_backoff_ms(2_000)
        .with_backoff_multiplier(2);
    config.model_timeout_ms = Some(10_000);
    config.run_timeout_ms = Some(60_000);
    config.tools = vec![ToolSpec {
        name: "read_file".to_string(),
        read_only: true,
        sequential: false,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::from([("tier".to_string(), json!("safe"))]),
    }];

    let mut rt = Runtime::new(config.clone(), LogicalTime::from_millis(100)).unwrap();

    let root_id = ThreadId::new("root");
    let child_id = ThreadId::new("root/child-1");
    let scratch_id = ThreadId::new("scratch");

    rt.attach_thread(AttachThreadSpec::new(
        root_id.clone(),
        PersistenceMode::Durable,
    ))
    .unwrap();

    let mut child_spec = AttachThreadSpec::new(child_id.clone(), PersistenceMode::Durable);
    child_spec.parent_thread_id = Some(root_id.clone());
    rt.attach_thread(child_spec).unwrap();

    rt.attach_thread(AttachThreadSpec::new(
        scratch_id.clone(),
        PersistenceMode::Ephemeral,
    ))
    .unwrap();

    let mut step_outputs_jcs = Vec::new();
    let mut step_outputs_sha256 = Vec::new();
    let mut snapshots_jcs = Vec::new();
    let mut snapshots_sha256 = Vec::new();
    let mut graph_views_jcs = Vec::new();
    let mut emitted_op_ids = Vec::new();

    let mut record = |rt: &Runtime, step_out: &agentkit_runtime_core::StepOutput| {
        for op in &step_out.operations {
            emitted_op_ids.push(op.operation_id().0);
        }
        let step_jcs = jcs_canonicalize(step_out).expect("JCS step output");
        let step_hash = jcs_sha256_hex(step_out).expect("JCS sha256 step output");
        let snap = rt.snapshot();
        let snap_jcs = jcs_canonicalize(&snap).expect("JCS snapshot");
        let snap_hash = jcs_sha256_hex(&snap).expect("JCS sha256 snapshot");
        // Verify snapshot JCS round-trips cleanly through `from_json_str` with identical digest.
        let reparsed = RuntimeSnapshot::from_json_str(&snap_jcs).expect("reparse JCS snapshot");
        assert_eq!(reparsed, snap);
        assert_eq!(jcs_sha256_hex(&reparsed).unwrap(), snap_hash);

        let graph_jcs = jcs_canonicalize(&rt.inspect_graph()).expect("JCS graph view");

        step_outputs_jcs.push(step_jcs);
        step_outputs_sha256.push(step_hash);
        snapshots_jcs.push(snap_jcs);
        snapshots_sha256.push(snap_hash);
        graph_views_jcs.push(graph_jcs);
    };

    // Tick 1 (100ms): SetSystemPrompt + rich Prompt (Text + BlobRef + Unknown) on root, Prompt on scratch.
    rt.ingest_command(RuntimeCommand::SetSystemPrompt(
        SetSystemPromptCommand::new(
            CommandId::new("cmd-sys-1"),
            root_id.clone(),
            "Pinned deterministic instructions v2.",
        ),
    ))
    .unwrap();

    let blob_block = ContentBlock::BlobRef {
        blob: BlobRef {
            id: "blob-img-1".to_string(),
            media_type: "image/png".to_string(),
            byte_size: 1024,
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_string(),
        },
        extra: BTreeMap::from([("caption".to_string(), json!("architecture"))]),
    };
    let unknown_block: ContentBlock = serde_json::from_value(json!({
        "type": "thinking",
        "thinking": "opaque user block",
        "signature": "sig-01"
    }))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand {
        command_id: CommandId::new("cmd-root-1"),
        thread_id: root_id.clone(),
        content: vec![
            ContentBlock::text("Analyze attachment"),
            blob_block.clone(),
            unknown_block.clone(),
        ],
        metadata: BTreeMap::from([("source".to_string(), json!("web"))]),
    }))
    .unwrap();

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-scratch-1"),
        scratch_id.clone(),
        "Quick scratch check",
    )))
    .unwrap();

    let s1 = rt.step(LogicalTime::from_millis(100)).unwrap();
    record(&rt, &s1);

    let root_model_op1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root_id => Some(m.clone()),
            _ => None,
        })
        .expect("root RunModel op");
    // Verify BlobRef and Unknown content blocks flowed losslessly into RunModel messages.
    assert_eq!(root_model_op1.messages[1].content[1], blob_block);
    assert_eq!(root_model_op1.messages[1].content[2], unknown_block);

    let scratch_model_op = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == scratch_id => Some(m.clone()),
            _ => None,
        })
        .expect("scratch RunModel op");
    let persist_op1 = s1
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("initial PersistCommitBatch for durable root");

    // Tick 2 (120ms): Persist ok, root rate-limited (schedules retry at 520ms), scratch settles.
    rt.ingest_result(OperationResult::persist_ok(
        persist_op1.runtime_incarnation,
        persist_op1.operation_id,
        persist_op1.thread_id.clone(),
        persist_op1.batch.checkpoint_id,
    ))
    .unwrap();
    rt.ingest_result(OperationResult::model_err(
        root_model_op1.runtime_incarnation,
        root_model_op1.operation_id,
        root_id.clone(),
        root_model_op1.run_id,
        root_model_op1.step_id,
        root_model_op1.attempt,
        false,
        OperationError::model(ModelFailureKind::RateLimited, "429").with_retry_after_ms(400),
    ))
    .unwrap();

    let scratch_resp = ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content: vec![ContentBlock::text("Scratch done"), unknown_block.clone()],
            provider_metadata: BTreeMap::from([("provider".to_string(), json!({"id": "resp_s1"}))]),
            extra: BTreeMap::from([("opaque".to_string(), json!({"flag": null}))]),
        },
        tool_calls: Vec::new(),
        stop_reason: Some("end_turn".to_string()),
        usage: Some(TokenUsage {
            input_tokens: 40,
            output_tokens: 12,
            cache_read_tokens: Some(0),
            cache_write_tokens: None,
        }),
        provider_metadata: BTreeMap::from([("vendor".to_string(), json!("fake-v1"))]),
        extra: BTreeMap::new(),
    };
    let scratch_ok = OperationResult::model_ok(
        scratch_model_op.runtime_incarnation,
        scratch_model_op.operation_id,
        scratch_id.clone(),
        scratch_model_op.run_id,
        scratch_model_op.step_id,
        scratch_model_op.attempt,
        true,
        scratch_resp,
    );
    rt.ingest_result(scratch_ok.clone()).unwrap();

    let s2 = rt.step(LogicalTime::from_millis(120)).unwrap();
    assert_eq!(s2.next_wakeup, Some(LogicalTime::from_millis(520)));
    record(&rt, &s2);

    // Tick 3 (520ms): Exact retry deadline triggers attempt 2 for root.
    let s3 = rt.step(LogicalTime::from_millis(520)).unwrap();
    record(&rt, &s3);
    let root_model_op2 = s3
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root_id => Some(m.clone()),
            _ => None,
        })
        .expect("retry attempt 2 RunModel");
    assert_eq!(root_model_op2.attempt, 2);

    // Tick 4 (550ms): Root attempt 2 succeeds + duplicate result for scratch ignored diagnostically.
    let root_resp = ModelResponse {
        message: CanonicalMessage {
            role: MessageRole::Assistant,
            content: vec![ContentBlock::text("Root analysis complete"), blob_block],
            provider_metadata: BTreeMap::from([("trace".to_string(), json!({"b": 2, "a": 1}))]),
            extra: BTreeMap::from([("cost_tier".to_string(), json!("standard"))]),
        },
        tool_calls: Vec::new(),
        stop_reason: Some("end_turn".to_string()),
        usage: Some(TokenUsage {
            input_tokens: 100,
            output_tokens: 55,
            cache_read_tokens: Some(20),
            cache_write_tokens: Some(10),
        }),
        provider_metadata: BTreeMap::new(),
        extra: BTreeMap::new(),
    };
    rt.ingest_result(OperationResult::model_ok(
        root_model_op2.runtime_incarnation,
        root_model_op2.operation_id,
        root_id.clone(),
        root_model_op2.run_id,
        root_model_op2.step_id,
        root_model_op2.attempt,
        false,
        root_resp,
    ))
    .unwrap();
    rt.ingest_result(scratch_ok).unwrap(); // Duplicate async race

    let s4 = rt.step(LogicalTime::from_millis(550)).unwrap();
    record(&rt, &s4);
    let persist_op2 = s4
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::PersistCommitBatch(p) => Some(p.clone()),
            _ => None,
        })
        .expect("second PersistCommitBatch");

    // Tick 5 (560ms): Persist ok + start prompt on child thread, then abort at 580ms + late result at 590ms.
    rt.ingest_result(OperationResult::persist_ok(
        persist_op2.runtime_incarnation,
        persist_op2.operation_id,
        persist_op2.thread_id.clone(),
        persist_op2.batch.checkpoint_id,
    ))
    .unwrap();
    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("cmd-child-1"),
        child_id.clone(),
        "Child task to abort",
    )))
    .unwrap();
    let s5 = rt.step(LogicalTime::from_millis(560)).unwrap();
    record(&rt, &s5);
    let child_op = s5
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == child_id => Some(m.clone()),
            _ => None,
        })
        .expect("child RunModel");

    rt.ingest_command(RuntimeCommand::Abort(AbortCommand {
        command_id: CommandId::new("cmd-abort-child"),
        thread_id: child_id.clone(),
        reason: Some("no_longer_needed".to_string()),
    }))
    .unwrap();
    let s6 = rt.step(LogicalTime::from_millis(580)).unwrap();
    record(&rt, &s6);

    rt.ingest_result(OperationResult::model_ok(
        child_op.runtime_incarnation,
        child_op.operation_id,
        child_id.clone(),
        child_op.run_id,
        child_op.step_id,
        child_op.attempt,
        false,
        ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "too late")),
    ))
    .unwrap();
    let s7 = rt.step(LogicalTime::from_millis(590)).unwrap();
    record(&rt, &s7);

    // Tick 6 (restore at 650ms): Serialize snapshot via JCS, restore into fresh Runtime,
    // ingest stale incarnation-1 receipt, and complete one more prompt in incarnation 2.
    let pre_restore_snap = rt.snapshot();
    let snap_json = jcs_canonicalize(&pre_restore_snap).unwrap();
    let decoded_snap = RuntimeSnapshot::from_json_str(&snap_json).unwrap();
    let mut transcripts = BTreeMap::new();
    for tid in [&root_id, &child_id, &scratch_id] {
        transcripts.insert(tid.clone(), rt.inspect_thread(tid).unwrap().transcript);
    }

    let (mut restored, restore_out) = Runtime::restore(
        config,
        decoded_snap,
        transcripts,
        LogicalTime::from_millis(650),
        RestorePolicy::PreserveValidApprovals,
    )
    .unwrap();
    record(&restored, &restore_out);

    restored
        .ingest_result(OperationResult::model_ok(
            RuntimeIncarnation(1),
            child_op.operation_id,
            child_id.clone(),
            child_op.run_id,
            child_op.step_id,
            child_op.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(MessageRole::Assistant, "stale")),
        ))
        .unwrap();
    restored
        .ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
            CommandId::new("cmd-post-restore"),
            root_id.clone(),
            "Continue after restore",
        )))
        .unwrap();
    let s8 = restored.step(LogicalTime::from_millis(660)).unwrap();
    record(&restored, &s8);

    let post_restore_op = s8
        .operations
        .iter()
        .find_map(|op| match op {
            Operation::RunModel(m) if m.thread_id == root_id => Some(m.clone()),
            _ => None,
        })
        .expect("post-restore RunModel");
    restored
        .ingest_result(OperationResult::model_ok(
            post_restore_op.runtime_incarnation,
            post_restore_op.operation_id,
            root_id,
            post_restore_op.run_id,
            post_restore_op.step_id,
            post_restore_op.attempt,
            false,
            ModelResponse::from_message(CanonicalMessage::text(
                MessageRole::Assistant,
                "Resumed cleanly",
            )),
        ))
        .unwrap();
    let s9 = restored.step(LogicalTime::from_millis(700)).unwrap();
    record(&restored, &s9);

    let final_snap = restored.snapshot();
    ReplayTranscript {
        step_outputs_jcs,
        step_outputs_sha256,
        snapshots_jcs,
        snapshots_sha256,
        graph_views_jcs,
        emitted_op_ids,
        final_incarnation: final_snap.runtime_incarnation,
        final_counters: final_snap.counters,
    }
}

#[test]
fn deterministic_replay_produces_byte_identical_ids_jcs_hashes_step_outputs_and_snapshots() {
    let baseline = execute_deterministic_replay_trace();
    assert_eq!(baseline.step_outputs_jcs.len(), 10);
    assert_eq!(baseline.final_incarnation, RuntimeIncarnation(2));
    assert!(!baseline.emitted_op_ids.is_empty());

    // Independent replays must match the baseline byte-for-byte on every step, hash, ID, and snapshot.
    for run_idx in 1..5 {
        let replay = execute_deterministic_replay_trace();
        assert_eq!(
            replay, baseline,
            "deterministic replay diverged on independent run #{run_idx}"
        );
    }
}
