use std::collections::{BTreeMap, BTreeSet};

use agentkit_runtime_core::{
    AbortCommand, AttachThreadSpec, BlobRef, CanonicalMessage, CommandId, ContentBlock,
    CoreCheckpoint, CoreError, EntryId, IdCounters, LogicalTime, MessageRole, ModelFailureKind,
    ModelResponse, ModelRetryPolicy, Operation, OperationError, OperationResult, PromptCommand,
    RecoveryPolicy, RunId, Runtime, RuntimeCommand, RuntimeConfig, RuntimeIncarnation,
    SCHEMA_VERSION, SessionId, SetSystemPromptCommand, SideEffectStatus, SystemPrompt,
    ThreadCheckpoint, ThreadId, ThreadStatus, TokenUsage, ToolSpec, TranscriptEntry,
    TranscriptEntryKind, jcs_canonicalize, jcs_sha256_hex,
};
use serde_json::json;

const SESSION_ID: &str = "session-snap";
const ROOT_ID: &str = "root";

fn valid_checkpoint() -> CoreCheckpoint {
    let root = ThreadId::new(ROOT_ID);
    CoreCheckpoint {
        schema_version: SCHEMA_VERSION,
        session_id: SessionId::new(SESSION_ID),
        runtime_incarnation: RuntimeIncarnation(1),
        last_logical_time: LogicalTime::from_millis(100),
        counters: IdCounters {
            next_operation_id: 2,
            next_run_id: 2,
            next_step_id: 2,
            next_entry_id: 3,
            next_thread_seq: 1,
        },
        known_thread_ids: BTreeSet::from([root.clone()]),
        main_slot_queue: Vec::new(),
        sub_slot_queue: Vec::new(),
        threads: vec![ThreadCheckpoint {
            leaf_id: Some(EntryId(2)),
            ..ThreadCheckpoint::new(root, ThreadStatus::Idle)
        }],
    }
}

/// The complete active window of the single thread in [`valid_checkpoint`].
fn valid_active_entries() -> BTreeMap<ThreadId, Vec<TranscriptEntry>> {
    BTreeMap::from([(
        ThreadId::new(ROOT_ID),
        vec![entry(1, None, "first"), entry(2, Some(1), "second")],
    )])
}

/// Runs `Runtime::recover` on `checkpoint` and returns the error it must fail with.
fn recover_error(
    checkpoint: CoreCheckpoint,
    active_entries: BTreeMap<ThreadId, Vec<TranscriptEntry>>,
) -> CoreError {
    Runtime::recover(
        RuntimeConfig::new(SessionId::new(SESSION_ID)),
        checkpoint,
        active_entries,
        LogicalTime::from_millis(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect_err("recover must reject this input")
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
    for bad_version in [0u32, 1, 99, u32::MAX] {
        let mut checkpoint = valid_checkpoint();
        checkpoint.schema_version = bad_version;

        let err = recover_error(checkpoint, valid_active_entries());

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

    // Even when a future schema changes the field layout completely,
    // `CoreCheckpoint::from_json_str` MUST surface `UnsupportedSchemaVersion` first.
    let breaking_future_json = r#"{"schema_version": 3, "threads_v2": [{"id": "root"}]}"#;
    let err = CoreCheckpoint::from_json_str(breaking_future_json)
        .expect_err("breaking future JSON must return UnsupportedSchemaVersion");
    assert_eq!(
        err,
        CoreError::UnsupportedSchemaVersion {
            expected: SCHEMA_VERSION,
            actual: 3,
        }
    );
    assert_eq!(err.code(), "unsupported_schema_version");

    // The current version with an unknown layout is simply corrupted.
    let err = CoreCheckpoint::from_json_str(r#"{"schema_version": 2, "threads_v2": []}"#)
        .expect_err("current version with unknown layout must be corrupted");
    assert_eq!(err.code(), "corrupted_checkpoint");

    // Missing, null, wrong-typed schema_version, or broken JSON -> CorruptedCheckpoint.
    for broken_json in [
        "{not valid json",
        r#"{"session_id": "s1"}"#,
        r#"{"schema_version": null}"#,
        r#"{"schema_version": "2"}"#,
        r#"{"schema_version": -1}"#,
        r#"{"schema_version": 2.5}"#,
        "[]",
    ] {
        let err = CoreCheckpoint::from_json_str(broken_json)
            .expect_err("corrupted checkpoint JSON must fail");
        assert!(
            matches!(err, CoreError::CorruptedCheckpoint { .. }),
            "expected CorruptedCheckpoint for `{broken_json}`, got {err:?}"
        );
        assert_eq!(err.code(), "corrupted_checkpoint");
    }

    // A well-formed v0.2.0 checkpoint round-trips losslessly through JSON.
    let checkpoint = valid_checkpoint();
    let serialized = serde_json::to_string(&checkpoint).unwrap();
    assert_eq!(
        CoreCheckpoint::from_json_str(&serialized).unwrap(),
        checkpoint
    );
}

#[test]
fn invalid_thread_ids_and_duplicates_are_rejected_across_attach_and_recover() {
    let mut rt = Runtime::new(
        RuntimeConfig::new(SessionId::new(SESSION_ID)),
        LogicalTime::from_millis(0),
    )
    .unwrap();

    // 1. Empty and whitespace ThreadIds are rejected on attach_thread.
    for bad_id in ["", "   ", "\t\n"] {
        let err = rt
            .attach_thread(AttachThreadSpec::new(ThreadId::new(bad_id)))
            .expect_err("empty/whitespace thread_id must fail");
        assert_eq!(err.code(), "invalid_thread_id");
    }

    // 2. Self-parent, dangling parent, and empty parent are rejected on attach_thread.
    let mut self_parent_spec = AttachThreadSpec::new(ThreadId::new("self-root"));
    self_parent_spec.parent_thread_id = Some(ThreadId::new("self-root"));
    let err = rt
        .attach_thread(self_parent_spec)
        .expect_err("self-parent must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    let mut dangling_spec = AttachThreadSpec::new(ThreadId::new("orphan-child"));
    dangling_spec.parent_thread_id = Some(ThreadId::new("nonexistent-parent"));
    let err = rt
        .attach_thread(dangling_spec)
        .expect_err("dangling parent must fail");
    assert_eq!(err.code(), "thread_not_found");

    let mut empty_parent_spec = AttachThreadSpec::new(ThreadId::new("empty-parent-child"));
    empty_parent_spec.parent_thread_id = Some(ThreadId::new("  "));
    let err = rt
        .attach_thread(empty_parent_spec)
        .expect_err("empty parent must fail");
    assert_eq!(err.code(), "invalid_thread_id");

    // 3. Duplicate ThreadId is rejected on attach_thread.
    rt.attach_thread(AttachThreadSpec::new(ThreadId::new(ROOT_ID)))
        .unwrap();
    let dup_err = rt
        .attach_thread(AttachThreadSpec::new(ThreadId::new(ROOT_ID)))
        .expect_err("duplicate attach must fail");
    assert_eq!(dup_err.code(), "duplicate_thread_id");

    // 4. recover rejects a duplicate ThreadId, both directly and through JSON.
    let mut duplicate = valid_checkpoint();
    duplicate.threads.push(duplicate.threads[0].clone());
    let err = recover_error(duplicate.clone(), valid_active_entries());
    assert_eq!(err.code(), "duplicate_thread_id");
    let err = CoreCheckpoint::from_json_str(&serde_json::to_string(&duplicate).unwrap())
        .expect_err("from_json_str must also reject duplicate thread_id");
    assert_eq!(err.code(), "duplicate_thread_id");

    // 5. recover rejects empty ThreadIds wherever a checkpoint can reference one.
    let mut empty_thread = valid_checkpoint();
    empty_thread.threads[0].thread_id = ThreadId::new("  ");
    assert_eq!(
        recover_error(empty_thread, valid_active_entries()).code(),
        "invalid_thread_id"
    );

    let mut empty_known = valid_checkpoint();
    empty_known.known_thread_ids.insert(ThreadId::new(""));
    assert_eq!(
        recover_error(empty_known, valid_active_entries()).code(),
        "invalid_thread_id"
    );

    let mut empty_parent = valid_checkpoint();
    empty_parent.threads[0].parent_thread_id = Some(ThreadId::new(" "));
    assert_eq!(
        recover_error(empty_parent, valid_active_entries()).code(),
        "invalid_thread_id"
    );

    let mut empty_slot_waiter = valid_checkpoint();
    empty_slot_waiter.main_slot_queue = vec![ThreadId::new("\t")];
    assert_eq!(
        recover_error(empty_slot_waiter, valid_active_entries()).code(),
        "invalid_thread_id"
    );

    // 6. recover rejects an empty key in `active_entries`.
    let mut empty_key = BTreeMap::new();
    empty_key.insert(ThreadId::new(""), Vec::new());
    assert_eq!(
        recover_error(valid_checkpoint(), empty_key).code(),
        "invalid_thread_id"
    );
}

#[test]
fn corrupted_checkpoint_graph_and_window_invariants_return_corrupted_checkpoint_error() {
    let code_of =
        |checkpoint: CoreCheckpoint| recover_error(checkpoint, valid_active_entries()).code();

    // 1. Self-parent cycle (root -> root).
    let mut self_cycle = valid_checkpoint();
    self_cycle.threads[0].parent_thread_id = Some(ThreadId::new(ROOT_ID));
    assert_eq!(code_of(self_cycle), "corrupted_checkpoint");

    // 2. Multi-node parent cycle (a -> b -> c -> a).
    let mut multi_cycle = valid_checkpoint();
    multi_cycle.known_thread_ids = ["a", "b", "c"].into_iter().map(ThreadId::new).collect();
    multi_cycle.threads = vec![
        ThreadCheckpoint {
            parent_thread_id: Some(ThreadId::new("c")),
            ..ThreadCheckpoint::new(ThreadId::new("a"), ThreadStatus::Idle)
        },
        ThreadCheckpoint {
            parent_thread_id: Some(ThreadId::new("a")),
            ..ThreadCheckpoint::new(ThreadId::new("b"), ThreadStatus::Idle)
        },
        ThreadCheckpoint {
            parent_thread_id: Some(ThreadId::new("b")),
            ..ThreadCheckpoint::new(ThreadId::new("c"), ThreadStatus::Idle)
        },
    ];
    assert_eq!(code_of(multi_cycle), "corrupted_checkpoint");

    // 3. Dangling parent reference.
    let mut dangling_parent = valid_checkpoint();
    dangling_parent.threads[0].parent_thread_id = Some(ThreadId::new("missing"));
    assert_eq!(code_of(dangling_parent), "corrupted_checkpoint");

    // 4. `depth` must match the parent chain, and `forked_from` must name the parent thread.
    let (child, child_entries) = child_of_root();
    let mut wrong_depth = child.clone();
    wrong_depth.threads[1].depth = 2;
    assert_eq!(
        recover_error(wrong_depth, child_entries.clone()).code(),
        "corrupted_checkpoint"
    );

    let mut wrong_fork_parent = child.clone();
    wrong_fork_parent.threads[1].forked_from = Some((ThreadId::new("someone-else"), EntryId(1)));
    assert_eq!(
        recover_error(wrong_fork_parent, child_entries.clone()).code(),
        "corrupted_checkpoint"
    );

    let mut fork_leaf_out_of_range = child.clone();
    fork_leaf_out_of_range.threads[1].forked_from = Some((ThreadId::new(ROOT_ID), EntryId(9)));
    assert_eq!(
        recover_error(fork_leaf_out_of_range, child_entries.clone()).code(),
        "corrupted_checkpoint"
    );

    // A consistent parent/child checkpoint recovers.
    let forked = child.clone();
    Runtime::recover(
        RuntimeConfig::new(SessionId::new(SESSION_ID)),
        forked,
        child_entries,
        LogicalTime::from_millis(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect("consistent parent/child checkpoint must recover");

    // 5. Thread present in `threads` but missing from `known_thread_ids`.
    let mut unlisted = valid_checkpoint();
    unlisted.known_thread_ids.clear();
    assert_eq!(code_of(unlisted), "corrupted_checkpoint");

    // 6. Slot queue referencing a thread outside `known_thread_ids`.
    let mut queued_stranger = valid_checkpoint();
    queued_stranger.sub_slot_queue = vec![ThreadId::new("stranger")];
    assert_eq!(code_of(queued_stranger), "corrupted_checkpoint");

    // 7. Zero incarnation and zero monotonic counters.
    let mut zero_inc = valid_checkpoint();
    zero_inc.runtime_incarnation = RuntimeIncarnation(0);
    assert_eq!(code_of(zero_inc), "corrupted_checkpoint");

    for field in [
        "next_operation_id",
        "next_run_id",
        "next_step_id",
        "next_entry_id",
        "next_thread_seq",
    ] {
        let mut value = serde_json::to_value(valid_checkpoint()).unwrap();
        value["counters"][field] = json!(0);
        let err = CoreCheckpoint::from_json_value(value)
            .expect_err("zero counter must fail checkpoint validation");
        assert_eq!(err.code(), "corrupted_checkpoint", "for counter `{field}`");
    }

    // 8. Window bounds: `active_from_entry_id` never exceeds or outlives `leaf_id`, and ids
    //    stay below the monotonic counters.
    let mut from_without_leaf = valid_checkpoint();
    from_without_leaf.threads[0].leaf_id = None;
    from_without_leaf.threads[0].active_from_entry_id = Some(EntryId(1));
    assert_eq!(code_of(from_without_leaf), "corrupted_checkpoint");

    let mut from_past_leaf = valid_checkpoint();
    from_past_leaf.threads[0].active_from_entry_id = Some(EntryId(3));
    assert_eq!(code_of(from_past_leaf), "corrupted_checkpoint");

    let mut leaf_ge_next = valid_checkpoint();
    leaf_ge_next.threads[0].leaf_id = Some(EntryId(3)); // counters.next_entry_id is 3
    assert_eq!(code_of(leaf_ge_next), "corrupted_checkpoint");

    let mut run_ge_next = valid_checkpoint();
    run_ge_next.threads[0].last_run_id = Some(RunId(2)); // counters.next_run_id is 2
    assert_eq!(code_of(run_ge_next), "corrupted_checkpoint");

    // 9. The checkpoint must belong to the session being recovered, and time may not go back.
    let err = Runtime::recover(
        RuntimeConfig::new(SessionId::new("another-session")),
        valid_checkpoint(),
        valid_active_entries(),
        LogicalTime::from_millis(200),
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect_err("session mismatch must fail");
    assert_eq!(err.code(), "corrupted_checkpoint");

    let err = Runtime::recover(
        RuntimeConfig::new(SessionId::new(SESSION_ID)),
        valid_checkpoint(),
        valid_active_entries(),
        LogicalTime::from_millis(99), // checkpoint.last_logical_time is 100
        RecoveryPolicy::PreserveValidApprovals,
    )
    .expect_err("time going backwards must fail");
    assert_eq!(err.code(), "non_monotonic_time");

    // 10. `active_entries` must be exactly the window the checkpoint describes.
    let unknown_thread =
        BTreeMap::from([(ThreadId::new("unlisted-thread"), vec![entry(1, None, "x")])]);
    assert_eq!(
        recover_error(valid_checkpoint(), unknown_thread).code(),
        "corrupted_checkpoint"
    );

    let mut non_increasing = valid_active_entries();
    non_increasing.insert(
        ThreadId::new(ROOT_ID),
        vec![entry(1, None, "a"), entry(1, Some(1), "dup")],
    );
    assert_eq!(
        recover_error(valid_checkpoint(), non_increasing).code(),
        "corrupted_checkpoint"
    );

    let mut entry_past_counter = valid_active_entries();
    entry_past_counter.insert(
        ThreadId::new(ROOT_ID),
        vec![entry(2, None, "b"), entry(3, Some(2), "past next_entry_id")],
    );
    assert_eq!(
        recover_error(valid_checkpoint(), entry_past_counter).code(),
        "corrupted_checkpoint"
    );

    // A thread that has a `leaf_id` must supply its window, and nothing else: absent is
    // rejected, and so is a window that does not end exactly at that leaf.
    assert_eq!(
        recover_error(valid_checkpoint(), BTreeMap::new()).code(),
        "corrupted_checkpoint"
    );
    for (name, entries) in [
        ("empty", Vec::new()),
        ("truncated", vec![entry(1, None, "first")]),
        (
            "overshooting",
            vec![
                entry(1, None, "first"),
                entry(2, Some(1), "second"),
                entry(2, Some(2), "x"),
            ],
        ),
    ] {
        let active_entries = BTreeMap::from([(ThreadId::new(ROOT_ID), entries)]);
        assert_eq!(
            recover_error(valid_checkpoint(), active_entries).code(),
            "corrupted_checkpoint",
            "window `{name}` must be rejected"
        );
    }

    // ... and starting exactly at `active_from_entry_id` once the thread has been compacted.
    let mut compacted = valid_checkpoint();
    compacted.threads[0].active_from_entry_id = Some(EntryId(2));
    let err = recover_error(compacted, valid_active_entries());
    assert_eq!(err.code(), "corrupted_checkpoint");

    // A thread without any entry must not be handed some.
    let mut empty_thread = valid_checkpoint();
    empty_thread.threads[0].leaf_id = None;
    assert_eq!(
        recover_error(empty_thread, valid_active_entries()).code(),
        "corrupted_checkpoint"
    );
}

/// A two-thread checkpoint: `root` plus one forked child of `root`, with matching windows.
fn child_of_root() -> (CoreCheckpoint, BTreeMap<ThreadId, Vec<TranscriptEntry>>) {
    let mut checkpoint = valid_checkpoint();
    checkpoint
        .known_thread_ids
        .insert(ThreadId::new("root/child-1"));
    checkpoint.counters.next_entry_id = 4;
    checkpoint.threads.push(ThreadCheckpoint {
        parent_thread_id: Some(ThreadId::new(ROOT_ID)),
        forked_from: Some((ThreadId::new(ROOT_ID), EntryId(2))),
        depth: 1,
        leaf_id: Some(EntryId(3)),
        ..ThreadCheckpoint::new(ThreadId::new("root/child-1"), ThreadStatus::Idle)
    });
    let mut active_entries = valid_active_entries();
    active_entries.insert(
        ThreadId::new("root/child-1"),
        vec![
            entry(1, None, "first"),
            entry(2, Some(1), "second"),
            entry(3, Some(2), "child"),
        ],
    );
    (checkpoint, active_entries)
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

    rt.attach_thread(AttachThreadSpec::new(root_id.clone()))
        .unwrap();

    let mut child_spec = AttachThreadSpec::new(child_id.clone());
    child_spec.parent_thread_id = Some(root_id.clone());
    rt.attach_thread(child_spec).unwrap();

    rt.attach_thread(AttachThreadSpec::new(scratch_id.clone()))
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
        let snap = rt.checkpoint();
        let snap_jcs = jcs_canonicalize(&snap).expect("JCS snapshot");
        let snap_hash = jcs_sha256_hex(&snap).expect("JCS sha256 snapshot");
        // Verify snapshot JCS round-trips cleanly through `from_json_str` with identical digest.
        let reparsed = CoreCheckpoint::from_json_str(&snap_jcs).expect("reparse JCS snapshot");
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
    // A block this crate does not know (`thinking` has been one of its own since 0.3).
    let unknown_block: ContentBlock = serde_json::from_value(json!({
        "type": "vendor_note",
        "note": "opaque user block",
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

    // Tick 2 (120ms): root rate-limited (schedules retry at 520ms), scratch settles.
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

    // Tick 5 (560ms): start prompt on child thread, then abort at 580ms + late result at 590ms.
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
        target: rt.control_target(&child_id).expect("active run target"),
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
    let pre_restore_snap = rt.checkpoint();
    let snap_json = jcs_canonicalize(&pre_restore_snap).unwrap();
    let decoded_snap = CoreCheckpoint::from_json_str(&snap_json).unwrap();
    let mut transcripts = BTreeMap::new();
    for tid in [&root_id, &child_id, &scratch_id] {
        transcripts.insert(tid.clone(), rt.inspect_thread(tid).unwrap().transcript);
    }

    let (mut restored, restore_out) = Runtime::recover(
        config,
        decoded_snap,
        transcripts,
        LogicalTime::from_millis(650),
        RecoveryPolicy::PreserveValidApprovals,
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

    let final_snap = restored.checkpoint();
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
fn deterministic_replay_produces_byte_identical_ids_jcs_hashes_step_outputs_and_checkpoints() {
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
