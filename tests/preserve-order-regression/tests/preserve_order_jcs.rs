use std::collections::BTreeMap;

use agentkit_runtime_core::{
    BlobRef, CanonicalMessage, ContentBlock, LogicalTime, MessageRole, OperationId,
    RequestApprovalOperation, RunId, RuntimeIncarnation, StepId, ThreadId, ToolCall, ToolCallId,
    jcs_canonicalize, jcs_canonicalize_value, jcs_sha256_bytes, jcs_sha256_hex,
    jcs_sha256_value_bytes, jcs_sha256_value_hex,
};
use serde_json::{Map, Number, Value};

#[test]
fn preserve_order_feature_diverges_raw_serde_json_while_jcs_stays_byte_identical() {
    // Build two semantically identical nested JSON objects with opposite insertion orders.
    let mut inner_a = Map::new();
    inner_a.insert("y".to_string(), Value::from(2));
    inner_a.insert("x".to_string(), Value::from(1));

    let mut outer_a = Map::new();
    outer_a.insert("z".to_string(), Value::Bool(true));
    outer_a.insert("b".to_string(), Value::Array(vec![Value::Object(inner_a)]));
    outer_a.insert(
        "a".to_string(),
        Value::Number(Number::from_f64(-0.0).unwrap()),
    );

    let mut inner_b = Map::new();
    inner_b.insert("x".to_string(), Value::from(1));
    inner_b.insert("y".to_string(), Value::from(2));

    let mut outer_b = Map::new();
    outer_b.insert("a".to_string(), Value::from(0));
    outer_b.insert("b".to_string(), Value::Array(vec![Value::Object(inner_b)]));
    outer_b.insert("z".to_string(), Value::Bool(true));

    let va = Value::Object(outer_a);
    let vb = Value::Object(outer_b);

    // Proof that `serde_json/preserve_order` IS active in this crate's unified build graph:
    // raw serde_json serialization MUST reflect the differing key insertion orders.
    assert_ne!(
        serde_json::to_string(&va).unwrap(),
        serde_json::to_string(&vb).unwrap(),
        "expected serde_json/preserve_order to preserve differing insertion orders"
    );

    // RFC 8785 (JCS) canonical JSON and SHA-256 MUST stay byte-for-byte identical
    // and match the exact default-build golden vector.
    let expected = "{\"a\":0,\"b\":[{\"x\":1,\"y\":2}],\"z\":true}";
    let expected_sha256 = "e262fafe72126167816c77f69193c8ff334d4fd2504855680617c91ac5b05148";

    assert_eq!(jcs_canonicalize_value(&va).unwrap(), expected);
    assert_eq!(jcs_canonicalize_value(&vb).unwrap(), expected);
    assert_eq!(jcs_canonicalize(&va).unwrap(), expected);
    assert_eq!(jcs_canonicalize(&vb).unwrap(), expected);
    assert_eq!(jcs_sha256_value_hex(&va).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_value_hex(&vb).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&va).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&vb).unwrap(), expected_sha256);
    assert_eq!(
        jcs_sha256_value_bytes(&va).unwrap(),
        jcs_sha256_bytes(&vb).unwrap()
    );
}

#[test]
fn preserve_order_utf16_keys_and_rfc8785_section_3_2_3_vector_stay_identical() {
    let mut order1 = Map::new();
    order1.insert(
        "\u{fb33}".to_string(),
        Value::String("Hebrew Letter Dalet With Dagesh".to_string()),
    );
    order1.insert(
        "\u{1f600}".to_string(),
        Value::String("Emoji: Grinning Face".to_string()),
    );
    order1.insert(
        "\u{20ac}".to_string(),
        Value::String("Euro Sign".to_string()),
    );
    order1.insert(
        "\u{00f6}".to_string(),
        Value::String("Latin Small Letter O With Diaeresis".to_string()),
    );
    order1.insert("\u{0080}".to_string(), Value::String("Control".to_string()));
    order1.insert("1".to_string(), Value::String("One".to_string()));
    order1.insert(
        "\r".to_string(),
        Value::String("Carriage Return".to_string()),
    );

    let mut order2 = Map::new();
    order2.insert(
        "\r".to_string(),
        Value::String("Carriage Return".to_string()),
    );
    order2.insert("1".to_string(), Value::String("One".to_string()));
    order2.insert("\u{0080}".to_string(), Value::String("Control".to_string()));
    order2.insert(
        "\u{00f6}".to_string(),
        Value::String("Latin Small Letter O With Diaeresis".to_string()),
    );
    order2.insert(
        "\u{20ac}".to_string(),
        Value::String("Euro Sign".to_string()),
    );
    order2.insert(
        "\u{fb33}".to_string(),
        Value::String("Hebrew Letter Dalet With Dagesh".to_string()),
    );
    order2.insert(
        "\u{1f600}".to_string(),
        Value::String("Emoji: Grinning Face".to_string()),
    );

    let v1 = Value::Object(order1);
    let v2 = Value::Object(order2);
    assert_ne!(
        serde_json::to_string(&v1).unwrap(),
        serde_json::to_string(&v2).unwrap()
    );

    let expected_sha256 = "5e321556d22018a9656991a9e94f77ec175fa193e52a2429d312f8419ec8b08c";
    assert_eq!(jcs_sha256_value_hex(&v1).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_value_hex(&v2).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&v1).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&v2).unwrap(), expected_sha256);
}

#[test]
fn preserve_order_domain_payloads_with_embedded_json_values_produce_identical_hashes() {
    let args_order1: Value =
        serde_json::from_str(r#"{"timeout":30.0,"cmd":"ls -la","env":{"B":"2","A":"1"}}"#).unwrap();
    let args_order2: Value =
        serde_json::from_str(r#"{"env":{"A":"1","B":"2"},"cmd":"ls -la","timeout":30}"#).unwrap();

    assert_ne!(
        serde_json::to_string(&args_order1).unwrap(),
        serde_json::to_string(&args_order2).unwrap()
    );

    let hash1 = jcs_sha256_value_hex(&args_order1).unwrap();
    let hash2 = jcs_sha256_value_hex(&args_order2).unwrap();
    assert_eq!(hash1, hash2);

    let call1 = ToolCall {
        call_id: ToolCallId::new("call_1"),
        name: "shell".to_string(),
        arguments: args_order1.clone(),
        extra: BTreeMap::new(),
    };
    let call2 = ToolCall {
        call_id: ToolCallId::new("call_1"),
        name: "shell".to_string(),
        arguments: args_order2.clone(),
        extra: BTreeMap::new(),
    };
    assert_ne!(
        serde_json::to_string(&call1).unwrap(),
        serde_json::to_string(&call2).unwrap()
    );
    assert_eq!(
        jcs_canonicalize(&call1).unwrap(),
        jcs_canonicalize(&call2).unwrap()
    );
    assert_eq!(
        jcs_sha256_hex(&call1).unwrap(),
        jcs_sha256_hex(&call2).unwrap()
    );

    let req1 = RequestApprovalOperation {
        runtime_incarnation: RuntimeIncarnation(1),
        operation_id: OperationId(7),
        thread_id: ThreadId::new("root"),
        run_id: RunId(1),
        step_id: StepId(1),
        call_id: ToolCallId::new("call_1"),
        tool_name: "shell".to_string(),
        canonical_arguments: args_order1,
        args_hash: hash1.clone(),
        schema_version: Some("1.0".to_string()),
        target_scope: Some("workspace:/repo".to_string()),
        policy_version: "policy-v1".to_string(),
        approval_deadline: LogicalTime::from_millis(60_000),
        metadata: BTreeMap::new(),
    };
    let req2 = RequestApprovalOperation {
        canonical_arguments: args_order2,
        args_hash: hash2,
        ..req1.clone()
    };
    assert_ne!(
        serde_json::to_string(&req1).unwrap(),
        serde_json::to_string(&req2).unwrap()
    );
    assert_eq!(
        jcs_canonicalize(&req1).unwrap(),
        jcs_canonicalize(&req2).unwrap()
    );
    assert_eq!(
        jcs_sha256_hex(&req1).unwrap(),
        jcs_sha256_hex(&req2).unwrap()
    );

    // CanonicalMessage with Unknown + BlobRef + provider_metadata containing reordered maps.
    let raw_a: Value = serde_json::from_str(r#"{"z":1,"type":"thinking","a":2}"#).unwrap();
    let raw_b: Value = serde_json::from_str(r#"{"type":"thinking","a":2,"z":1}"#).unwrap();

    let mut pm_a = BTreeMap::new();
    pm_a.insert(
        "provider".to_string(),
        serde_json::from_str(r#"{"second":2,"first":1}"#).unwrap(),
    );
    let mut pm_b = BTreeMap::new();
    pm_b.insert(
        "provider".to_string(),
        serde_json::from_str(r#"{"first":1,"second":2}"#).unwrap(),
    );

    let blob = BlobRef {
        id: "blob-1".to_string(),
        media_type: "image/png".to_string(),
        byte_size: 128,
        sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_string(),
    };

    let msg_a = CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![
            ContentBlock::BlobRef {
                blob: blob.clone(),
                extra: BTreeMap::new(),
            },
            ContentBlock::Unknown { raw: raw_a },
        ],
        provider_metadata: pm_a,
        extra: BTreeMap::new(),
    };
    let msg_b = CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![
            ContentBlock::BlobRef {
                blob,
                extra: BTreeMap::new(),
            },
            ContentBlock::Unknown { raw: raw_b },
        ],
        provider_metadata: pm_b,
        extra: BTreeMap::new(),
    };
    assert_ne!(
        serde_json::to_string(&msg_a).unwrap(),
        serde_json::to_string(&msg_b).unwrap()
    );
    assert_eq!(
        jcs_canonicalize(&msg_a).unwrap(),
        jcs_canonicalize(&msg_b).unwrap()
    );
    assert_eq!(
        jcs_sha256_hex(&msg_a).unwrap(),
        jcs_sha256_hex(&msg_b).unwrap()
    );
}

#[test]
fn preserve_order_authorize_tool_verifies_jcs_args_hash_regardless_of_key_order() {
    use agentkit_runtime_core::{
        AttachThreadSpec, CommandId, ModelResponse, Operation, OperationResult, PromptCommand,
        Runtime, RuntimeCommand, RuntimeConfig, SessionId, ToolAuthorizationDecision, ToolSpec,
    };

    let mut config = RuntimeConfig::new(SessionId::new("preserve-order-auth"));
    config.tools = vec![ToolSpec {
        name: "shell".to_string(),
        read_only: false,
        sequential: true,
        interrupts_run: false,
        schema_version: Some("1.0".to_string()),
        metadata: BTreeMap::new(),
    }];
    let mut rt = Runtime::new(config, LogicalTime::from_millis(0)).expect("runtime");
    let root = ThreadId::new("root");
    rt.attach_thread(AttachThreadSpec::new(root.clone()))
        .expect("attach");

    rt.ingest_command(RuntimeCommand::Prompt(PromptCommand::text(
        CommandId::new("p1"),
        root.clone(),
        "run shell",
    )))
    .expect("prompt");
    let s1 = rt.step(LogicalTime::from_millis(10)).expect("s1");
    let m1 = match &s1.operations[0] {
        Operation::RunModel(op) => op.clone(),
        other => panic!("expected RunModel, got {other:?}"),
    };

    // Unsorted object with `preserve_order` active:
    let raw_unsorted: Value =
        serde_json::from_str(r#"{"z":true,"b":[{"y":2,"x":1}],"a":-0.0}"#).unwrap();
    let known_jcs_sha256 = "e262fafe72126167816c77f69193c8ff334d4fd2504855680617c91ac5b05148";

    let call = ToolCall {
        call_id: ToolCallId::new("call_jcs"),
        name: "shell".to_string(),
        arguments: raw_unsorted.clone(),
        extra: BTreeMap::new(),
    };
    rt.ingest_result(OperationResult::model_ok(
        m1.runtime_incarnation,
        m1.operation_id,
        root.clone(),
        m1.run_id,
        m1.step_id,
        m1.attempt,
        false,
        ModelResponse {
            message: CanonicalMessage {
                role: MessageRole::Assistant,
                content: vec![
                    ContentBlock::text("calling shell"),
                    ContentBlock::ToolUse {
                        call_id: call.call_id.clone(),
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                        extra: BTreeMap::new(),
                    },
                ],
                provider_metadata: BTreeMap::new(),
                extra: BTreeMap::new(),
            },
            tool_calls: vec![call],
            stop_reason: Some("tool_use".to_string()),
            usage: None,
            provider_metadata: BTreeMap::new(),
            extra: BTreeMap::new(),
        },
    ))
    .expect("model ok");

    let s2 = rt.step(LogicalTime::from_millis(20)).expect("s2");
    let auth_op = match &s2.operations[0] {
        Operation::AuthorizeTool(op) => op.clone(),
        other => panic!("expected AuthorizeTool, got {other:?}"),
    };

    // Pass unsorted Value with the known-good RFC 8785 JCS SHA-256 digest!
    rt.ingest_result(OperationResult::authorize_tool_ok(
        auth_op.runtime_incarnation,
        auth_op.operation_id,
        root.clone(),
        auth_op.run_id,
        auth_op.step_id,
        auth_op.call_id.clone(),
        ToolAuthorizationDecision::Allow {
            canonical_arguments: raw_unsorted,
            args_hash: known_jcs_sha256.to_string(),
            target_scope: None,
            policy_version: None,
            metadata: BTreeMap::new(),
        },
    ))
    .expect("ingest allow");

    let s3 = rt.step(LogicalTime::from_millis(30)).expect("s3");
    let run_op = match &s3.operations[0] {
        Operation::RunTool(op) => op.clone(),
        other => panic!("expected RunTool with verified JCS hash, got {other:?}"),
    };
    // Even under `serde_json/preserve_order`, the emitted canonical_arguments serialize in JCS order!
    assert_eq!(
        serde_json::to_string(&run_op.canonical_arguments).unwrap(),
        r#"{"a":0,"b":[{"x":1,"y":2}],"z":true}"#
    );
}

#[test]
fn preserve_order_compaction_context_hash_is_invariant_to_map_key_order() {
    use agentkit_runtime_core::{EntryId, SystemPrompt, compute_compaction_context_hash};

    let raw_a: Value = serde_json::from_str(r#"{"z":2,"type":"compaction","a":1}"#).unwrap();
    let raw_b: Value = serde_json::from_str(r#"{"a":1,"z":2,"type":"compaction"}"#).unwrap();

    let msg_a = CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Unknown { raw: raw_a }],
        provider_metadata: BTreeMap::from([(
            "meta".to_string(),
            serde_json::from_str(r#"{"second":2,"first":1}"#).unwrap(),
        )]),
        extra: BTreeMap::new(),
    };
    let msg_b = CanonicalMessage {
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Unknown { raw: raw_b }],
        provider_metadata: BTreeMap::from([(
            "meta".to_string(),
            serde_json::from_str(r#"{"first":1,"second":2}"#).unwrap(),
        )]),
        extra: BTreeMap::new(),
    };
    assert_ne!(
        serde_json::to_string(&msg_a).unwrap(),
        serde_json::to_string(&msg_b).unwrap(),
        "sanity check: preserve_order keeps distinct serde_json insertion orders"
    );

    let sp = SystemPrompt::with_version("Pinned system prompt", 2);
    let hash_a =
        compute_compaction_context_hash(EntryId(12), Some(EntryId(10)), Some(&sp), &[msg_a])
            .expect("hash_a");
    let hash_b =
        compute_compaction_context_hash(EntryId(12), Some(EntryId(10)), Some(&sp), &[msg_b])
            .expect("hash_b");
    assert_eq!(hash_a, hash_b);
}
