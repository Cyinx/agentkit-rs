use std::collections::BTreeMap;

use agentkit_runtime_core::{
    CoreError, SideEffectStatus, jcs_canonicalize, jcs_canonicalize_value, jcs_sha256_bytes,
    jcs_sha256_hex, jcs_sha256_value_bytes, jcs_sha256_value_hex,
};
use serde::Serialize;
use serde_json::{Map, Number, Value};

#[test]
fn jcs_matches_rfc8785_section_3_2_4_canonicalization_and_sha256_vector() {
    let raw = r#"{
        "numbers": [333333333.33333329, 1E30, 4.50, 2e-3, 0.000000000000000000000000001],
        "string": "\u20ac$\u000F\nA'B\"\\\\\"/",
        "literals": [null, true, false]
    }"#;
    let value: Value = serde_json::from_str(raw).expect("valid json");

    let expected = "{\"literals\":[null,true,false],\"numbers\":[333333333.3333333,1e+30,4.5,0.002,1e-27],\"string\":\"€$\\u000f\\nA'B\\\"\\\\\\\\\\\"/\"}";
    let expected_sha256 = "2d5e01a318d0f0879ab568c4be289c8b1f64ef8921a53c6277d5e069978baacb";

    assert_eq!(jcs_canonicalize_value(&value).unwrap(), expected);
    assert_eq!(jcs_canonicalize(&value).unwrap(), expected);
    assert_eq!(jcs_sha256_value_hex(&value).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&value).unwrap(), expected_sha256);

    let bytes = jcs_sha256_value_bytes(&value).unwrap();
    assert_eq!(jcs_sha256_bytes(&value).unwrap(), bytes);
    assert_eq!(bytes[0], 0x2d);
    assert_eq!(bytes[31], 0xcb);
}

#[test]
fn jcs_sorts_object_keys_by_utf16_code_units_per_rfc8785_section_3_2_3() {
    // U+1F600 (UTF-16: 0xD83D 0xDE00) MUST sort before U+FB33 (UTF-16: 0xFB33),
    // even though UTF-8 / Unicode scalar order puts U+FB33 first.
    let raw = r#"{
        "\u20ac": "Euro Sign",
        "\r": "Carriage Return",
        "1": "One",
        "\u0080": "Control",
        "\ufb33": "Hebrew Letter Dalet With Dagesh",
        "\ud83d\ude00": "Emoji: Grinning Face",
        "\u00f6": "Latin Small Letter O With Diaeresis"
    }"#;
    let value: Value = serde_json::from_str(raw).expect("valid json");

    let expected = concat!(
        "{\"\\r\":\"Carriage Return\",",
        "\"1\":\"One\",",
        "\"\u{0080}\":\"Control\",",
        "\"\u{00f6}\":\"Latin Small Letter O With Diaeresis\",",
        "\"\u{20ac}\":\"Euro Sign\",",
        "\"\u{1f600}\":\"Emoji: Grinning Face\",",
        "\"\u{fb33}\":\"Hebrew Letter Dalet With Dagesh\"}"
    );
    let expected_sha256 = "5e321556d22018a9656991a9e94f77ec175fa193e52a2429d312f8419ec8b08c";

    assert_eq!(jcs_canonicalize_value(&value).unwrap(), expected);
    assert_eq!(jcs_canonicalize(&value).unwrap(), expected);
    assert_eq!(jcs_sha256_value_hex(&value).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_hex(&value).unwrap(), expected_sha256);
}

#[test]
fn jcs_escapes_all_control_characters_and_preserves_utf8_and_forward_slash() {
    let mut s = String::new();
    for cp in 0u32..=0x1f {
        s.push(char::from_u32(cp).unwrap());
    }
    s.push_str(" \"\\/€😀\u{007f}\u{0080}\u{2028}\u{2029}");

    let value = Value::String(s);
    let expected = concat!(
        "\"",
        "\\u0000\\u0001\\u0002\\u0003\\u0004\\u0005\\u0006\\u0007",
        "\\b\\t\\n\\u000b\\f\\r\\u000e\\u000f",
        "\\u0010\\u0011\\u0012\\u0013\\u0014\\u0015\\u0016\\u0017",
        "\\u0018\\u0019\\u001a\\u001b\\u001c\\u001d\\u001e\\u001f",
        " \\\"\\\\/€😀\u{007f}\u{0080}\u{2028}\u{2029}",
        "\""
    );

    assert_eq!(jcs_canonicalize_value(&value).unwrap(), expected);
    assert_eq!(jcs_canonicalize(&value).unwrap(), expected);
}

#[test]
fn jcs_formats_ieee754_numbers_matching_rfc8785_appendix_b_and_ecmascript() {
    // Independent known-good IEEE-754 binary64 bit patterns -> ECMAScript Number::toString output
    // (RFC 8785 §3.2.2.3 & Appendix B, verified against V8).
    let vectors: &[(u64, &str)] = &[
        (0x0000_0000_0000_0000, "0"),
        (0x8000_0000_0000_0000, "0"), // -0.0 MUST normalize to "0"
        (0x0000_0000_0000_0001, "5e-324"),
        (0x0000_0000_0000_0002, "1e-323"),
        (0x0000_0000_0000_0003, "1.5e-323"),
        (0x0000_0000_0000_0004, "2e-323"),
        (0x000f_ffff_ffff_ffff, "2.225073858507201e-308"),
        (0x0010_0000_0000_0000, "2.2250738585072014e-308"),
        (0x3a71_a43f_3585_360a, "3.562690625944333e-27"),
        (0x3ca0_0000_0000_0000, "1.1102230246251565e-16"),
        (0x3e7a_d7f2_9abc_af47, "9.999999999999998e-8"),
        (0x3e7a_d7f2_9abc_af48, "1e-7"),
        (0x3e7a_d7f2_9abc_af49, "1.0000000000000001e-7"),
        (0x3eb0_c6f7_a0b5_ed8b, "9.999999999999995e-7"),
        (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
        (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
        (0x3eb0_c6f7_a0b5_ed8e, "0.0000010000000000000002"),
        (0x3f50_624d_d2f1_a9fc, "0.001"),
        (0x3fef_ffff_ffff_ffff, "0.9999999999999999"),
        (0x3ff0_0000_0000_0000, "1"),
        (0x3ff0_0000_0000_0001, "1.0000000000000002"),
        (0x4012_0000_0000_0000, "4.5"),
        (0x41b3_de43_5555_5553, "333333333.3333332"),
        (0x433f_ffff_ffff_ffff, "9007199254740991"),
        (0x4340_0000_0000_0000, "9007199254740992"),
        (0x4340_0000_0000_0001, "9007199254740994"),
        (0x43e0_0000_0000_0000, "9223372036854776000"),
        (0x4415_af1d_78b5_8c40, "100000000000000000000"),
        (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
        (0x444b_1ae4_d6e2_ef50, "1e+21"),
        (0x444b_1ae4_d6e2_ef51, "1.0000000000000001e+21"),
        (0x4488_a6e3_2246_c99c, "1.455191522836685e+22"),
        (0x4488_a6e3_2246_c99d, "1.4551915228366853e+22"),
        (0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"),
        (0x44b5_2d02_c7e1_4af6, "1e+23"),
        (0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"),
        (0x4629_3e59_39a0_8cea, "1e+30"),
        (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
        (0xffef_ffff_ffff_ffff, "-1.7976931348623157e+308"),
        (0xc024_0000_0000_0000, "-10"),
    ];

    for &(bits, expected) in vectors {
        let f = f64::from_bits(bits);
        let val = Value::Number(Number::from_f64(f).expect("finite f64"));
        assert_eq!(
            jcs_canonicalize_value(&val).unwrap(),
            expected,
            "failed jcs_canonicalize_value for bits 0x{bits:016x} ({f:?})"
        );
        assert_eq!(
            jcs_canonicalize(&f).unwrap(),
            expected,
            "failed jcs_canonicalize for f64 bits 0x{bits:016x} ({f:?})"
        );
    }

    // Semantically identical numeric representations produce identical canonical output & hashes.
    let zero_variants = ["0", "-0", "0.0", "-0.0", "0e0", "-0e+5"];
    for s in zero_variants {
        let v: Value = serde_json::from_str(s).expect("parse zero");
        assert_eq!(jcs_canonicalize_value(&v).unwrap(), "0", "for input {s}");
    }
    let hundred_variants = ["100", "100.0", "1e2", "1.00E+02"];
    for s in hundred_variants {
        let v: Value = serde_json::from_str(s).expect("parse 100");
        assert_eq!(jcs_canonicalize_value(&v).unwrap(), "100", "for input {s}");
    }

    // Full 64-bit integer counters remain exact and lossless.
    assert_eq!(jcs_canonicalize(&u64::MAX).unwrap(), "18446744073709551615");
    assert_eq!(jcs_canonicalize(&i64::MIN).unwrap(), "-9223372036854775808");
}

#[test]
fn jcs_recursively_canonicalizes_nested_objects_and_arrays_regardless_of_insertion_order() {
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

    let expected = "{\"a\":0,\"b\":[{\"x\":1,\"y\":2}],\"z\":true}";
    let expected_sha256 = "e262fafe72126167816c77f69193c8ff334d4fd2504855680617c91ac5b05148";

    assert_eq!(jcs_canonicalize_value(&va).unwrap(), expected);
    assert_eq!(jcs_canonicalize_value(&vb).unwrap(), expected);
    assert_eq!(jcs_sha256_value_hex(&va).unwrap(), expected_sha256);
    assert_eq!(jcs_sha256_value_hex(&vb).unwrap(), expected_sha256);
}

#[test]
fn jcs_rejects_non_finite_floats_and_non_string_map_keys_with_machine_readable_core_error() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = jcs_canonicalize(&bad).expect_err("non-finite float must fail JCS");
        assert!(matches!(err, CoreError::CanonicalizationFailed { .. }));
        assert_eq!(err.code(), "canonicalization_failed");
        assert_eq!(err.side_effect_status(), SideEffectStatus::None);
    }

    #[derive(Serialize)]
    struct BadStruct {
        x: f32,
    }
    let err = jcs_canonicalize(&BadStruct { x: f32::NAN }).expect_err("f32 NaN must fail JCS");
    assert_eq!(err.code(), "canonicalization_failed");

    let mut int_key_map = BTreeMap::new();
    int_key_map.insert(1u32, "one");
    let err = jcs_canonicalize(&int_key_map).expect_err("non-string map key must fail JCS");
    assert_eq!(err.code(), "canonicalization_failed");
}
