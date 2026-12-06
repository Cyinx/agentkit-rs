//! Independent RFC 8785 (JSON Canonicalization Scheme / JCS) encoder and SHA-256 digest helpers.
//!
//! Deliberately avoids `serde_json::Map` iteration order so canonical output and hashes stay
//! byte-for-byte identical even when another crate in the workspace enables
//! `serde_json/preserve_order`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde_json::Value;

use crate::error::CoreError;
use crate::hash::{sha256_bytes, sha256_hex};

/// Canonicalizes a `serde_json::Value` into RFC 8785 (JCS) UTF-8 JSON.
pub fn jcs_canonicalize_value(value: &Value) -> Result<String, CoreError> {
    let mut out = String::new();
    write_jcs_value(&mut out, value)?;
    Ok(out)
}

/// Canonicalizes any `Serialize` value directly into RFC 8785 (JCS) UTF-8 JSON without relying
/// on `serde_json::Map` iteration order.
pub fn jcs_canonicalize<T: Serialize + ?Sized>(value: &T) -> Result<String, CoreError> {
    let jcs_val = value
        .serialize(JcsSerializer)
        .map_err(|err| CoreError::CanonicalizationFailed { message: err.0 })?;
    let mut out = String::new();
    write_jcs_node(&mut out, &jcs_val)?;
    Ok(out)
}

/// Computes the raw 32-byte SHA-256 digest of the RFC 8785 (JCS) canonical JSON of `value`.
pub fn jcs_sha256_value_bytes(value: &Value) -> Result<[u8; 32], CoreError> {
    let canonical = jcs_canonicalize_value(value)?;
    Ok(sha256_bytes(canonical.as_bytes()))
}

/// Computes the lowercase hex SHA-256 digest of the RFC 8785 (JCS) canonical JSON of `value`.
pub fn jcs_sha256_value_hex(value: &Value) -> Result<String, CoreError> {
    let canonical = jcs_canonicalize_value(value)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

/// Computes the raw 32-byte SHA-256 digest of the RFC 8785 (JCS) canonical JSON of any `Serialize`.
pub fn jcs_sha256_bytes<T: Serialize + ?Sized>(value: &T) -> Result<[u8; 32], CoreError> {
    let canonical = jcs_canonicalize(value)?;
    Ok(sha256_bytes(canonical.as_bytes()))
}

/// Computes the lowercase hex SHA-256 digest of the RFC 8785 (JCS) canonical JSON of any `Serialize`.
pub fn jcs_sha256_hex<T: Serialize + ?Sized>(value: &T) -> Result<String, CoreError> {
    let canonical = jcs_canonicalize(value)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

// ---------------------------------------------------------------------------
// RFC 8785 encoding primitives
// ---------------------------------------------------------------------------

/// String key ordered strictly by UTF-16 code units per RFC 8785 §3.2.3.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Utf16Key(String);

impl Ord for Utf16Key {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.encode_utf16().cmp(other.0.encode_utf16())
    }
}

impl PartialOrd for Utf16Key {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

enum JcsNode {
    Null,
    Bool(bool),
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    String(String),
    Array(Vec<JcsNode>),
    Object(BTreeMap<Utf16Key, JcsNode>),
}

fn write_jcs_value(out: &mut String, value: &Value) -> Result<(), CoreError> {
    match value {
        Value::Null => {
            out.push_str("null");
            Ok(())
        }
        Value::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            Ok(())
        }
        Value::Number(num) => {
            if let Some(u) = num.as_u64() {
                out.push_str(&u.to_string());
                Ok(())
            } else if let Some(i) = num.as_i64() {
                out.push_str(&i.to_string());
                Ok(())
            } else if let Some(f) = num.as_f64() {
                write_jcs_f64(out, f)
            } else {
                Err(CoreError::CanonicalizationFailed {
                    message: format!("number `{num}` cannot be represented in RFC 8785 JCS"),
                })
            }
        }
        Value::String(s) => {
            write_jcs_string(out, s);
            Ok(())
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs_value(out, item)?;
            }
            out.push(']');
            Ok(())
        }
        Value::Object(map) => {
            // Explicitly collect and sort by UTF-16 code units regardless of `serde_json::Map`
            // iteration order (immune to `serde_json/preserve_order`).
            let mut entries: Vec<(&str, &Value)> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));

            out.push('{');
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs_string(out, k);
                out.push(':');
                write_jcs_value(out, v)?;
            }
            out.push('}');
            Ok(())
        }
    }
}

fn write_jcs_node(out: &mut String, node: &JcsNode) -> Result<(), CoreError> {
    match node {
        JcsNode::Null => {
            out.push_str("null");
            Ok(())
        }
        JcsNode::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            Ok(())
        }
        JcsNode::Unsigned(u) => {
            out.push_str(&u.to_string());
            Ok(())
        }
        JcsNode::Signed(i) => {
            out.push_str(&i.to_string());
            Ok(())
        }
        JcsNode::Float(f) => write_jcs_f64(out, *f),
        JcsNode::String(s) => {
            write_jcs_string(out, s);
            Ok(())
        }
        JcsNode::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs_node(out, item)?;
            }
            out.push(']');
            Ok(())
        }
        JcsNode::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs_string(out, &k.0);
                out.push(':');
                write_jcs_node(out, v)?;
            }
            out.push('}');
            Ok(())
        }
    }
}

/// Escapes a UTF-8 string per RFC 8785 §3.2.2.2 (lowercase `\u00xx` for other control chars,
/// raw UTF-8 for `>= U+0020`, `/` unescaped).
fn write_jcs_string(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{0009}' => out.push_str("\\t"),
            '\u{000a}' => out.push_str("\\n"),
            '\u{000c}' => out.push_str("\\f"),
            '\u{000d}' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let b = c as u8;
                out.push_str("\\u00");
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Formats an IEEE-754 binary64 float according to ECMAScript `Number::toString(m, 10)`
/// as mandated by RFC 8785 §3.2.2.3.
fn write_jcs_f64(out: &mut String, value: f64) -> Result<(), CoreError> {
    if !value.is_finite() {
        return Err(CoreError::CanonicalizationFailed {
            message: format!("non-finite float `{value}` is not valid in RFC 8785 JCS"),
        });
    }
    if value == 0.0 {
        out.push('0');
        return Ok(());
    }

    let abs = if value.is_sign_negative() {
        out.push('-');
        -value
    } else {
        value
    };

    let sci = format!("{abs:e}");
    let (mantissa_str, exp_str) =
        sci.split_once('e')
            .ok_or_else(|| CoreError::CanonicalizationFailed {
                message: format!("unexpected scientific float format `{sci}`"),
            })?;
    let exp: i32 = exp_str
        .parse()
        .map_err(|_| CoreError::CanonicalizationFailed {
            message: format!("unexpected exponent `{exp_str}` in `{sci}`"),
        })?;

    let mut digits = String::with_capacity(mantissa_str.len());
    for ch in mantissa_str.chars() {
        if ch != '.' {
            digits.push(ch);
        }
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }

    let k = digits.len() as i32;
    let n = exp + 1;

    if k <= n && n <= 21 {
        out.push_str(&digits);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp >= 0 {
            out.push('+');
            out.push_str(&exp.to_string());
        } else {
            out.push_str(&exp.to_string());
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Direct Serde -> JcsNode serializer (bypasses serde_json::Map completely)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct SerError(String);

impl fmt::Display for SerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SerError {}

impl ser::Error for SerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct JcsSerializer;

impl Serializer for JcsSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    type SerializeSeq = JcsSeqSerializer;
    type SerializeTuple = JcsSeqSerializer;
    type SerializeTupleStruct = JcsSeqSerializer;
    type SerializeTupleVariant = JcsTupleVariantSerializer;
    type SerializeMap = JcsMapSerializer;
    type SerializeStruct = JcsStructSerializer;
    type SerializeStructVariant = JcsStructVariantSerializer;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Bool(v))
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Signed(i64::from(v)))
    }

    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Signed(i64::from(v)))
    }

    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Signed(i64::from(v)))
    }

    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Signed(v))
    }

    fn serialize_i128(self, v: i128) -> Result<Self::Ok, Self::Error> {
        i64::try_from(v)
            .map(JcsNode::Signed)
            .map_err(|_| SerError(format!("i128 `{v}` out of JSON integer range")))
    }

    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Unsigned(u64::from(v)))
    }

    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Unsigned(u64::from(v)))
    }

    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Unsigned(u64::from(v)))
    }

    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Unsigned(v))
    }

    fn serialize_u128(self, v: u128) -> Result<Self::Ok, Self::Error> {
        u64::try_from(v)
            .map(JcsNode::Unsigned)
            .map_err(|_| SerError(format!("u128 `{v}` out of JSON integer range")))
    }

    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(v))
    }

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(SerError(format!(
                "non-finite float `{v}` is not valid in RFC 8785 JCS"
            )));
        }
        Ok(JcsNode::Float(v))
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::String(v.to_string()))
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::String(v.to_string()))
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Array(
            v.iter().map(|&b| JcsNode::Unsigned(u64::from(b))).collect(),
        ))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Null)
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Null)
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Null)
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::String(variant.to_string()))
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        let mut map = BTreeMap::new();
        map.insert(Utf16Key(variant.to_string()), value.serialize(self)?);
        Ok(JcsNode::Object(map))
    }

    fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(JcsSeqSerializer {
            items: Vec::with_capacity(len.unwrap_or(0)),
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(JcsTupleVariantSerializer {
            variant: variant.to_string(),
            items: Vec::with_capacity(len),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(JcsMapSerializer {
            entries: BTreeMap::new(),
            next_key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(JcsStructSerializer {
            entries: BTreeMap::new(),
        })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(JcsStructVariantSerializer {
            variant: variant.to_string(),
            entries: BTreeMap::new(),
        })
    }
}

struct JcsSeqSerializer {
    items: Vec<JcsNode>,
}

impl SerializeSeq for JcsSeqSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Array(self.items))
    }
}

impl SerializeTuple for JcsSeqSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Array(self.items))
    }
}

impl SerializeTupleStruct for JcsSeqSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Array(self.items))
    }
}

struct JcsTupleVariantSerializer {
    variant: String,
    items: Vec<JcsNode>,
}

impl SerializeTupleVariant for JcsTupleVariantSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.items.push(value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let mut map = BTreeMap::new();
        map.insert(Utf16Key(self.variant), JcsNode::Array(self.items));
        Ok(JcsNode::Object(map))
    }
}

struct JcsMapSerializer {
    entries: BTreeMap<Utf16Key, JcsNode>,
    next_key: Option<String>,
}

impl SerializeMap for JcsMapSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.next_key = Some(key.serialize(JcsKeySerializer)?);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .next_key
            .take()
            .ok_or_else(|| SerError("serialize_value called before serialize_key".to_string()))?;
        self.entries
            .insert(Utf16Key(key), value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Object(self.entries))
    }
}

struct JcsStructSerializer {
    entries: BTreeMap<Utf16Key, JcsNode>,
}

impl SerializeStruct for JcsStructSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.entries
            .insert(Utf16Key(key.to_string()), value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(JcsNode::Object(self.entries))
    }
}

struct JcsStructVariantSerializer {
    variant: String,
    entries: BTreeMap<Utf16Key, JcsNode>,
}

impl SerializeStructVariant for JcsStructVariantSerializer {
    type Ok = JcsNode;
    type Error = SerError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.entries
            .insert(Utf16Key(key.to_string()), value.serialize(JcsSerializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        let mut outer = BTreeMap::new();
        outer.insert(Utf16Key(self.variant), JcsNode::Object(self.entries));
        Ok(JcsNode::Object(outer))
    }
}

/// Strictly requires JSON object keys to serialize as strings.
struct JcsKeySerializer;

impl Serializer for JcsKeySerializer {
    type Ok = String;
    type Error = SerError;

    type SerializeSeq = ser::Impossible<String, SerError>;
    type SerializeTuple = ser::Impossible<String, SerError>;
    type SerializeTupleStruct = ser::Impossible<String, SerError>;
    type SerializeTupleVariant = ser::Impossible<String, SerError>;
    type SerializeMap = ser::Impossible<String, SerError>;
    type SerializeStruct = ser::Impossible<String, SerError>;
    type SerializeStructVariant = ser::Impossible<String, SerError>;

    fn serialize_bool(self, _v: bool) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_i8(self, _v: i8) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_i16(self, _v: i16) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_i32(self, _v: i32) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_i64(self, _v: i64) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_u8(self, _v: u8) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_u16(self, _v: u16) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_u32(self, _v: u32) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_u64(self, _v: u64) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_f32(self, _v: f32) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_f64(self, _v: f64) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_some<T: Serialize + ?Sized>(self, _value: &T) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(variant.to_string())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(SerError("JSON object key must be a string".to_string()))
    }
}
