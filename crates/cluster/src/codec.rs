//! Deterministic binary codec for [`eistla_ir::State`] and all finite [`eistla_ir::Value`] variants.

use std::fmt;
use std::sync::Arc;

use eistla_ir::{
    AtomId, EvalError, EvalErrorKind, EvalResult, InternTable, Span, State, StrId, Value,
};

const MAX_CODEC_DEPTH: usize = 256;

const TAG_BOOL: u8 = 0x01;
const TAG_INT: u8 = 0x02;
const TAG_STR: u8 = 0x03;
const TAG_ATOM: u8 = 0x04;
const TAG_ATOM_SET: u8 = 0x05;
const TAG_INT_RANGE: u8 = 0x06;
const TAG_SET: u8 = 0x07;
const TAG_SEQ: u8 = 0x08;
const TAG_RECORD: u8 = 0x09;
const TAG_ATOM_FUNC: u8 = 0x0A;
const TAG_FUNC: u8 = 0x0B;
const TAG_STR_UTF8: u8 = 0x12;
const TAG_RECORD_UTF8: u8 = 0x13;

/// Error returned when decoding malformed or truncated state bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    UnexpectedEof,
    InvalidTag(u8),
    InvalidBool(u8),
    InvalidUtf8,
    DepthExceeded,
    TrailingBytes(usize),
    LengthOverflow,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("Unexpected end of encoded state buffer"),
            Self::InvalidTag(tag) => write!(f, "Invalid encoded Value tag: 0x{tag:02x}"),
            Self::InvalidBool(b) => write!(f, "Invalid encoded boolean byte: 0x{b:02x}"),
            Self::InvalidUtf8 => f.write_str("Invalid UTF-8 in encoded dynamic string"),
            Self::DepthExceeded => f.write_str("Encoded value exceeds maximum nesting depth"),
            Self::TrailingBytes(n) => write!(f, "Encoded buffer has {n} trailing bytes"),
            Self::LengthOverflow => f.write_str("Encoded collection length overflows usize"),
        }
    }
}

impl std::error::Error for CodecError {}

/// Encodes a complete [`State`] into a deterministic byte vector.
///
/// Any finite [`eistla_ir::LazySet`] values inside the state are canonicalized prior
/// to encoding.
///
/// # Errors
///
/// Returns [`EvalError`] if the state contains an infinite `LazySet`, exceeds the
/// codec nesting depth, or overflows a `u32` collection length.
pub fn encode_state(state: &State) -> EvalResult<Vec<u8>> {
    encode_state_impl(state, None)
}

/// Encodes a complete [`State`], serializing any dynamic strings (`StrId >= static_str_count`)
/// by UTF-8 content via `intern` so receiving cluster nodes agree independently of local IDs.
///
/// # Errors
///
/// Returns [`EvalError`] if the state contains an infinite `LazySet`, exceeds the
/// codec nesting depth, or overflows a `u32` collection length.
pub fn encode_state_with_intern(
    state: &State,
    intern: &InternTable,
    static_str_count: u16,
) -> EvalResult<Vec<u8>> {
    encode_state_impl(state, Some((intern, static_str_count)))
}

fn encode_state_impl(state: &State, intern: Option<(&InternTable, u16)>) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(state.0.len().saturating_mul(16).saturating_add(4));
    write_len(state.0.len(), &mut buf)?;
    for value in &state.0 {
        encode_value_into(value, &mut buf, 0, intern)?;
    }
    Ok(buf)
}

/// Encodes a single [`Value`] into a deterministic byte vector.
///
/// # Errors
///
/// Returns [`EvalError`] if `value` contains an infinite `LazySet` or exceeds
/// codec limits.
pub fn encode_value(value: &Value) -> EvalResult<Vec<u8>> {
    encode_value_impl(value, None)
}

/// Encodes a single [`Value`], serializing dynamic strings (`StrId >= static_str_count`)
/// by UTF-8 content via `intern`.
///
/// # Errors
///
/// Returns [`EvalError`] if `value` contains an infinite `LazySet` or exceeds
/// codec limits.
pub fn encode_value_with_intern(
    value: &Value,
    intern: &InternTable,
    static_str_count: u16,
) -> EvalResult<Vec<u8>> {
    encode_value_impl(value, Some((intern, static_str_count)))
}

fn encode_value_impl(value: &Value, intern: Option<(&InternTable, u16)>) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(16);
    encode_value_into(value, &mut buf, 0, intern)?;
    Ok(buf)
}

/// Zero-allocation check mirroring [`encode_state_with_intern`] that every value
/// in `state` satisfies codec depth, length, and finiteness limits.
///
/// # Errors
///
/// Returns [`EvalError`] if the state contains an infinite `LazySet`, exceeds the
/// codec nesting depth, or overflows a `u32` collection length.
pub fn check_state_encodable(state: &State) -> EvalResult<()> {
    let _ = check_len(state.0.len())?;
    for value in &state.0 {
        check_value_encodable(value, 0)?;
    }
    Ok(())
}

fn check_len(len: usize) -> EvalResult<u32> {
    u32::try_from(len).map_err(|_| {
        EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Collection length exceeds u32 codec limit".to_owned(),
            },
            Span::default(),
        )
    })
}

fn check_value_encodable(value: &Value, depth: usize) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    match value {
        Value::Bool(_)
        | Value::Int(_)
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => {}
        Value::Set(items) | Value::Seq(items) => {
            let _ = check_len(items.len())?;
            for item in items.iter() {
                check_value_encodable(item, depth + 1)?;
            }
        }
        Value::Record(fields) => {
            let _ = check_len(fields.len())?;
            for (_, v) in fields.iter() {
                check_value_encodable(v, depth + 1)?;
            }
        }
        Value::AtomFunc(entries) => {
            let _ = check_len(entries.len())?;
            for (_, v) in entries.iter() {
                check_value_encodable(v, depth + 1)?;
            }
        }
        Value::Func(entries) => {
            let _ = check_len(entries.len())?;
            for (k, v) in entries.iter() {
                check_value_encodable(k, depth + 1)?;
                check_value_encodable(v, depth + 1)?;
            }
        }
        Value::LazySet(_) => {
            let canonical = value.to_canonical()?;
            check_value_encodable(&canonical, depth + 1)?;
        }
    }
    Ok(())
}

fn write_len(len: usize, buf: &mut Vec<u8>) -> EvalResult<()> {
    let count = check_len(len)?;
    buf.extend_from_slice(&count.to_le_bytes());
    Ok(())
}

fn encode_value_into(
    value: &Value,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16)>,
) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }

    match value {
        Value::Bool(b) => {
            buf.push(TAG_BOOL);
            buf.push(u8::from(*b));
        }
        Value::Int(n) => {
            buf.push(TAG_INT);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        Value::Str(s) => {
            if let Some((tbl, static_cnt)) = intern
                && s.0 >= static_cnt
            {
                let text = tbl.get_str(*s);
                buf.push(TAG_STR_UTF8);
                write_len(text.len(), buf)?;
                buf.extend_from_slice(text.as_bytes());
            } else {
                buf.push(TAG_STR);
                buf.extend_from_slice(&s.0.to_le_bytes());
            }
        }
        Value::Atom(a) => {
            buf.push(TAG_ATOM);
            buf.extend_from_slice(&a.0.to_le_bytes());
        }
        Value::AtomSet(mask) => {
            buf.push(TAG_ATOM_SET);
            buf.extend_from_slice(&mask.to_le_bytes());
        }
        Value::IntRange(lo, hi) => {
            buf.push(TAG_INT_RANGE);
            buf.extend_from_slice(&lo.to_le_bytes());
            buf.extend_from_slice(&hi.to_le_bytes());
        }
        Value::Set(items) => {
            buf.push(TAG_SET);
            write_len(items.len(), buf)?;
            for item in items.iter() {
                encode_value_into(item, buf, depth + 1, intern)?;
            }
        }
        Value::Seq(items) => {
            buf.push(TAG_SEQ);
            write_len(items.len(), buf)?;
            for item in items.iter() {
                encode_value_into(item, buf, depth + 1, intern)?;
            }
        }
        Value::Record(fields) => {
            if let Some((tbl, static_cnt)) = intern
                && fields.iter().any(|(k, _)| k.0 >= static_cnt)
            {
                buf.push(TAG_RECORD_UTF8);
                write_len(fields.len(), buf)?;
                for (k, v) in fields.iter() {
                    let key_text = tbl.get_str(*k);
                    write_len(key_text.len(), buf)?;
                    buf.extend_from_slice(key_text.as_bytes());
                    encode_value_into(v, buf, depth + 1, intern)?;
                }
            } else {
                buf.push(TAG_RECORD);
                write_len(fields.len(), buf)?;
                for (k, v) in fields.iter() {
                    buf.extend_from_slice(&k.0.to_le_bytes());
                    encode_value_into(v, buf, depth + 1, intern)?;
                }
            }
        }
        Value::AtomFunc(entries) => {
            buf.push(TAG_ATOM_FUNC);
            write_len(entries.len(), buf)?;
            for (k, v) in entries.iter() {
                buf.extend_from_slice(&k.0.to_le_bytes());
                encode_value_into(v, buf, depth + 1, intern)?;
            }
        }
        Value::Func(entries) => {
            buf.push(TAG_FUNC);
            write_len(entries.len(), buf)?;
            for (k, v) in entries.iter() {
                encode_value_into(k, buf, depth + 1, intern)?;
                encode_value_into(v, buf, depth + 1, intern)?;
            }
        }
        Value::LazySet(_) => {
            let canonical = value.to_canonical()?;
            encode_value_into(&canonical, buf, depth + 1, intern)?;
        }
    }
    Ok(())
}

/// Decodes a [`State`] previously produced by [`encode_state`].
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, or has
/// trailing bytes.
pub fn decode_state(bytes: &[u8]) -> Result<State, CodecError> {
    decode_state_impl(bytes, None)
}

/// Decodes a [`State`] previously produced by [`encode_state_with_intern`],
/// interning any dynamic strings into `intern` and re-establishing local sorted
/// collection invariants.
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, contains
/// invalid UTF-8, or has trailing bytes.
pub fn decode_state_with_intern(bytes: &[u8], intern: &InternTable) -> Result<State, CodecError> {
    decode_state_impl(bytes, Some(intern))
}

fn decode_state_impl(bytes: &[u8], intern: Option<&InternTable>) -> Result<State, CodecError> {
    let mut cursor = Cursor::new(bytes);
    let count = cursor.read_checked_count(2)?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let (val, _) = decode_value_from(&mut cursor, 0, intern)?;
        values.push(val);
    }
    if cursor.remaining() != 0 {
        return Err(CodecError::TrailingBytes(cursor.remaining()));
    }
    Ok(State(values.into_boxed_slice()))
}

/// Decodes a single [`Value`] previously produced by [`encode_value`].
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, or has
/// trailing bytes.
pub fn decode_value(bytes: &[u8]) -> Result<Value, CodecError> {
    decode_value_impl(bytes, None)
}

/// Decodes a single [`Value`] previously produced by [`encode_value_with_intern`],
/// interning any dynamic strings into `intern`.
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, contains
/// invalid UTF-8, or has trailing bytes.
pub fn decode_value_with_intern(bytes: &[u8], intern: &InternTable) -> Result<Value, CodecError> {
    decode_value_impl(bytes, Some(intern))
}

fn decode_value_impl(bytes: &[u8], intern: Option<&InternTable>) -> Result<Value, CodecError> {
    let mut cursor = Cursor::new(bytes);
    let (value, _) = decode_value_from(&mut cursor, 0, intern)?;
    if cursor.remaining() != 0 {
        return Err(CodecError::TrailingBytes(cursor.remaining()));
    }
    Ok(value)
}

fn decode_utf8_str_text<'a>(
    cursor: &mut Cursor<'a>,
    intern: Option<&InternTable>,
    tag: u8,
) -> Result<&'a str, CodecError> {
    if intern.is_none() {
        return Err(CodecError::InvalidTag(tag));
    }
    let len = cursor.read_checked_count(1)?;
    let raw = cursor.take_slice(len)?;
    std::str::from_utf8(raw).map_err(|_| CodecError::InvalidUtf8)
}

fn decode_utf8_record(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
) -> Result<(Value, bool), CodecError> {
    let Some(tbl) = intern else {
        return Err(CodecError::InvalidTag(TAG_RECORD_UTF8));
    };
    let len = cursor.read_checked_count(4)?;
    let mut fields = Vec::with_capacity(len);
    for _ in 0..len {
        let key_str = decode_utf8_str_text(cursor, intern, TAG_RECORD_UTF8)?;
        let field = tbl.intern_str(key_str);
        let (val, _) = decode_value_from(cursor, depth + 1, intern)?;
        fields.push((field, val));
    }
    fields.sort_by_key(|(k, _)| *k);
    Ok((Value::Record(Arc::from(fields)), true))
}

fn decode_value_from(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
) -> Result<(Value, bool), CodecError> {
    if depth > MAX_CODEC_DEPTH {
        return Err(CodecError::DepthExceeded);
    }
    let tag = cursor.read_u8()?;
    match tag {
        TAG_BOOL => match cursor.read_u8()? {
            0 => Ok((Value::Bool(false), false)),
            1 => Ok((Value::Bool(true), false)),
            other => Err(CodecError::InvalidBool(other)),
        },
        TAG_INT => Ok((Value::Int(cursor.read_i64()?), false)),
        TAG_STR => Ok((Value::Str(StrId(cursor.read_u16()?)), false)),
        TAG_STR_UTF8 => {
            let text = decode_utf8_str_text(cursor, intern, TAG_STR_UTF8)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_STR_UTF8))?;
            Ok((Value::Str(tbl.intern_str(text)), true))
        }
        TAG_ATOM => Ok((Value::Atom(AtomId(cursor.read_u16()?)), false)),
        TAG_ATOM_SET => Ok((Value::AtomSet(cursor.read_u64()?), false)),
        TAG_INT_RANGE => {
            let lo = cursor.read_i64()?;
            let hi = cursor.read_i64()?;
            Ok((Value::IntRange(lo, hi), false))
        }
        TAG_SET => {
            let len = cursor.read_checked_count(2)?;
            let mut items = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (v, dyn_str) = decode_value_from(cursor, depth + 1, intern)?;
                any_dyn |= dyn_str;
                items.push(v);
            }
            if any_dyn {
                items.sort();
                items.dedup();
            }
            Ok((Value::Set(Arc::from(items)), any_dyn))
        }
        TAG_SEQ => {
            let len = cursor.read_checked_count(2)?;
            let mut items = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (v, dyn_str) = decode_value_from(cursor, depth + 1, intern)?;
                any_dyn |= dyn_str;
                items.push(v);
            }
            Ok((Value::Seq(Arc::from(items)), any_dyn))
        }
        TAG_RECORD => {
            let len = cursor.read_checked_count(4)?;
            let mut fields = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let field = StrId(cursor.read_u16()?);
                let (val, dyn_str) = decode_value_from(cursor, depth + 1, intern)?;
                any_dyn |= dyn_str;
                fields.push((field, val));
            }
            Ok((Value::Record(Arc::from(fields)), any_dyn))
        }
        TAG_RECORD_UTF8 => decode_utf8_record(cursor, depth, intern),
        TAG_ATOM_FUNC => {
            let len = cursor.read_checked_count(4)?;
            let mut entries = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let atom = AtomId(cursor.read_u16()?);
                let (val, dyn_str) = decode_value_from(cursor, depth + 1, intern)?;
                any_dyn |= dyn_str;
                entries.push((atom, val));
            }
            Ok((Value::AtomFunc(Arc::from(entries)), any_dyn))
        }
        TAG_FUNC => {
            let len = cursor.read_checked_count(4)?;
            let mut entries = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (key, k_dyn) = decode_value_from(cursor, depth + 1, intern)?;
                let (val, v_dyn) = decode_value_from(cursor, depth + 1, intern)?;
                any_dyn |= k_dyn | v_dyn;
                entries.push((key, val));
            }
            if any_dyn {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                entries.dedup_by(|a, b| a.0 == b.0);
            }
            Ok((Value::Func(Arc::from(entries)), any_dyn))
        }
        other => Err(CodecError::InvalidTag(other)),
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], CodecError> {
        let end = self.pos.checked_add(N).ok_or(CodecError::UnexpectedEof)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(CodecError::UnexpectedEof)?;
        self.pos = end;
        slice.try_into().map_err(|_| CodecError::UnexpectedEof)
    }

    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(len).ok_or(CodecError::UnexpectedEof)?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(CodecError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.take::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CodecError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, CodecError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, CodecError> {
        Ok(i64::from_le_bytes(self.take::<8>()?))
    }

    fn read_checked_count(&mut self, min_elem_bytes: usize) -> Result<usize, CodecError> {
        let raw = self.read_u32()?;
        let count = usize::try_from(raw).map_err(|_| CodecError::LengthOverflow)?;
        if count > self.remaining() / min_elem_bytes {
            return Err(CodecError::UnexpectedEof);
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eistla_ir::{BuiltinSet, InternTable, LazySet};

    #[test]
    fn round_trip_every_concrete_variant() {
        let intern = InternTable::new();
        let s_a = intern.intern_str("a");
        let s_b = intern.intern_str("b");
        let a_0 = intern.intern_atom("r0");
        let a_1 = intern.intern_atom("r1");
        let a_65 = {
            for idx in 2..=64 {
                let _ = intern.intern_atom(&format!("pad{idx}"));
            }
            intern.intern_atom("r65")
        };

        let samples = vec![
            Value::Bool(false),
            Value::Bool(true),
            Value::Int(i64::MIN),
            Value::Int(-42),
            Value::Int(0),
            Value::Int(i64::MAX),
            Value::Str(s_a),
            Value::Atom(a_1),
            Value::AtomSet(0),
            Value::AtomSet(0b1011),
            Value::AtomSet(u64::MAX),
            Value::IntRange(-10, 25),
            Value::make_set(
                vec![Value::Atom(a_65), Value::Int(7), Value::Bool(true)],
                Span::default(),
            )
            .unwrap(),
            Value::empty_seq(),
            Value::Seq(Arc::from([
                Value::Int(1),
                Value::Str(s_b),
                Value::Bool(false),
            ])),
            Value::make_record(vec![(s_b, Value::Int(9)), (s_a, Value::Atom(a_0))]),
            Value::make_func(
                vec![
                    (Value::Atom(a_1), Value::Str(s_a)),
                    (Value::Atom(a_0), Value::Int(12)),
                ],
                Span::default(),
            )
            .unwrap(),
            Value::make_func(
                vec![
                    (Value::Seq(Arc::from([Value::Int(1)])), Value::Atom(a_0)),
                    (Value::Bool(true), Value::Int(99)),
                ],
                Span::default(),
            )
            .unwrap(),
        ];

        for val in &samples {
            let encoded = encode_value(val).unwrap();
            let encoded_again = encode_value(val).unwrap();
            assert_eq!(encoded, encoded_again, "encoding must be deterministic");
            let decoded = decode_value(&encoded).unwrap();
            assert_eq!(&decoded, val);
            assert_eq!(
                decoded.fingerprint128().unwrap(),
                val.fingerprint128().unwrap()
            );
        }

        let state = State(samples.into_boxed_slice());
        let state_bytes = encode_state(&state).unwrap();
        let decoded_state = decode_state(&state_bytes).unwrap();
        assert_eq!(decoded_state, state);
        assert_eq!(
            decoded_state.fingerprint128().unwrap(),
            state.fingerprint128().unwrap()
        );
    }

    #[test]
    fn canonicalizes_finite_lazy_sets_and_rejects_infinite() {
        let intern = InternTable::new();
        let f_x = intern.intern_str("x");
        let f_y = intern.intern_str("y");
        let a_0 = intern.intern_atom("a0");

        let finite_lazy_variants = vec![
            Value::make_func_set(Value::make_int_range(1, 2), Value::boolean_set()),
            Value::make_record_set(vec![
                (f_x, Value::make_int_range(1, 2)),
                (f_y, Value::AtomSet(1)),
            ]),
            Value::make_subset(
                Value::make_set(vec![Value::Int(1), Value::Int(2)], Span::default()).unwrap(),
            ),
            Value::LazySet(Arc::new(LazySet::Union(Arc::from([
                Value::make_int_range(1, 2),
                Value::make_int_range(2, 4),
            ])))),
            Value::LazySet(Arc::new(LazySet::Intersect(Arc::from([
                Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat))),
                Value::make_int_range(-2, 2),
            ])))),
            Value::LazySet(Arc::new(LazySet::Diff(
                Value::make_int_range(1, 4),
                Value::make_int_range(2, 3),
            ))),
            Value::cross(
                vec![Value::make_int_range(1, 2), Value::AtomSet(1 << a_0.0)],
                Span::default(),
            )
            .unwrap(),
        ];

        for lazy in &finite_lazy_variants {
            let state = State(Box::new([
                Value::Seq(Arc::from([lazy.clone()])),
                lazy.clone(),
            ]));
            let bytes = encode_state(&state).unwrap();
            let decoded = decode_state(&bytes).unwrap();
            assert_eq!(decoded, state);
            assert_eq!(
                decoded.fingerprint128().unwrap(),
                state.fingerprint128().unwrap()
            );
            assert!(!matches!(decoded.0[1], Value::LazySet(_)));
        }

        let infinite_nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let inf_err = encode_value(&infinite_nat).unwrap_err();
        assert!(matches!(inf_err.kind, EvalErrorKind::InfiniteSet { .. }));

        let infinite_seq = Value::make_seq_set(Value::boolean_set());
        let seq_err = encode_state(&State(Box::new([infinite_seq]))).unwrap_err();
        assert!(matches!(seq_err.kind, EvalErrorKind::InfiniteSet { .. }));
    }

    #[test]
    fn rejects_corrupt_or_truncated_bytes() {
        assert_eq!(decode_value(&[]), Err(CodecError::UnexpectedEof));
        assert_eq!(decode_value(&[0xFF]), Err(CodecError::InvalidTag(0xFF)));
        assert_eq!(
            decode_value(&[TAG_BOOL, 2]),
            Err(CodecError::InvalidBool(2))
        );
        assert_eq!(
            decode_value(&[TAG_BOOL, 1, 0x00]),
            Err(CodecError::TrailingBytes(1))
        );

        let mut oversized_seq = vec![TAG_SEQ];
        oversized_seq.extend_from_slice(&1_000_000u32.to_le_bytes());
        assert_eq!(decode_value(&oversized_seq), Err(CodecError::UnexpectedEof));

        let mut deep = Vec::new();
        for _ in 0..=(MAX_CODEC_DEPTH + 1) {
            deep.push(TAG_SEQ);
            deep.extend_from_slice(&1u32.to_le_bytes());
        }
        deep.push(TAG_BOOL);
        deep.push(1);
        assert_eq!(decode_value(&deep), Err(CodecError::DepthExceeded));
    }

    #[test]
    fn check_state_encodable_matches_encode_limits() {
        let mut ok_val = Value::Int(0);
        for _ in 0..MAX_CODEC_DEPTH {
            ok_val = Value::Seq(Arc::from([ok_val]));
        }
        assert!(check_state_encodable(&State(Box::new([ok_val.clone()]))).is_ok());

        let too_deep = Value::Seq(Arc::from([ok_val]));
        let err = check_state_encodable(&State(Box::new([too_deep]))).unwrap_err();
        assert!(matches!(err.kind, EvalErrorKind::EvalFailure { .. }));

        let inf = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let inf_err = check_state_encodable(&State(Box::new([inf]))).unwrap_err();
        assert!(matches!(inf_err.kind, EvalErrorKind::InfiniteSet { .. }));
    }

    fn make_tuple_fn(a: StrId, b: StrId) -> Value {
        let f = Value::make_func(
            vec![
                (Value::Seq(Arc::from([Value::Str(a)])), Value::Int(100)),
                (Value::Seq(Arc::from([Value::Str(b)])), Value::Int(200)),
            ],
            Span::default(),
        )
        .unwrap();
        assert!(matches!(f, Value::Func(_)));
        f
    }

    #[test]
    fn dynamic_strings_encode_decode_across_opposite_intern_orders() {
        let sp = Span::default();
        let tbl_sender = InternTable::from_seeded(&["static_f"], &[]);
        let static_cnt = u16::try_from(tbl_sender.str_count()).unwrap();
        let s_static = tbl_sender.intern_str("static_f");
        let s_dyn_a = tbl_sender.intern_str("dyn_alpha");
        let s_dyn_b = tbl_sender.intern_str("dyn_beta");
        let s_dyn_rec_k1 = tbl_sender.intern_str("k_one");
        let s_dyn_rec_k2 = tbl_sender.intern_str("k_two");

        // Receiver pre-interns dynamic strings in reversed order after the same static seed.
        let tbl_recv = InternTable::from_seeded(&["static_f"], &[]);
        let r_dyn_rec_k2 = tbl_recv.intern_str("k_two");
        let r_dyn_rec_k1 = tbl_recv.intern_str("k_one");
        let r_dyn_b = tbl_recv.intern_str("dyn_beta");
        let r_dyn_a = tbl_recv.intern_str("dyn_alpha");
        assert_ne!(s_dyn_a, r_dyn_a);

        let sender_set =
            Value::make_set(vec![Value::Str(s_dyn_a), Value::Str(s_dyn_b)], sp).unwrap();
        let sender_rec = Value::make_record(vec![
            (s_dyn_rec_k1, Value::Str(s_dyn_a)),
            (s_dyn_rec_k2, Value::Int(7)),
            (s_static, Value::Bool(true)),
        ]);
        let sender_fn = Value::make_func(
            vec![
                (Value::Str(s_dyn_a), Value::Int(10)),
                (Value::Str(s_dyn_b), Value::Int(20)),
            ],
            sp,
        )
        .unwrap();
        let sender_state = State(Box::new([
            Value::Str(s_dyn_a),
            sender_set,
            sender_rec,
            sender_fn,
            make_tuple_fn(s_dyn_a, s_dyn_b),
        ]));

        let bytes = encode_state_with_intern(&sender_state, &tbl_sender, static_cnt).unwrap();
        assert_eq!(
            decode_state(&bytes),
            Err(CodecError::InvalidTag(TAG_STR_UTF8))
        );

        let decoded = decode_state_with_intern(&bytes, &tbl_recv).unwrap();
        assert_eq!(decoded.0[0], Value::Str(r_dyn_a));
        assert!(decoded.0[1].contains(&Value::Str(r_dyn_a), sp).unwrap());
        assert!(decoded.0[1].contains(&Value::Str(r_dyn_b), sp).unwrap());
        // Sorted local Record & Func lookup invariants hold even under reversed StrIds!
        assert_eq!(
            decoded.0[2].apply(&Value::Str(r_dyn_rec_k1), sp).unwrap(),
            Value::Str(r_dyn_a)
        );
        assert_eq!(
            decoded.0[2].apply(&Value::Str(r_dyn_rec_k2), sp).unwrap(),
            Value::Int(7)
        );
        assert_eq!(
            decoded.0[3].apply(&Value::Str(r_dyn_a), sp).unwrap(),
            Value::Int(10)
        );
        assert_eq!(
            decoded.0[3].apply(&Value::Str(r_dyn_b), sp).unwrap(),
            Value::Int(20)
        );
        let tuple_key = |s| Value::Seq(Arc::from([Value::Str(s)]));
        assert_eq!(
            decoded.0[4].apply(&tuple_key(r_dyn_a), sp).unwrap(),
            Value::Int(100)
        );
        assert_eq!(
            decoded.0[4].apply(&tuple_key(r_dyn_b), sp).unwrap(),
            Value::Int(200)
        );
    }
}
