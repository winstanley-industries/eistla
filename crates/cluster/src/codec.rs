//! Deterministic binary codec for [`eistla_ir::State`] and all finite [`eistla_ir::Value`] variants.

use std::fmt;
use std::sync::Arc;

use eistla_ir::{
    AtomId, Binder, BinderPattern, BuiltinSet, CompiledSpec, EvalContext, EvalError, EvalErrorKind,
    EvalResult, HirExpr, InternTable, LazyFunc, LazyFuncEvalWireRepr, LazyFuncWireRepr, LazySet,
    LocalId, LocalOpDef, OpId, SetPredWireBinding, SetPredWireCallable, SetPredWireRepr,
    SetPredWireView, Span, State, StrId, Value,
};
use eistla_runtime::{
    build_runtime_lazy_func_from_wire, build_runtime_set_pred_from_wire_with_base,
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
const TAG_REAL: u8 = 0x0C;
const TAG_INFINITY: u8 = 0x0D;
const TAG_STR_UTF8: u8 = 0x12;
const TAG_RECORD_UTF8: u8 = 0x13;
const TAG_ATOM_UTF8: u8 = 0x14;
const TAG_ATOM_SET_UTF8: u8 = 0x15;
const TAG_ATOM_FUNC_UTF8: u8 = 0x16;
const TAG_LAZY_BUILTIN: u8 = 0x17;
const TAG_LAZY_FUNC_SET: u8 = 0x18;
const TAG_LAZY_RECORD_SET: u8 = 0x19;
const TAG_LAZY_SUBSET: u8 = 0x1A;
const TAG_LAZY_SEQ: u8 = 0x1B;
const TAG_LAZY_UNION: u8 = 0x1C;
const TAG_LAZY_INTERSECT: u8 = 0x1D;
const TAG_LAZY_DIFF: u8 = 0x1E;
const TAG_LAZY_CROSS: u8 = 0x1F;
const TAG_LAZY_SET_PRED: u8 = 0x20;
const TAG_LAZY_UNNORM: u8 = 0x21;
const TAG_STR_UTF16: u8 = 0x22;
const TAG_RECORD_UTF16: u8 = 0x23;
const TAG_LAZY_FUNC: u8 = 0x24;

/// Context enabling structural wire transport of unenumerable [`LazySet`] and
/// [`LazySet::SetPred`] values alongside dynamic interned strings and model atoms.
#[derive(Clone, Copy)]
pub struct CodecEvalCtx<'a> {
    pub intern: &'a InternTable,
    pub static_str_count: u16,
    pub static_atom_count: u16,
    pub spec: Option<&'a Arc<CompiledSpec>>,
    pub eval_ctx: Option<&'a Arc<dyn EvalContext>>,
}

/// Error returned when decoding malformed or truncated state bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    UnexpectedEof,
    InvalidTag(u8),
    InvalidBool(u8),
    InvalidRational(i64, i64),
    InvalidUtf8,
    DepthExceeded,
    TrailingBytes(usize),
    LengthOverflow,
    MissingEvalContext,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("Unexpected end of encoded state buffer"),
            Self::InvalidTag(tag) => write!(f, "Invalid encoded Value tag: 0x{tag:02x}"),
            Self::InvalidBool(b) => write!(f, "Invalid encoded boolean byte: 0x{b:02x}"),
            Self::InvalidRational(num, den) => {
                write!(f, "Invalid encoded rational value: {num}/{den}")
            }
            Self::InvalidUtf8 => f.write_str("Invalid UTF-8 in encoded dynamic string"),
            Self::DepthExceeded => f.write_str("Encoded value exceeds maximum nesting depth"),
            Self::TrailingBytes(n) => write!(f, "Encoded buffer has {n} trailing bytes"),
            Self::LengthOverflow => f.write_str("Encoded collection length overflows usize"),
            Self::MissingEvalContext => {
                f.write_str("Cannot decode LazySet::SetPred without spec and evaluation context")
            }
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
    encode_state_impl(state, Some((intern, static_str_count, u16::MAX)))
}

/// Encodes a complete [`State`], serializing dynamic strings (`StrId >= static_str_count`)
/// and dynamic model values (`AtomId >= static_atom_count`) by UTF-8 content via `intern`.
///
/// # Errors
///
/// Returns [`EvalError`] if the state contains an infinite `LazySet`, exceeds the
/// codec nesting depth, or overflows a `u32` collection length.
pub fn encode_state_with_intern_vocab(
    state: &State,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> EvalResult<Vec<u8>> {
    encode_state_impl(state, Some((intern, static_str_count, static_atom_count)))
}

fn encode_state_impl(
    state: &State,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(state.0.len().saturating_mul(16).saturating_add(4));
    write_len(state.0.len(), &mut buf)?;
    for value in &state.0 {
        encode_value_into(value, &mut buf, 0, intern, false)?;
    }
    Ok(buf)
}

/// Encodes a [`State`] using full [`CodecEvalCtx`], preserving unenumerable [`LazySet`]
/// and [`LazySet::SetPred`] values structurally when canonical enumeration fails.
///
/// # Errors
///
/// Returns [`EvalError`] if encoding exceeds codec depth or length limits.
pub fn encode_state_with_ctx(state: &State, ctx: &CodecEvalCtx<'_>) -> EvalResult<Vec<u8>> {
    encode_state_with_ctx_opt(state, ctx, true)
}

/// Encodes a [`State`] using [`CodecEvalCtx`], optionally preserving unenumerable
/// [`LazySet`] and [`LazySet::SetPred`] values structurally when `allow_lazy_fallback`
/// is `true`.
///
/// # Errors
///
/// Returns [`EvalError`] if encoding fails finiteness (when `allow_lazy_fallback` is
/// `false`), depth, or length checks.
pub fn encode_state_with_ctx_opt(
    state: &State,
    ctx: &CodecEvalCtx<'_>,
    allow_lazy_fallback: bool,
) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(state.0.len().saturating_mul(16).saturating_add(4));
    write_len(state.0.len(), &mut buf)?;
    let intern = Some((ctx.intern, ctx.static_str_count, ctx.static_atom_count));
    for value in &state.0 {
        encode_value_into(value, &mut buf, 0, intern, allow_lazy_fallback)?;
    }
    Ok(buf)
}

/// Encodes a single [`Value`] using full [`CodecEvalCtx`], preserving unenumerable
/// [`LazySet`] and [`LazySet::SetPred`] values structurally.
///
/// # Errors
///
/// Returns [`EvalError`] if encoding exceeds codec depth or length limits.
pub fn encode_value_with_ctx(value: &Value, ctx: &CodecEvalCtx<'_>) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(16);
    let intern = Some((ctx.intern, ctx.static_str_count, ctx.static_atom_count));
    encode_value_into(value, &mut buf, 0, intern, true)?;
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
    encode_value_impl(value, Some((intern, static_str_count, u16::MAX)))
}

/// Encodes a single [`Value`], serializing dynamic strings (`StrId >= static_str_count`)
/// and dynamic model values (`AtomId >= static_atom_count`) by UTF-8 content via `intern`.
///
/// # Errors
///
/// Returns [`EvalError`] if `value` contains an infinite `LazySet` or exceeds
/// codec limits.
pub fn encode_value_with_intern_vocab(
    value: &Value,
    intern: &InternTable,
    static_str_count: u16,
    static_atom_count: u16,
) -> EvalResult<Vec<u8>> {
    encode_value_impl(value, Some((intern, static_str_count, static_atom_count)))
}

fn encode_value_impl(
    value: &Value,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(16);
    encode_value_into(value, &mut buf, 0, intern, false)?;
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
    check_state_encodable_with_lazy_fallback(state, false)
}

/// Zero-allocation check mirroring [`encode_state_with_ctx_opt`] that every value
/// in `state` satisfies codec depth, length, and finiteness/wire-encodability limits.
///
/// # Errors
///
/// Returns [`EvalError`] if the state contains an unencodable `LazySet`, exceeds the
/// codec nesting depth, or overflows a `u32` collection length.
pub fn check_state_encodable_with_lazy_fallback(
    state: &State,
    allow_lazy_fallback: bool,
) -> EvalResult<()> {
    let _ = check_len(state.0.len())?;
    for value in &state.0 {
        check_value_encodable(value, 0, allow_lazy_fallback)?;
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

fn check_value_encodable(value: &Value, depth: usize, allow_lazy_fallback: bool) -> EvalResult<()> {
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
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::Str(_)
        | Value::Atom(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _) => {}
        Value::Set(items) | Value::Seq(items) => {
            let _ = check_len(items.len())?;
            for item in items.iter() {
                check_value_encodable(item, depth + 1, allow_lazy_fallback)?;
            }
        }
        Value::Record(fields) => {
            let _ = check_len(fields.len())?;
            for (_, v) in fields.iter() {
                check_value_encodable(v, depth + 1, allow_lazy_fallback)?;
            }
        }
        Value::AtomFunc(entries) => {
            let _ = check_len(entries.len())?;
            for (_, v) in entries.iter() {
                check_value_encodable(v, depth + 1, allow_lazy_fallback)?;
            }
        }
        Value::Func(entries) => {
            let _ = check_len(entries.len())?;
            for (k, v) in entries.iter() {
                check_value_encodable(k, depth + 1, allow_lazy_fallback)?;
                check_value_encodable(v, depth + 1, allow_lazy_fallback)?;
            }
        }
        Value::LazySet(lazy) => {
            if !value.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canonical) = value.to_canonical()
            {
                check_value_encodable(&canonical, depth + 1, allow_lazy_fallback)?;
            } else if allow_lazy_fallback || value.allows_empty_cross_enum(Span::default()) {
                check_lazy_set_encodable_structural(lazy, depth + 1)?;
            } else {
                let canonical = value.to_canonical()?;
                check_value_encodable(&canonical, depth + 1, false)?;
            }
        }
        Value::LazyFunc(lf) => {
            if let Some(canonical) = value.lazy_func_as_canonical_for_cmp() {
                check_value_encodable(&canonical, depth + 1, allow_lazy_fallback)?;
            } else if !lf
                .eval
                .domain()
                .exceeds_enum_limit(Span::default())
                .unwrap_or(true)
                && let Ok(canonical) = value.to_canonical_func(Span::default())
            {
                check_value_encodable(&canonical, depth + 1, allow_lazy_fallback)?;
            } else if lf.eval.domain().allows_empty_cross_enum(Span::default())
                && let Some(repr) = lf.to_wire_repr()
            {
                check_lazy_func_encodable(&repr, depth + 1)?;
            } else {
                let canonical = value.to_canonical_func(Span::default())?;
                check_value_encodable(&canonical, depth + 1, allow_lazy_fallback)?;
            }
        }
    }
    Ok(())
}

fn check_lazy_set_encodable_structural(lazy: &LazySet, depth: usize) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    match lazy {
        LazySet::Builtin(_) => {}
        LazySet::FuncSet { domain, codomain } | LazySet::Diff(domain, codomain) => {
            check_value_encodable(domain, depth + 1, true)?;
            check_value_encodable(codomain, depth + 1, true)?;
        }
        LazySet::RecordSet(fields) => {
            let _ = check_len(fields.len())?;
            for (_, v) in fields.iter() {
                check_value_encodable(v, depth + 1, true)?;
            }
        }
        LazySet::Subset(base) | LazySet::Seq(base) => {
            check_value_encodable(base, depth + 1, true)?;
        }
        LazySet::Union(parts)
        | LazySet::Intersect(parts)
        | LazySet::Cross(parts)
        | LazySet::Unnorm { items: parts, .. } => {
            let _ = check_len(parts.len())?;
            for p in parts.iter() {
                check_value_encodable(p, depth + 1, true)?;
            }
        }
        LazySet::SetPred { base, pred } => {
            if pred.to_wire_repr().is_none() {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message:
                            "Cannot serialize unenumerable SetPred without wire representation"
                                .to_owned(),
                    },
                    Span::default(),
                ));
            }
            check_value_encodable(base, depth + 1, true)?;
        }
    }
    Ok(())
}

fn write_len(len: usize, buf: &mut Vec<u8>) -> EvalResult<()> {
    let count = check_len(len)?;
    buf.extend_from_slice(&count.to_le_bytes());
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn encode_value_into(
    value: &Value,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
    allow_lazy_fallback: bool,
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
        Value::Real(num, den) => {
            buf.push(TAG_REAL);
            buf.extend_from_slice(&num.to_le_bytes());
            buf.extend_from_slice(&den.to_le_bytes());
        }
        Value::Infinity(neg) => {
            buf.push(TAG_INFINITY);
            buf.push(u8::from(*neg));
        }
        Value::Str(s) => {
            if let Some((tbl, static_cnt, _)) = intern
                && s.0 >= static_cnt
            {
                if tbl.has_unpaired_surrogate(*s) {
                    let units = tbl.get_str_utf16(*s);
                    buf.push(TAG_STR_UTF16);
                    write_len(units.len(), buf)?;
                    for u in units {
                        buf.extend_from_slice(&u.to_le_bytes());
                    }
                } else {
                    let text = tbl.get_str(*s);
                    buf.push(TAG_STR_UTF8);
                    write_len(text.len(), buf)?;
                    buf.extend_from_slice(text.as_bytes());
                }
            } else {
                buf.push(TAG_STR);
                buf.extend_from_slice(&s.0.to_le_bytes());
            }
        }
        Value::Atom(a) => {
            if let Some((tbl, _, static_atom_cnt)) = intern
                && a.0 >= static_atom_cnt
            {
                let name = tbl.get_atom(*a);
                buf.push(TAG_ATOM_UTF8);
                write_len(name.len(), buf)?;
                buf.extend_from_slice(name.as_bytes());
            } else {
                buf.push(TAG_ATOM);
                buf.extend_from_slice(&a.0.to_le_bytes());
            }
        }
        Value::AtomSet(mask) => {
            if let Some((tbl, _, static_atom_cnt)) = intern
                && *mask != 0
                && static_atom_cnt < 64
                && (*mask >> u32::from(static_atom_cnt)) != 0
            {
                buf.push(TAG_ATOM_SET_UTF8);
                write_len(mask.count_ones() as usize, buf)?;
                let mut m = *mask;
                while m != 0 {
                    let bit = m.trailing_zeros();
                    m &= m - 1;
                    let aid = AtomId(u16::try_from(bit).unwrap_or(u16::MAX));
                    let name = tbl.get_atom(aid);
                    write_len(name.len(), buf)?;
                    buf.extend_from_slice(name.as_bytes());
                }
            } else {
                buf.push(TAG_ATOM_SET);
                buf.extend_from_slice(&mask.to_le_bytes());
            }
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
                encode_value_into(item, buf, depth + 1, intern, allow_lazy_fallback)?;
            }
        }
        Value::Seq(items) => {
            buf.push(TAG_SEQ);
            write_len(items.len(), buf)?;
            for item in items.iter() {
                encode_value_into(item, buf, depth + 1, intern, allow_lazy_fallback)?;
            }
        }
        Value::Record(fields) => {
            if let Some((tbl, static_cnt, _)) = intern
                && fields.iter().any(|(k, _)| k.0 >= static_cnt)
            {
                if fields.iter().any(|(k, _)| tbl.has_unpaired_surrogate(*k)) {
                    buf.push(TAG_RECORD_UTF16);
                    write_len(fields.len(), buf)?;
                    for (k, v) in fields.iter() {
                        let units = tbl.get_str_utf16(*k);
                        write_len(units.len(), buf)?;
                        for u in units {
                            buf.extend_from_slice(&u.to_le_bytes());
                        }
                        encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
                    }
                } else {
                    buf.push(TAG_RECORD_UTF8);
                    write_len(fields.len(), buf)?;
                    for (k, v) in fields.iter() {
                        let key_text = tbl.get_str(*k);
                        write_len(key_text.len(), buf)?;
                        buf.extend_from_slice(key_text.as_bytes());
                        encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
                    }
                }
            } else {
                buf.push(TAG_RECORD);
                write_len(fields.len(), buf)?;
                for (k, v) in fields.iter() {
                    buf.extend_from_slice(&k.0.to_le_bytes());
                    encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
                }
            }
        }
        Value::AtomFunc(entries) => {
            if let Some((tbl, _, static_atom_cnt)) = intern
                && entries.iter().any(|(k, _)| k.0 >= static_atom_cnt)
            {
                buf.push(TAG_ATOM_FUNC_UTF8);
                write_len(entries.len(), buf)?;
                for (k, v) in entries.iter() {
                    let name = tbl.get_atom(*k);
                    write_len(name.len(), buf)?;
                    buf.extend_from_slice(name.as_bytes());
                    encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
                }
            } else {
                buf.push(TAG_ATOM_FUNC);
                write_len(entries.len(), buf)?;
                for (k, v) in entries.iter() {
                    buf.extend_from_slice(&k.0.to_le_bytes());
                    encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
                }
            }
        }
        Value::Func(entries) => {
            buf.push(TAG_FUNC);
            write_len(entries.len(), buf)?;
            for (k, v) in entries.iter() {
                encode_value_into(k, buf, depth + 1, intern, allow_lazy_fallback)?;
                encode_value_into(v, buf, depth + 1, intern, allow_lazy_fallback)?;
            }
        }
        Value::LazySet(lazy) => {
            if !value.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canonical) = value.to_canonical()
            {
                encode_value_into(&canonical, buf, depth + 1, intern, allow_lazy_fallback)?;
            } else if allow_lazy_fallback || value.allows_empty_cross_enum(Span::default()) {
                encode_lazy_set_structural(lazy, buf, depth + 1, intern)?;
            } else {
                let canonical = value.to_canonical()?;
                encode_value_into(&canonical, buf, depth + 1, intern, false)?;
            }
        }
        Value::LazyFunc(lf) => {
            if let Some(canonical) = value.lazy_func_as_canonical_for_cmp() {
                encode_value_into(&canonical, buf, depth + 1, intern, allow_lazy_fallback)?;
            } else if !lf
                .eval
                .domain()
                .exceeds_enum_limit(Span::default())
                .unwrap_or(true)
                && let Ok(canonical) = value.to_canonical_func(Span::default())
            {
                encode_value_into(&canonical, buf, depth + 1, intern, allow_lazy_fallback)?;
            } else if lf.eval.domain().allows_empty_cross_enum(Span::default())
                && let Some(repr) = lf.to_wire_repr()
            {
                encode_lazy_func_repr(&repr, buf, depth + 1, intern)?;
            } else {
                let canonical = value.to_canonical_func(Span::default())?;
                encode_value_into(&canonical, buf, depth + 1, intern, allow_lazy_fallback)?;
            }
        }
    }
    Ok(())
}

#[inline(never)]
fn encode_lazy_set_structural(
    lazy: &LazySet,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    match lazy {
        LazySet::Builtin(bs) => {
            buf.push(TAG_LAZY_BUILTIN);
            let tag = match bs {
                BuiltinSet::Nat => 0u8,
                BuiltinSet::Int => 1,
                BuiltinSet::Str => 2,
                BuiltinSet::Real => 3,
                BuiltinSet::Any => 4,
            };
            buf.push(tag);
        }
        LazySet::FuncSet { domain, codomain } => {
            buf.push(TAG_LAZY_FUNC_SET);
            encode_value_into(domain, buf, depth + 1, intern, true)?;
            encode_value_into(codomain, buf, depth + 1, intern, true)?;
        }
        LazySet::RecordSet(fields) => {
            buf.push(TAG_LAZY_RECORD_SET);
            write_len(fields.len(), buf)?;
            for (k, v) in fields.iter() {
                encode_str_id_field(*k, buf, intern)?;
                encode_value_into(v, buf, depth + 1, intern, true)?;
            }
        }
        LazySet::Subset(base) => {
            buf.push(TAG_LAZY_SUBSET);
            encode_value_into(base, buf, depth + 1, intern, true)?;
        }
        LazySet::Seq(base) => {
            buf.push(TAG_LAZY_SEQ);
            encode_value_into(base, buf, depth + 1, intern, true)?;
        }
        LazySet::Union(parts) => {
            buf.push(TAG_LAZY_UNION);
            write_len(parts.len(), buf)?;
            for p in parts.iter() {
                encode_value_into(p, buf, depth + 1, intern, true)?;
            }
        }
        LazySet::Intersect(parts) => {
            buf.push(TAG_LAZY_INTERSECT);
            write_len(parts.len(), buf)?;
            for p in parts.iter() {
                encode_value_into(p, buf, depth + 1, intern, true)?;
            }
        }
        LazySet::Diff(lhs, rhs) => {
            buf.push(TAG_LAZY_DIFF);
            encode_value_into(lhs, buf, depth + 1, intern, true)?;
            encode_value_into(rhs, buf, depth + 1, intern, true)?;
        }
        LazySet::Cross(parts) => {
            buf.push(TAG_LAZY_CROSS);
            write_len(parts.len(), buf)?;
            for p in parts.iter() {
                encode_value_into(p, buf, depth + 1, intern, true)?;
            }
        }
        LazySet::SetPred { base, pred } => {
            let Some(repr) = pred.to_wire_repr() else {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message:
                            "Cannot serialize unenumerable SetPred without wire representation"
                                .to_owned(),
                    },
                    Span::default(),
                ));
            };
            buf.push(TAG_LAZY_SET_PRED);
            encode_value_into(base, buf, depth + 1, intern, true)?;
            encode_set_pred_repr(&repr, buf, depth + 1, intern)?;
        }
        LazySet::Unnorm { items, .. } => {
            buf.push(TAG_LAZY_UNNORM);
            write_len(items.len(), buf)?;
            for p in items.iter() {
                encode_value_into(p, buf, depth + 1, intern, true)?;
            }
        }
    }
    Ok(())
}

fn encode_str_id_field(
    s: StrId,
    buf: &mut Vec<u8>,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    if let Some((tbl, static_cnt, _)) = intern
        && s.0 >= static_cnt
    {
        if tbl.has_unpaired_surrogate(s) {
            let units = tbl.get_str_utf16(s);
            buf.push(2);
            write_len(units.len(), buf)?;
            for u in units {
                buf.extend_from_slice(&u.to_le_bytes());
            }
        } else {
            let text = tbl.get_str(s);
            buf.push(1);
            write_len(text.len(), buf)?;
            buf.extend_from_slice(text.as_bytes());
        }
    } else {
        buf.push(0);
        buf.extend_from_slice(&s.0.to_le_bytes());
    }
    Ok(())
}

fn encode_atom_id_field(
    a: AtomId,
    buf: &mut Vec<u8>,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    if let Some((tbl, _, static_atom_cnt)) = intern
        && a.0 >= static_atom_cnt
    {
        let name = tbl.get_atom(a);
        buf.push(1);
        write_len(name.len(), buf)?;
        buf.extend_from_slice(name.as_bytes());
    } else {
        buf.push(0);
        buf.extend_from_slice(&a.0.to_le_bytes());
    }
    Ok(())
}

fn decode_atom_id_field(
    cursor: &mut Cursor<'_>,
    intern: Option<&InternTable>,
) -> Result<(AtomId, bool), CodecError> {
    match cursor.read_u8()? {
        0 => Ok((AtomId(cursor.read_u16()?), false)),
        1 => {
            let name = decode_utf8_str_text(cursor, intern, TAG_ATOM_UTF8)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_ATOM_UTF8))?;
            Ok((tbl.intern_atom(name), true))
        }
        other => Err(CodecError::InvalidTag(other)),
    }
}

fn encode_atom_perm(
    atom_perm: &[(AtomId, AtomId)],
    buf: &mut Vec<u8>,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    write_len(atom_perm.len(), buf)?;
    for &(orig, mapped) in atom_perm {
        encode_atom_id_field(orig, buf, intern)?;
        encode_atom_id_field(mapped, buf, intern)?;
    }
    Ok(())
}

fn decode_atom_perm(
    cursor: &mut Cursor<'_>,
    intern: Option<&InternTable>,
) -> Result<(Vec<(AtomId, AtomId)>, bool), CodecError> {
    let len = cursor.read_checked_count(4)?;
    let mut atom_perm = Vec::with_capacity(len);
    let mut any_dyn = false;
    for _ in 0..len {
        let (orig, d1) = decode_atom_id_field(cursor, intern)?;
        let (mapped, d2) = decode_atom_id_field(cursor, intern)?;
        any_dyn |= d1 | d2;
        atom_perm.push((orig, mapped));
    }
    Ok((atom_perm, any_dyn))
}

fn encode_bytes_slice(bytes: &[u8], buf: &mut Vec<u8>) -> EvalResult<()> {
    write_len(bytes.len(), buf)?;
    buf.extend_from_slice(bytes);
    Ok(())
}

fn encode_set_pred_repr(
    repr: &SetPredWireRepr,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    encode_bytes_slice(&repr.pattern.to_bytes(), buf)?;
    encode_bytes_slice(&repr.pred.to_bytes(), buf)?;
    buf.push(u8::from(repr.in_prime));
    encode_wire_view(&repr.view, buf, depth, intern)?;
    encode_wire_locals(&repr.captured_locals, buf, depth + 1, intern)?;
    write_len(repr.solver_let_seqs.len(), buf)?;
    for &seq in &repr.solver_let_seqs {
        buf.extend_from_slice(&seq.to_le_bytes());
    }
    encode_atom_perm(&repr.atom_perm, buf, intern)?;
    Ok(())
}

fn encode_wire_view(
    view: &SetPredWireView,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    match view {
        SetPredWireView::Complete {
            cur,
            next,
            enabled_next,
            enabled_cur,
        } => {
            buf.push(0);
            write_len(cur.len(), buf)?;
            for slot in cur {
                encode_opt_value(slot.as_ref(), buf, depth + 1, intern)?;
            }
            match next {
                None => buf.push(0),
                Some(slots) => {
                    buf.push(1);
                    write_len(slots.len(), buf)?;
                    for slot in slots {
                        encode_opt_value(slot.as_ref(), buf, depth + 1, intern)?;
                    }
                }
            }
            match enabled_next {
                None => buf.push(0),
                Some((sid, slots)) => {
                    buf.push(1);
                    buf.extend_from_slice(&sid.to_le_bytes());
                    write_len(slots.len(), buf)?;
                    for slot in slots {
                        encode_opt_value(slot.as_ref(), buf, depth + 1, intern)?;
                    }
                }
            }
            write_len(enabled_cur.len(), buf)?;
            for (sid, vals) in enabled_cur {
                buf.extend_from_slice(&sid.to_le_bytes());
                write_len(vals.len(), buf)?;
                for v in vals {
                    encode_value_into(v, buf, depth + 1, intern, true)?;
                }
            }
        }
        SetPredWireView::PartialInit(slots) => {
            buf.push(1);
            write_len(slots.len(), buf)?;
            for slot in slots {
                encode_opt_value(slot.as_ref(), buf, depth + 1, intern)?;
            }
        }
    }
    Ok(())
}

fn check_wire_view_encodable(view: &SetPredWireView, depth: usize) -> EvalResult<()> {
    match view {
        SetPredWireView::Complete {
            cur,
            next,
            enabled_next,
            enabled_cur,
        } => {
            for slot in cur.iter().flatten() {
                check_value_encodable(slot, depth + 1, true)?;
            }
            if let Some(slots) = next {
                for slot in slots.iter().flatten() {
                    check_value_encodable(slot, depth + 1, true)?;
                }
            }
            if let Some((_, slots)) = enabled_next {
                for slot in slots.iter().flatten() {
                    check_value_encodable(slot, depth + 1, true)?;
                }
            }
            for (_, vals) in enabled_cur {
                for v in vals {
                    check_value_encodable(v, depth + 1, true)?;
                }
            }
        }
        SetPredWireView::PartialInit(slots) => {
            for slot in slots.iter().flatten() {
                check_value_encodable(slot, depth + 1, true)?;
            }
        }
    }
    Ok(())
}

fn check_wire_locals_encodable(
    locals: &[(LocalId, SetPredWireBinding)],
    depth: usize,
) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    for (_, binding) in locals {
        if let SetPredWireBinding::Val(v) = binding {
            check_value_encodable(v, depth + 1, true)?;
        } else if let SetPredWireBinding::Call(c) = binding {
            match c {
                SetPredWireCallable::OpRef(_) => {}
                SetPredWireCallable::Lambda { captured, .. }
                | SetPredWireCallable::LocalOp { captured, .. } => {
                    check_wire_locals_encodable(captured, depth + 1)?;
                }
            }
        } else if let SetPredWireBinding::Lazy {
            captured, cached, ..
        } = binding
        {
            check_wire_locals_encodable(captured, depth + 1)?;
            if let Some(v) = cached {
                check_value_encodable(v, depth + 1, true)?;
            }
        }
    }
    Ok(())
}

fn check_lazy_func_encodable(repr: &LazyFuncWireRepr, depth: usize) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    match &repr.eval {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            check_value_encodable(domain, depth + 1, true)?;
            check_value_encodable(val, depth + 1, true)?;
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            check_value_encodable(domain, depth + 1, true)?;
            for (k, v) in entries {
                check_value_encodable(k, depth + 1, true)?;
                check_value_encodable(v, depth + 1, true)?;
            }
        }
        LazyFuncEvalWireRepr::Runtime {
            domain,
            view,
            captured_locals,
            ..
        } => {
            check_value_encodable(domain, depth + 1, true)?;
            check_wire_view_encodable(view, depth + 1)?;
            check_wire_locals_encodable(captured_locals, depth + 1)?;
        }
    }
    for (k, v) in &repr.overrides {
        check_value_encodable(k, depth + 1, true)?;
        check_value_encodable(v, depth + 1, true)?;
    }
    Ok(())
}

fn encode_lazy_func_repr(
    repr: &LazyFuncWireRepr,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    buf.push(TAG_LAZY_FUNC);
    match &repr.eval {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            buf.push(0);
            encode_value_into(domain, buf, depth + 1, intern, true)?;
            encode_value_into(val, buf, depth + 1, intern, true)?;
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            buf.push(1);
            encode_value_into(domain, buf, depth + 1, intern, true)?;
            write_len(entries.len(), buf)?;
            for (k, v) in entries {
                encode_value_into(k, buf, depth + 1, intern, true)?;
                encode_value_into(v, buf, depth + 1, intern, true)?;
            }
        }
        LazyFuncEvalWireRepr::Runtime {
            domain,
            self_local,
            binders,
            body,
            view,
            in_prime,
            captured_locals,
            solver_let_seqs,
            atom_perm,
        } => {
            buf.push(2);
            encode_value_into(domain, buf, depth + 1, intern, true)?;
            match self_local {
                None => buf.push(0),
                Some(id) => {
                    buf.push(1);
                    buf.extend_from_slice(&id.0.to_le_bytes());
                }
            }
            write_len(binders.len(), buf)?;
            for b in binders {
                encode_bytes_slice(&b.to_bytes(), buf)?;
            }
            encode_bytes_slice(&body.to_bytes(), buf)?;
            buf.push(u8::from(*in_prime));
            encode_wire_view(view, buf, depth, intern)?;
            encode_wire_locals(captured_locals, buf, depth + 1, intern)?;
            write_len(solver_let_seqs.len(), buf)?;
            for &seq in solver_let_seqs {
                buf.extend_from_slice(&seq.to_le_bytes());
            }
            encode_atom_perm(atom_perm, buf, intern)?;
        }
    }
    write_len(repr.overrides.len(), buf)?;
    for (k, v) in &repr.overrides {
        encode_value_into(k, buf, depth + 1, intern, true)?;
        encode_value_into(v, buf, depth + 1, intern, true)?;
    }
    Ok(())
}

fn encode_opt_value(
    val: Option<&Value>,
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    match val {
        None => buf.push(0),
        Some(v) => {
            buf.push(1);
            encode_value_into(v, buf, depth + 1, intern, true)?;
        }
    }
    Ok(())
}

fn encode_wire_locals(
    locals: &[(LocalId, SetPredWireBinding)],
    buf: &mut Vec<u8>,
    depth: usize,
    intern: Option<(&InternTable, u16, u16)>,
) -> EvalResult<()> {
    if depth > MAX_CODEC_DEPTH {
        return Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "Value nesting exceeds codec depth limit".to_owned(),
            },
            Span::default(),
        ));
    }
    write_len(locals.len(), buf)?;
    for (id, binding) in locals {
        buf.extend_from_slice(&id.0.to_le_bytes());
        match binding {
            SetPredWireBinding::Val(v) => {
                buf.push(0);
                encode_value_into(v, buf, depth + 1, intern, true)?;
            }
            SetPredWireBinding::Call(c) => {
                buf.push(1);
                match c {
                    SetPredWireCallable::OpRef(op) => {
                        buf.push(0);
                        buf.extend_from_slice(&op.0.to_le_bytes());
                    }
                    SetPredWireCallable::Lambda {
                        params,
                        body,
                        captured,
                    } => {
                        buf.push(1);
                        write_len(params.len(), buf)?;
                        for p in params {
                            buf.extend_from_slice(&p.0.to_le_bytes());
                        }
                        encode_bytes_slice(&body.to_bytes(), buf)?;
                        encode_wire_locals(captured, buf, depth + 1, intern)?;
                    }
                    SetPredWireCallable::LocalOp {
                        def,
                        siblings,
                        captured,
                    } => {
                        buf.push(2);
                        encode_bytes_slice(&def.to_bytes(), buf)?;
                        write_len(siblings.len(), buf)?;
                        for sib in siblings {
                            encode_bytes_slice(&sib.to_bytes(), buf)?;
                        }
                        encode_wire_locals(captured, buf, depth + 1, intern)?;
                    }
                }
            }
            SetPredWireBinding::Lazy {
                expr,
                captured,
                siblings,
                in_prime,
                memoize,
                enabled_scope_id,
                cached,
            } => {
                buf.push(2);
                encode_bytes_slice(&expr.to_bytes(), buf)?;
                encode_wire_locals(captured, buf, depth + 1, intern)?;
                write_len(siblings.len(), buf)?;
                for sib in siblings {
                    encode_bytes_slice(&sib.to_bytes(), buf)?;
                }
                buf.push(u8::from(*in_prime));
                buf.push(u8::from(*memoize));
                match enabled_scope_id {
                    None => buf.push(0),
                    Some(sid) => {
                        buf.push(1);
                        buf.extend_from_slice(&sid.to_le_bytes());
                    }
                }
                encode_opt_value(cached.as_ref(), buf, depth + 1, intern)?;
            }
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
    decode_state_impl(bytes, None, None)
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
    decode_state_impl(bytes, Some(intern), None)
}

/// Decodes a [`State`] previously produced by [`encode_state_with_ctx`], rebuilding
/// any unenumerable [`LazySet`] and [`LazySet::SetPred`] values.
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, or lacks an eval context.
pub fn decode_state_with_ctx(bytes: &[u8], ctx: &CodecEvalCtx<'_>) -> Result<State, CodecError> {
    decode_state_impl(bytes, Some(ctx.intern), Some(ctx))
}

fn decode_state_impl(
    bytes: &[u8],
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<State, CodecError> {
    let mut cursor = Cursor::new(bytes);
    let count = cursor.read_checked_count(2)?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let (val, _) = decode_value_from(&mut cursor, 0, intern, codec_ctx)?;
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
    decode_value_impl(bytes, None, None)
}

/// Decodes a single [`Value`] previously produced by [`encode_value_with_intern`],
/// interning any dynamic strings into `intern`.
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, contains
/// invalid UTF-8, or has trailing bytes.
pub fn decode_value_with_intern(bytes: &[u8], intern: &InternTable) -> Result<Value, CodecError> {
    decode_value_impl(bytes, Some(intern), None)
}

/// Decodes a single [`Value`] previously produced by [`encode_value_with_ctx`],
/// rebuilding any unenumerable [`LazySet`] and [`LazySet::SetPred`] values.
///
/// # Errors
///
/// Returns [`CodecError`] if the byte slice is truncated, malformed, or lacks an eval context.
pub fn decode_value_with_ctx(bytes: &[u8], ctx: &CodecEvalCtx<'_>) -> Result<Value, CodecError> {
    decode_value_impl(bytes, Some(ctx.intern), Some(ctx))
}

fn decode_value_impl(
    bytes: &[u8],
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<Value, CodecError> {
    let mut cursor = Cursor::new(bytes);
    let (value, _) = decode_value_from(&mut cursor, 0, intern, codec_ctx)?;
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

fn decode_utf16_units(
    cursor: &mut Cursor<'_>,
    intern: Option<&InternTable>,
    tag: u8,
) -> Result<Vec<u16>, CodecError> {
    if intern.is_none() {
        return Err(CodecError::InvalidTag(tag));
    }
    let len = cursor.read_checked_count(2)?;
    let mut units = Vec::with_capacity(len);
    for _ in 0..len {
        units.push(cursor.read_u16()?);
    }
    Ok(units)
}

fn decode_utf8_record(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Value, bool), CodecError> {
    let Some(tbl) = intern else {
        return Err(CodecError::InvalidTag(TAG_RECORD_UTF8));
    };
    let len = cursor.read_checked_count(4)?;
    let mut fields = Vec::with_capacity(len);
    for _ in 0..len {
        let key_str = decode_utf8_str_text(cursor, intern, TAG_RECORD_UTF8)?;
        let field = tbl.intern_str(key_str);
        let (val, _) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
        fields.push((field, val));
    }
    fields.sort_by_key(|(k, _)| *k);
    Ok((Value::Record(Arc::from(fields)), true))
}

fn decode_utf16_record(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Value, bool), CodecError> {
    let Some(tbl) = intern else {
        return Err(CodecError::InvalidTag(TAG_RECORD_UTF16));
    };
    let len = cursor.read_checked_count(4)?;
    let mut fields = Vec::with_capacity(len);
    for _ in 0..len {
        let units = decode_utf16_units(cursor, intern, TAG_RECORD_UTF16)?;
        let field = tbl.intern_utf16_raw(&units);
        let (val, _) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
        fields.push((field, val));
    }
    fields.sort_by_key(|(k, _)| *k);
    Ok((Value::Record(Arc::from(fields)), true))
}

#[inline(never)]
fn decode_utf8_atom_set(
    cursor: &mut Cursor<'_>,
    intern: Option<&InternTable>,
) -> Result<(Value, bool), CodecError> {
    let Some(tbl) = intern else {
        return Err(CodecError::InvalidTag(TAG_ATOM_SET_UTF8));
    };
    let len = cursor.read_checked_count(4)?;
    let mut items = Vec::with_capacity(len);
    for _ in 0..len {
        let name = decode_utf8_str_text(cursor, intern, TAG_ATOM_SET_UTF8)?;
        items.push(Value::Atom(tbl.intern_atom(name)));
    }
    let set_val =
        Value::make_set(items, Span::default()).map_err(|_| CodecError::LengthOverflow)?;
    Ok((set_val, true))
}

#[inline(never)]
fn decode_utf8_atom_func(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Value, bool), CodecError> {
    let Some(tbl) = intern else {
        return Err(CodecError::InvalidTag(TAG_ATOM_FUNC_UTF8));
    };
    let len = cursor.read_checked_count(4)?;
    let mut entries = Vec::with_capacity(len);
    for _ in 0..len {
        let name = decode_utf8_str_text(cursor, intern, TAG_ATOM_FUNC_UTF8)?;
        let atom = tbl.intern_atom(name);
        let (val, _) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
        entries.push((atom, val));
    }
    entries.sort_by_key(|(k, _)| *k);
    entries.dedup_by_key(|(k, _)| *k);
    Ok((Value::AtomFunc(Arc::from(entries)), true))
}

#[allow(clippy::too_many_lines)]
fn decode_value_from(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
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
        TAG_REAL => {
            let num = cursor.read_i64()?;
            let den = cursor.read_i64()?;
            let val = Value::make_rational(i128::from(num), i128::from(den), Span::default())
                .map_err(|_| CodecError::InvalidRational(num, den))?;
            Ok((val, false))
        }
        TAG_INFINITY => match cursor.read_u8()? {
            0 => Ok((Value::Infinity(false), false)),
            1 => Ok((Value::Infinity(true), false)),
            other => Err(CodecError::InvalidBool(other)),
        },
        TAG_STR => Ok((Value::Str(StrId(cursor.read_u16()?)), false)),
        TAG_STR_UTF8 => {
            let text = decode_utf8_str_text(cursor, intern, TAG_STR_UTF8)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_STR_UTF8))?;
            Ok((Value::Str(tbl.intern_str(text)), true))
        }
        TAG_STR_UTF16 => {
            let units = decode_utf16_units(cursor, intern, TAG_STR_UTF16)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_STR_UTF16))?;
            Ok((Value::Str(tbl.intern_utf16_raw(&units)), true))
        }
        TAG_ATOM => Ok((Value::Atom(AtomId(cursor.read_u16()?)), false)),
        TAG_ATOM_UTF8 => {
            let name = decode_utf8_str_text(cursor, intern, TAG_ATOM_UTF8)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_ATOM_UTF8))?;
            Ok((Value::Atom(tbl.intern_atom(name)), true))
        }
        TAG_ATOM_SET => Ok((Value::AtomSet(cursor.read_u64()?), false)),
        TAG_ATOM_SET_UTF8 => decode_utf8_atom_set(cursor, intern),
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
                let (v, dyn_str) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= dyn_str;
                items.push(v);
            }
            if any_dyn {
                let set_val = Value::make_set(items, Span::default())
                    .map_err(|_| CodecError::LengthOverflow)?;
                return Ok((set_val, true));
            }
            Ok((Value::Set(Arc::from(items)), false))
        }
        TAG_SEQ => {
            let len = cursor.read_checked_count(2)?;
            let mut items = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (v, dyn_str) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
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
                let (val, dyn_str) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= dyn_str;
                fields.push((field, val));
            }
            Ok((Value::Record(Arc::from(fields)), any_dyn))
        }
        TAG_RECORD_UTF8 => decode_utf8_record(cursor, depth, intern, codec_ctx),
        TAG_RECORD_UTF16 => decode_utf16_record(cursor, depth, intern, codec_ctx),
        TAG_ATOM_FUNC => {
            let len = cursor.read_checked_count(4)?;
            let mut entries = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let atom = AtomId(cursor.read_u16()?);
                let (val, dyn_str) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= dyn_str;
                entries.push((atom, val));
            }
            Ok((Value::AtomFunc(Arc::from(entries)), any_dyn))
        }
        TAG_ATOM_FUNC_UTF8 => decode_utf8_atom_func(cursor, depth, intern, codec_ctx),
        TAG_FUNC => {
            let len = cursor.read_checked_count(4)?;
            let mut entries = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (key, k_dyn) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                let (val, v_dyn) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= k_dyn | v_dyn;
                entries.push((key, val));
            }
            if any_dyn {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                entries.dedup_by(|a, b| a.0 == b.0);
            }
            Ok((Value::Func(Arc::from(entries)), any_dyn))
        }
        tag @ TAG_LAZY_BUILTIN..=TAG_LAZY_UNNORM => {
            decode_lazy_tag_from(tag, cursor, depth, intern, codec_ctx)
        }
        TAG_LAZY_FUNC => decode_lazy_func_value(cursor, depth, intern, codec_ctx),
        other => Err(CodecError::InvalidTag(other)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_lines)]
fn decode_lazy_tag_from(
    tag: u8,
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Value, bool), CodecError> {
    match tag {
        TAG_LAZY_BUILTIN => {
            let bs = match cursor.read_u8()? {
                0 => BuiltinSet::Nat,
                1 => BuiltinSet::Int,
                2 => BuiltinSet::Str,
                3 => BuiltinSet::Real,
                4 => BuiltinSet::Any,
                other => return Err(CodecError::InvalidTag(other)),
            };
            Ok((Value::LazySet(Arc::new(LazySet::Builtin(bs))), false))
        }
        TAG_LAZY_FUNC_SET => {
            let (domain, da) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            let (codomain, ca) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            Ok((
                Value::LazySet(Arc::new(LazySet::FuncSet { domain, codomain })),
                da | ca,
            ))
        }
        TAG_LAZY_RECORD_SET => {
            let len = cursor.read_checked_count(4)?;
            let mut fields = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (k, kd) = decode_str_id_field(cursor, intern)?;
                let (v, vd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= kd | vd;
                fields.push((k, v));
            }
            fields.sort_by_key(|(k, _)| *k);
            Ok((
                Value::LazySet(Arc::new(LazySet::RecordSet(Arc::from(fields)))),
                any_dyn,
            ))
        }
        TAG_LAZY_SUBSET => {
            let (base, any_dyn) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            Ok((Value::LazySet(Arc::new(LazySet::Subset(base))), any_dyn))
        }
        TAG_LAZY_SEQ => {
            let (base, any_dyn) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            Ok((Value::LazySet(Arc::new(LazySet::Seq(base))), any_dyn))
        }
        TAG_LAZY_UNION => {
            let len = cursor.read_checked_count(2)?;
            let mut parts = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (p, pd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= pd;
                parts.push(p);
            }
            Ok((
                Value::LazySet(Arc::new(LazySet::Union(Arc::from(parts)))),
                any_dyn,
            ))
        }
        TAG_LAZY_INTERSECT => {
            let len = cursor.read_checked_count(2)?;
            let mut parts = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (p, pd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= pd;
                parts.push(p);
            }
            Ok((
                Value::LazySet(Arc::new(LazySet::Intersect(Arc::from(parts)))),
                any_dyn,
            ))
        }
        TAG_LAZY_DIFF => {
            let (lhs, ld) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            let (rhs, rd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            Ok((Value::LazySet(Arc::new(LazySet::Diff(lhs, rhs))), ld | rd))
        }
        TAG_LAZY_CROSS => {
            let len = cursor.read_checked_count(2)?;
            let mut parts = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (p, pd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= pd;
                parts.push(p);
            }
            Ok((
                Value::LazySet(Arc::new(LazySet::Cross(Arc::from(parts)))),
                any_dyn,
            ))
        }
        TAG_LAZY_SET_PRED => {
            let (base, bd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            let (repr, rd) = decode_set_pred_repr(cursor, depth + 1, intern, codec_ctx)?;
            let Some(ctx) = codec_ctx else {
                return Err(CodecError::MissingEvalContext);
            };
            let (Some(spec), Some(eval_ctx)) = (ctx.spec, ctx.eval_ctx) else {
                return Err(CodecError::MissingEvalContext);
            };
            let pred = build_runtime_set_pred_from_wire_with_base(
                Arc::clone(spec),
                Arc::clone(eval_ctx),
                &base,
                repr,
            );
            Ok((
                Value::LazySet(Arc::new(LazySet::SetPred { base, pred })),
                bd | rd,
            ))
        }
        TAG_LAZY_UNNORM => {
            let len = cursor.read_checked_count(2)?;
            let mut items = Vec::with_capacity(len);
            let mut any_dyn = false;
            for _ in 0..len {
                let (p, pd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= pd;
                items.push(p);
            }
            Ok((Value::LazySet(Arc::new(LazySet::unnorm(items))), any_dyn))
        }
        TAG_LAZY_FUNC => decode_lazy_func_value(cursor, depth, intern, codec_ctx),
        other => Err(CodecError::InvalidTag(other)),
    }
}

fn decode_str_id_field(
    cursor: &mut Cursor<'_>,
    intern: Option<&InternTable>,
) -> Result<(StrId, bool), CodecError> {
    match cursor.read_u8()? {
        0 => Ok((StrId(cursor.read_u16()?), false)),
        1 => {
            let text = decode_utf8_str_text(cursor, intern, TAG_LAZY_RECORD_SET)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_LAZY_RECORD_SET))?;
            Ok((tbl.intern_str(text), true))
        }
        2 => {
            let units = decode_utf16_units(cursor, intern, TAG_LAZY_RECORD_SET)?;
            let tbl = intern.ok_or(CodecError::InvalidTag(TAG_LAZY_RECORD_SET))?;
            Ok((tbl.intern_utf16_raw(&units), true))
        }
        other => Err(CodecError::InvalidTag(other)),
    }
}

fn decode_bytes_slice<'a>(cursor: &mut Cursor<'a>) -> Result<&'a [u8], CodecError> {
    let len = cursor.read_checked_count(1)?;
    cursor.take_slice(len)
}

fn decode_opt_value(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Option<Value>, bool), CodecError> {
    match cursor.read_u8()? {
        0 => Ok((None, false)),
        1 => {
            let (v, d) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            Ok((Some(v), d))
        }
        other => Err(CodecError::InvalidBool(other)),
    }
}

fn decode_wire_view(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(SetPredWireView, bool), CodecError> {
    let mut any_dyn = false;
    let view = match cursor.read_u8()? {
        0 => {
            let cur_len = cursor.read_checked_count(1)?;
            let mut cur = Vec::with_capacity(cur_len);
            for _ in 0..cur_len {
                let (ov, d) = decode_opt_value(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= d;
                cur.push(ov);
            }
            let next = match cursor.read_u8()? {
                0 => None,
                1 => {
                    let n_len = cursor.read_checked_count(1)?;
                    let mut slots = Vec::with_capacity(n_len);
                    for _ in 0..n_len {
                        let (ov, d) = decode_opt_value(cursor, depth + 1, intern, codec_ctx)?;
                        any_dyn |= d;
                        slots.push(ov);
                    }
                    Some(slots.into_boxed_slice())
                }
                other => return Err(CodecError::InvalidBool(other)),
            };
            let enabled_next = match cursor.read_u8()? {
                0 => None,
                1 => {
                    let sid = cursor.read_u32()?;
                    let e_len = cursor.read_checked_count(1)?;
                    let mut slots = Vec::with_capacity(e_len);
                    for _ in 0..e_len {
                        let (ov, d) = decode_opt_value(cursor, depth + 1, intern, codec_ctx)?;
                        any_dyn |= d;
                        slots.push(ov);
                    }
                    Some((sid, slots.into_boxed_slice()))
                }
                other => return Err(CodecError::InvalidBool(other)),
            };
            let ec_len = cursor.read_checked_count(4)?;
            let mut enabled_cur = Vec::with_capacity(ec_len);
            for _ in 0..ec_len {
                let sid = cursor.read_u32()?;
                let v_len = cursor.read_checked_count(1)?;
                let mut vals = Vec::with_capacity(v_len);
                for _ in 0..v_len {
                    let (v, d) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                    any_dyn |= d;
                    vals.push(v);
                }
                enabled_cur.push((sid, vals.into_boxed_slice()));
            }
            SetPredWireView::Complete {
                cur: cur.into_boxed_slice(),
                next,
                enabled_next,
                enabled_cur: enabled_cur.into_boxed_slice(),
            }
        }
        1 => {
            let p_len = cursor.read_checked_count(1)?;
            let mut slots = Vec::with_capacity(p_len);
            for _ in 0..p_len {
                let (ov, d) = decode_opt_value(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= d;
                slots.push(ov);
            }
            SetPredWireView::PartialInit(slots.into_boxed_slice())
        }
        other => return Err(CodecError::InvalidTag(other)),
    };
    Ok((view, any_dyn))
}

fn decode_lazy_func_value(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Value, bool), CodecError> {
    let mut any_dyn = false;
    let eval = match cursor.read_u8()? {
        0 => {
            let (domain, d1) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            let (val, d2) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            any_dyn |= d1 | d2;
            LazyFuncEvalWireRepr::Const { domain, val }
        }
        1 => {
            let (domain, d1) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            any_dyn |= d1;
            let len = cursor.read_checked_count(2)?;
            let mut entries = Vec::with_capacity(len);
            for _ in 0..len {
                let (k, kd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                let (v, vd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= kd | vd;
                entries.push((k, v));
            }
            LazyFuncEvalWireRepr::Lambda { domain, entries }
        }
        2 => {
            let (domain, d1) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
            any_dyn |= d1;
            let self_local = match cursor.read_u8()? {
                0 => None,
                1 => Some(LocalId(cursor.read_u16()?)),
                other => return Err(CodecError::InvalidBool(other)),
            };
            let b_len = cursor.read_checked_count(2)?;
            let mut binders = Vec::with_capacity(b_len);
            for _ in 0..b_len {
                binders.push(Binder::from_bytes(decode_bytes_slice(cursor)?));
            }
            let body = Box::new(HirExpr::from_bytes(decode_bytes_slice(cursor)?));
            let in_prime = match cursor.read_u8()? {
                0 => false,
                1 => true,
                other => return Err(CodecError::InvalidBool(other)),
            };
            let (view, vd) = decode_wire_view(cursor, depth, intern, codec_ctx)?;
            any_dyn |= vd;
            let (captured_locals, ld) = decode_wire_locals(cursor, depth + 1, intern, codec_ctx)?;
            any_dyn |= ld;
            let seq_len = cursor.read_checked_count(4)?;
            let mut solver_let_seqs = Vec::with_capacity(seq_len);
            for _ in 0..seq_len {
                solver_let_seqs.push(cursor.read_u32()?);
            }
            let (atom_perm, pd) = decode_atom_perm(cursor, intern)?;
            any_dyn |= pd;
            LazyFuncEvalWireRepr::Runtime {
                domain,
                self_local,
                binders,
                body,
                view,
                in_prime,
                captured_locals,
                solver_let_seqs,
                atom_perm,
            }
        }
        other => return Err(CodecError::InvalidTag(other)),
    };
    let ov_len = cursor.read_checked_count(2)?;
    let mut overrides = Vec::with_capacity(ov_len);
    for _ in 0..ov_len {
        let (k, kd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
        let (v, vd) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
        any_dyn |= kd | vd;
        overrides.push((k, v));
    }
    let val = match eval {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            Value::make_lazy_func_from_static_wire(domain, val, overrides)
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            let eval_dyn = Arc::new(eistla_ir::value::LambdaFuncEval::new(
                domain,
                Arc::from(entries),
            ));
            Value::LazyFunc(Arc::new(LazyFunc::with_overrides(eval_dyn, overrides)))
        }
        runtime_eval @ LazyFuncEvalWireRepr::Runtime { .. } => {
            let Some(ctx) = codec_ctx else {
                return Err(CodecError::MissingEvalContext);
            };
            let (Some(spec), Some(eval_ctx)) = (ctx.spec, ctx.eval_ctx) else {
                return Err(CodecError::MissingEvalContext);
            };
            let repr = LazyFuncWireRepr {
                eval: runtime_eval,
                overrides,
            };
            build_runtime_lazy_func_from_wire(Arc::clone(spec), Arc::clone(eval_ctx), repr)
        }
    };
    Ok((val, any_dyn))
}

fn decode_set_pred_repr(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(SetPredWireRepr, bool), CodecError> {
    let pat_bytes = decode_bytes_slice(cursor)?;
    let pattern = BinderPattern::from_bytes(pat_bytes);
    let pred_bytes = decode_bytes_slice(cursor)?;
    let pred = HirExpr::from_bytes(pred_bytes);
    let in_prime = match cursor.read_u8()? {
        0 => false,
        1 => true,
        other => return Err(CodecError::InvalidBool(other)),
    };
    let (view, mut any_dyn) = decode_wire_view(cursor, depth, intern, codec_ctx)?;
    let (captured_locals, ld) = decode_wire_locals(cursor, depth + 1, intern, codec_ctx)?;
    any_dyn |= ld;
    let seq_len = cursor.read_checked_count(4)?;
    let mut solver_let_seqs = Vec::with_capacity(seq_len);
    for _ in 0..seq_len {
        solver_let_seqs.push(cursor.read_u32()?);
    }
    let (atom_perm, pd) = decode_atom_perm(cursor, intern)?;
    any_dyn |= pd;
    Ok((
        SetPredWireRepr {
            pattern,
            pred,
            view,
            in_prime,
            captured_locals,
            solver_let_seqs,
            atom_perm,
        },
        any_dyn,
    ))
}

fn decode_wire_locals(
    cursor: &mut Cursor<'_>,
    depth: usize,
    intern: Option<&InternTable>,
    codec_ctx: Option<&CodecEvalCtx<'_>>,
) -> Result<(Vec<(LocalId, SetPredWireBinding)>, bool), CodecError> {
    if depth > MAX_CODEC_DEPTH {
        return Err(CodecError::DepthExceeded);
    }
    let len = cursor.read_checked_count(3)?;
    let mut out = Vec::with_capacity(len);
    let mut any_dyn = false;
    for _ in 0..len {
        let id = LocalId(cursor.read_u16()?);
        let binding = match cursor.read_u8()? {
            0 => {
                let (v, d) = decode_value_from(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= d;
                SetPredWireBinding::Val(v)
            }
            1 => {
                let call = match cursor.read_u8()? {
                    0 => SetPredWireCallable::OpRef(OpId(cursor.read_u16()?)),
                    1 => {
                        let p_len = cursor.read_checked_count(2)?;
                        let mut params = Vec::with_capacity(p_len);
                        for _ in 0..p_len {
                            params.push(LocalId(cursor.read_u16()?));
                        }
                        let body = HirExpr::from_bytes(decode_bytes_slice(cursor)?);
                        let (captured, cd) =
                            decode_wire_locals(cursor, depth + 1, intern, codec_ctx)?;
                        any_dyn |= cd;
                        SetPredWireCallable::Lambda {
                            params,
                            body,
                            captured,
                        }
                    }
                    2 => {
                        let def = LocalOpDef::from_bytes(decode_bytes_slice(cursor)?);
                        let s_len = cursor.read_checked_count(4)?;
                        let mut siblings = Vec::with_capacity(s_len);
                        for _ in 0..s_len {
                            siblings.push(LocalOpDef::from_bytes(decode_bytes_slice(cursor)?));
                        }
                        let (captured, cd) =
                            decode_wire_locals(cursor, depth + 1, intern, codec_ctx)?;
                        any_dyn |= cd;
                        SetPredWireCallable::LocalOp {
                            def,
                            siblings,
                            captured,
                        }
                    }
                    other => return Err(CodecError::InvalidTag(other)),
                };
                SetPredWireBinding::Call(call)
            }
            2 => {
                let expr = HirExpr::from_bytes(decode_bytes_slice(cursor)?);
                let (captured, cd) = decode_wire_locals(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= cd;
                let s_len = cursor.read_checked_count(4)?;
                let mut siblings = Vec::with_capacity(s_len);
                for _ in 0..s_len {
                    siblings.push(LocalOpDef::from_bytes(decode_bytes_slice(cursor)?));
                }
                let in_prime = match cursor.read_u8()? {
                    0 => false,
                    1 => true,
                    other => return Err(CodecError::InvalidBool(other)),
                };
                let memoize = match cursor.read_u8()? {
                    0 => false,
                    1 => true,
                    other => return Err(CodecError::InvalidBool(other)),
                };
                let enabled_scope_id = match cursor.read_u8()? {
                    0 => None,
                    1 => Some(cursor.read_u32()?),
                    other => return Err(CodecError::InvalidBool(other)),
                };
                let (cached, chd) = decode_opt_value(cursor, depth + 1, intern, codec_ctx)?;
                any_dyn |= chd;
                SetPredWireBinding::Lazy {
                    expr,
                    captured,
                    siblings,
                    in_prime,
                    memoize,
                    enabled_scope_id,
                    cached,
                }
            }
            other => return Err(CodecError::InvalidTag(other)),
        };
        out.push((id, binding));
    }
    Ok((out, any_dyn))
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
    use eistla_runtime::build_runtime_set_pred_from_wire;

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

    #[test]
    fn m1_2_codec_handles_finite_lazy_func_and_rejects_infinite() {
        use eistla_ir::{LazyFunc, LazyFuncEval};

        #[derive(Debug)]
        struct ConstLazyFunc(Value);
        impl LazyFuncEval for ConstLazyFunc {
            fn domain(&self) -> &Value {
                &self.0
            }
            fn eval_at(&self, key: &Value, _span: Span) -> EvalResult<Value> {
                let Value::Int(n) = *key else {
                    unreachable!();
                };
                Ok(Value::Int(n * 10))
            }
            fn identity_tag(&self) -> usize {
                std::ptr::from_ref(self) as usize
            }
        }

        let finite_lf = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFunc(
            Value::IntRange(1, 2),
        )))));
        let st = State(Box::new([finite_lf]));
        let bytes = encode_state(&st).unwrap();
        let dec = decode_state(&bytes).unwrap();
        assert_eq!(
            dec.0[0],
            Value::Seq(Arc::from([Value::Int(10), Value::Int(20)]))
        );

        let inf_lf = Value::LazyFunc(Arc::new(LazyFunc::new(Arc::new(ConstLazyFunc(
            Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat))),
        )))));
        let st_inf = State(Box::new([inf_lf]));
        assert!(matches!(
            encode_state(&st_inf),
            Err(e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));
    }

    #[test]
    fn m2_1_codec_round_trips_real_and_infinity() {
        let vals = State(Box::new([
            Value::Real(-3, 2),
            Value::Infinity(false),
            Value::Infinity(true),
            Value::Set(Arc::from([
                Value::Int(1),
                Value::Real(5, 4),
                Value::Infinity(false),
            ])),
            Value::Seq(Arc::from([Value::Real(7, 3), Value::Infinity(true)])),
        ]));
        check_state_encodable(&vals).expect("reals and infinity must be encodable");
        let bytes = encode_state(&vals).unwrap();
        let dec = decode_state(&bytes).unwrap();
        assert_eq!(dec, vals);

        // Zero denominator in serialized TAG_REAL yields InvalidRational.
        let bad = vec![TAG_REAL, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(decode_value(&bad), Err(CodecError::InvalidRational(1, 0)));
        // Invalid infinity sign byte yields InvalidBool.
        assert_eq!(
            decode_value(&[TAG_INFINITY, 2]),
            Err(CodecError::InvalidBool(2))
        );
    }

    #[test]
    fn m2_2_2_dynamic_atom_utf8_codec_round_trip() {
        let intern_a = InternTable::new();
        let _static_a = intern_a.intern_atom("StaticM");
        let static_atom_count = u16::try_from(intern_a.atom_count()).unwrap();
        let dyn_b = intern_a.intern_atom("DynB");
        let dyn_c = intern_a.intern_atom("DynC");

        let st = State(Box::new([
            Value::Atom(dyn_b),
            Value::make_set(
                vec![Value::Atom(dyn_b), Value::Atom(dyn_c)],
                Span::default(),
            )
            .unwrap(),
            Value::AtomFunc(Arc::from([
                (dyn_c, Value::Int(11)),
                (dyn_b, Value::Int(22)),
            ])),
        ]));
        let bytes = encode_state_with_intern_vocab(&st, &intern_a, u16::MAX, static_atom_count)
            .expect("dynamic atoms encode");
        assert!(bytes.contains(&TAG_ATOM_UTF8));
        assert!(bytes.contains(&TAG_ATOM_SET_UTF8));
        assert!(bytes.contains(&TAG_ATOM_FUNC_UTF8));

        // Decode on a second node whose dynamic atom IDs were interned in the opposite order.
        let intern_b = InternTable::new();
        let _static_b = intern_b.intern_atom("StaticM");
        let b_dyn_c = intern_b.intern_atom("DynC");
        let b_dyn_b = intern_b.intern_atom("DynB");

        let decoded = decode_state_with_intern(&bytes, &intern_b).expect("decode dynamic atoms");
        assert_eq!(decoded.0[0], Value::Atom(b_dyn_b));
        assert_eq!(
            decoded.0[1],
            Value::make_set(
                vec![Value::Atom(b_dyn_b), Value::Atom(b_dyn_c)],
                Span::default()
            )
            .unwrap()
        );
        assert_eq!(
            decoded.0[2],
            Value::make_func(
                vec![
                    (Value::Atom(b_dyn_b), Value::Int(22)),
                    (Value::Atom(b_dyn_c), Value::Int(11)),
                ],
                Span::default()
            )
            .unwrap()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m4_2_codec_round_trips_lazy_set_and_set_pred_with_ctx() {
        use eistla_ir::{BinOp, CfgFile, ConstId, ExternId, Perm};

        struct DummyEvalContext {
            intern: InternTable,
            cfg: CfgFile,
        }

        impl EvalContext for DummyEvalContext {
            fn intern(&self) -> &InternTable {
                &self.intern
            }
            fn cfg(&self) -> &CfgFile {
                &self.cfg
            }
            fn resolve_op(&self, op: OpId) -> OpId {
                op
            }
            fn const_value(&self, _cid: ConstId) -> Option<&Value> {
                None
            }
            fn extern_value(&self, _eid: ExternId) -> Option<&Value> {
                None
            }
            fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
                None
            }
            fn symmetry_perms(&self) -> &[Perm] {
                &[]
            }
            fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
                state.fingerprint128()
            }
            fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value> {
                items.first().cloned().ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "empty".to_owned(),
                        },
                        span,
                    )
                })
            }
        }

        let spec = Arc::new(CompiledSpec {
            root_module: "Dummy".to_owned(),
            module_names: vec!["Dummy".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![Vec::new()],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let eval_ctx: Arc<dyn EvalContext> = Arc::new(DummyEvalContext {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        });
        let sp = Span::default();
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let repr = SetPredWireRepr {
            pattern: BinderPattern::Single(LocalId(0)),
            pred: HirExpr::BinOp {
                op: BinOp::Gt,
                lhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span: sp,
                }),
                rhs: Box::new(HirExpr::Int(3)),
                span: sp,
            },
            in_prime: false,
            view: SetPredWireView::Complete {
                cur: Box::new([]),
                next: None,
                enabled_next: None,
                enabled_cur: Box::new([]),
            },
            captured_locals: Vec::new(),
            solver_let_seqs: Vec::new(),
            atom_perm: Vec::new(),
        };
        let pred = build_runtime_set_pred_from_wire(Arc::clone(&spec), Arc::clone(&eval_ctx), repr);
        let set_pred = Value::LazySet(Arc::new(LazySet::SetPred {
            base: nat.clone(),
            pred,
        }));
        let cross = Value::LazySet(Arc::new(LazySet::Cross(Arc::from([
            nat,
            Value::IntRange(1, 2),
        ]))));
        let container = Value::Seq(Arc::from([set_pred.clone(), cross]));

        // Plain `encode_value` still rejects unenumerable infinite sets.
        assert!(matches!(
            encode_value(&set_pred),
            Err(e) if matches!(e.kind, EvalErrorKind::InfiniteSet { .. })
        ));

        let intern = InternTable::new();
        let codec_ctx = CodecEvalCtx {
            intern: &intern,
            static_str_count: 0,
            static_atom_count: 0,
            spec: Some(&spec),
            eval_ctx: Some(&eval_ctx),
        };
        let bytes = encode_value_with_ctx(&container, &codec_ctx).expect("encode with ctx");

        // Decoding without an eval context fails cleanly with MissingEvalContext.
        assert_eq!(decode_value(&bytes), Err(CodecError::MissingEvalContext));

        let decoded = decode_value_with_ctx(&bytes, &codec_ctx).expect("decode with ctx");
        let Value::Seq(items) = decoded else {
            panic!("expected Seq, got {decoded:?}");
        };
        assert_eq!(items.len(), 2);
        assert!(items[0].contains(&Value::Int(5), sp).unwrap());
        assert!(!items[0].contains(&Value::Int(2), sp).unwrap());
        assert!(
            items[1]
                .contains(&Value::Seq(Arc::from([Value::Int(7), Value::Int(2)])), sp)
                .unwrap()
        );
        assert!(
            !items[1]
                .contains(&Value::Seq(Arc::from([Value::Int(-1), Value::Int(2)])), sp)
                .unwrap()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter11_lazy_unnorm_roundtrip_in_value_state_and_set_pred() {
        use eistla_ir::{BinOp, CfgFile, ConstId, ExternId, Perm, VarDecl, VarId};

        struct DummyEvalContext {
            intern: InternTable,
            cfg: CfgFile,
        }

        impl EvalContext for DummyEvalContext {
            fn intern(&self) -> &InternTable {
                &self.intern
            }
            fn cfg(&self) -> &CfgFile {
                &self.cfg
            }
            fn resolve_op(&self, op: OpId) -> OpId {
                op
            }
            fn const_value(&self, _cid: ConstId) -> Option<&Value> {
                None
            }
            fn extern_value(&self, _eid: ExternId) -> Option<&Value> {
                None
            }
            fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
                None
            }
            fn symmetry_perms(&self) -> &[Perm] {
                &[]
            }
            fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
                state.fingerprint128()
            }
            fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value> {
                items.first().cloned().ok_or_else(|| {
                    EvalError::new(
                        EvalErrorKind::EvalFailure {
                            message: "empty".to_owned(),
                        },
                        span,
                    )
                })
            }
        }

        let sp = Span::default();
        let intern = InternTable::new();
        let _guard = eistla_ir::intern::InternTableGuard::push(&intern);
        let sa = intern.intern_str("a");

        // 1. Structural Value round-trip of unnormalizable LazySet::Unnorm (TAG_LAZY_UNNORM = 0x21).
        let unnorm = Value::LazySet(Arc::new(LazySet::unnorm(vec![
            Value::Str(sa),
            Value::Int(1),
        ])));
        let compiled = Arc::new(CompiledSpec {
            root_module: "Dummy".to_owned(),
            module_names: vec!["Dummy".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![Vec::new()],
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let eval_ctx: Arc<dyn EvalContext> = Arc::new(DummyEvalContext {
            intern: intern.clone(),
            cfg: CfgFile::default(),
        });
        let codec_ctx = CodecEvalCtx {
            intern: &intern,
            static_str_count: 1,
            static_atom_count: 0,
            spec: Some(&compiled),
            eval_ctx: Some(&eval_ctx),
        };
        let bytes = encode_value_with_ctx(&unnorm, &codec_ctx).expect("encode unnorm");
        assert_eq!(bytes[0], TAG_LAZY_UNNORM);
        let decoded = decode_value_with_ctx(&bytes, &codec_ctx).expect("decode unnorm");
        assert!(decoded.contains(&Value::Str(sa), sp).unwrap());
        assert!(decoded.contains(&Value::Int(1), sp).unwrap());
        assert!(!decoded.contains(&Value::Int(2), sp).unwrap());

        // 2. State & SetPred capturing LazySet::Unnorm round-trip with CodecEvalCtx.
        let nat = Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat)));
        let repr = SetPredWireRepr {
            pattern: BinderPattern::Single(LocalId(0)),
            pred: HirExpr::BinOp {
                op: BinOp::In,
                lhs: Box::new(HirExpr::Str(sa)),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(1),
                    span: sp,
                }),
                span: sp,
            },
            in_prime: false,
            view: SetPredWireView::Complete {
                cur: Box::new([Some(unnorm.clone())]),
                next: None,
                enabled_next: None,
                enabled_cur: Box::new([]),
            },
            captured_locals: vec![(LocalId(1), SetPredWireBinding::Val(unnorm))],
            solver_let_seqs: Vec::new(),
            atom_perm: Vec::new(),
        };
        let pred =
            build_runtime_set_pred_from_wire(Arc::clone(&compiled), Arc::clone(&eval_ctx), repr);
        let set_pred = Value::LazySet(Arc::new(LazySet::SetPred { base: nat, pred }));
        let state = State(Box::new([set_pred]));
        let sbytes = encode_state_with_ctx(&state, &codec_ctx).expect("encode state with unnorm");
        let decoded_state =
            decode_state_with_ctx(&sbytes, &codec_ctx).expect("decode state with unnorm");
        assert!(decoded_state.0[0].contains(&Value::Int(1), sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter13_utf16_surrogate_str_record_and_record_set_roundtrip() {
        use eistla_ir::{CfgFile, ConstId, ExternId, Perm};

        struct DummyEvalContext {
            intern: InternTable,
            cfg: CfgFile,
        }
        impl EvalContext for DummyEvalContext {
            fn intern(&self) -> &InternTable {
                &self.intern
            }
            fn cfg(&self) -> &CfgFile {
                &self.cfg
            }
            fn resolve_op(&self, op: OpId) -> OpId {
                op
            }
            fn const_value(&self, _cid: ConstId) -> Option<&Value> {
                None
            }
            fn extern_value(&self, _eid: ExternId) -> Option<&Value> {
                None
            }
            fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
                None
            }
            fn symmetry_perms(&self) -> &[Perm] {
                &[]
            }
            fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
                state.fingerprint128()
            }
            fn random_element(&self, _items: &[Value], span: Span) -> EvalResult<Value> {
                Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "unused".to_owned(),
                    },
                    span,
                ))
            }
        }

        let sp = Span::default();
        let tbl_sender = InternTable::from_seeded(&["static_k"], &[]);
        let static_cnt = u16::try_from(tbl_sender.str_count()).unwrap();
        let s_static = tbl_sender.intern_str("static_k");
        let s_hi = tbl_sender.intern_utf16_raw(&[0xD83D]);
        let s_lo = tbl_sender.intern_utf16_raw(&[0xDE00]);
        assert_ne!(s_hi, s_lo);
        assert!(tbl_sender.has_unpaired_surrogate(s_hi));
        assert!(tbl_sender.has_unpaired_surrogate(s_lo));

        // Receiver interns the surrogates in reverse order after the same static seed.
        let tbl_recv = InternTable::from_seeded(&["static_k"], &[]);
        let r_static = tbl_recv.intern_str("static_k");
        let r_lo = tbl_recv.intern_utf16_raw(&[0xDE00]);
        let r_hi = tbl_recv.intern_utf16_raw(&[0xD83D]);
        assert_ne!(s_hi, r_hi);
        assert_ne!(s_lo, r_lo);

        let val_str_hi = Value::Str(s_hi);
        let val_str_lo = Value::Str(s_lo);
        let val_rec = Value::make_record(vec![
            (s_static, Value::Int(1)),
            (s_hi, Value::Str(s_lo)),
            (s_lo, Value::Int(2)),
        ]);
        let val_rec_set = Value::make_record_set(vec![
            (
                s_hi,
                Value::LazySet(Arc::new(LazySet::Builtin(BuiltinSet::Nat))),
            ),
            (s_static, Value::IntRange(1, 2)),
        ]);

        let spec = Arc::new(CompiledSpec {
            root_module: "Dummy".to_owned(),
            module_names: vec!["Dummy".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![Vec::new()],
            strings: vec!["static_k".to_owned()],
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let eval_ctx: Arc<dyn EvalContext> = Arc::new(DummyEvalContext {
            intern: tbl_recv.clone(),
            cfg: CfgFile::default(),
        });
        let codec_sender = CodecEvalCtx {
            intern: &tbl_sender,
            static_str_count: static_cnt,
            static_atom_count: 0,
            spec: Some(&spec),
            eval_ctx: Some(&eval_ctx),
        };
        let codec_recv = CodecEvalCtx {
            intern: &tbl_recv,
            static_str_count: static_cnt,
            static_atom_count: 0,
            spec: Some(&spec),
            eval_ctx: Some(&eval_ctx),
        };

        let state = State(Box::new([val_str_hi, val_str_lo, val_rec, val_rec_set]));
        let bytes = encode_state_with_ctx(&state, &codec_sender).expect("encode surrogates");
        assert!(bytes.contains(&TAG_STR_UTF16));
        assert!(bytes.contains(&TAG_RECORD_UTF16));

        // Decoding without intern fails cleanly.
        assert_eq!(
            decode_value(
                &encode_value_with_intern(&Value::Str(s_hi), &tbl_sender, static_cnt).unwrap()
            ),
            Err(CodecError::InvalidTag(TAG_STR_UTF16))
        );

        let decoded = decode_state_with_ctx(&bytes, &codec_recv).expect("decode surrogates");
        assert_eq!(decoded.0[0], Value::Str(r_hi));
        assert_eq!(decoded.0[1], Value::Str(r_lo));
        assert_ne!(decoded.0[0], decoded.0[1]);
        assert_eq!(tbl_recv.get_str_utf16(r_hi), vec![0xD83D]);
        assert_eq!(tbl_recv.get_str_utf16(r_lo), vec![0xDE00]);
        assert_eq!(decoded.0[2].field(r_hi, sp).unwrap(), Value::Str(r_lo));
        assert_eq!(decoded.0[2].field(r_lo, sp).unwrap(), Value::Int(2));
        assert_eq!(decoded.0[2].field(r_static, sp).unwrap(), Value::Int(1));

        let matching_rec =
            Value::make_record(vec![(r_hi, Value::Int(42)), (r_static, Value::Int(1))]);
        let wrong_rec = Value::make_record(vec![(r_lo, Value::Int(42)), (r_static, Value::Int(1))]);
        assert!(decoded.0[3].contains(&matching_rec, sp).unwrap());
        assert!(!decoded.0[3].contains(&wrong_rec, sp).unwrap());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17c_wire_roundtrip_preserves_lazy_func_fingerprint() {
        use eistla_ir::{Binder, BinderPattern, CfgFile, ConstId, ExternId, LocalId, Perm};
        use eistla_runtime::eval::build_runtime_lazy_func_from_wire;

        struct DummyEvalContext {
            intern: InternTable,
            cfg: CfgFile,
        }
        impl EvalContext for DummyEvalContext {
            fn intern(&self) -> &InternTable {
                &self.intern
            }
            fn cfg(&self) -> &CfgFile {
                &self.cfg
            }
            fn resolve_op(&self, op: OpId) -> OpId {
                op
            }
            fn const_value(&self, _cid: ConstId) -> Option<&Value> {
                None
            }
            fn extern_value(&self, _eid: ExternId) -> Option<&Value> {
                None
            }
            fn cached_const_op(&self, _op: OpId) -> Option<&Value> {
                None
            }
            fn symmetry_perms(&self) -> &[Perm] {
                &[]
            }
            fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
                state.fingerprint128()
            }
            fn random_element(&self, _items: &[Value], span: Span) -> EvalResult<Value> {
                Err(EvalError::new(
                    EvalErrorKind::EvalFailure {
                        message: "unused".to_owned(),
                    },
                    span,
                ))
            }
        }

        let sp = Span::default();
        let intern = InternTable::from_seeded(&["a", "b"], &["m1", "m2", "m3"]);
        let static_str_count = u16::try_from(intern.str_count()).unwrap();
        let static_atom_count = u16::try_from(intern.atom_count()).unwrap();
        let fa = intern.intern_str("a");
        let fb = intern.intern_str("b");
        let m1 = intern.intern_atom("m1");
        let m2 = intern.intern_atom("m2");
        let m3 = intern.intern_atom("m3");
        let s_atoms =
            Value::make_set(vec![Value::Atom(m1), Value::Atom(m2), Value::Atom(m3)], sp).unwrap();
        let big_range = Value::make_int_range(1, 5_000_000);
        let one_two = Value::make_int_range(1, 2);

        let spec = Arc::new(CompiledSpec {
            root_module: "Iter17cCodec".to_owned(),
            module_names: vec!["Iter17cCodec".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![Vec::new()],
            strings: vec!["a".to_owned(), "b".to_owned()],
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: vec!["m1".to_owned(), "m2".to_owned(), "m3".to_owned()],
            ops: Vec::new(),
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        });
        let eval_ctx: Arc<dyn EvalContext> = Arc::new(DummyEvalContext {
            intern: intern.clone(),
            cfg: CfgFile::default(),
        });
        let codec_ctx = CodecEvalCtx {
            intern: &intern,
            static_str_count,
            static_atom_count,
            spec: Some(&spec),
            eval_ctx: Some(&eval_ctx),
        };

        let dom_cross = Value::cross(
            vec![
                big_range.clone(),
                Value::cross(vec![s_atoms.clone(), one_two.clone()], sp).unwrap(),
            ],
            sp,
        )
        .unwrap();
        let dom_union = Value::cross(
            vec![
                big_range.clone(),
                Value::LazySet(Arc::new(LazySet::Union(Arc::from([
                    Value::cross(vec![s_atoms.clone(), Value::make_int_range(1, 1)], sp).unwrap(),
                    Value::cross(vec![s_atoms.clone(), Value::make_int_range(2, 2)], sp).unwrap(),
                ])))),
            ],
            sp,
        )
        .unwrap();
        let dom_rec = Value::cross(
            vec![
                big_range.clone(),
                Value::make_record_set(vec![(fa, s_atoms.clone()), (fb, one_two)]),
            ],
            sp,
        )
        .unwrap();
        let dom_setpred = Value::cross(
            vec![
                big_range,
                Value::LazySet(Arc::new(LazySet::SetPred {
                    base: s_atoms,
                    pred: eistla_runtime::eval::build_runtime_set_pred_from_wire(
                        Arc::clone(&spec),
                        Arc::clone(&eval_ctx),
                        SetPredWireRepr {
                            pattern: BinderPattern::Single(LocalId(0)),
                            pred: HirExpr::Bool(true),
                            view: SetPredWireView::PartialInit(Box::new([])),
                            in_prime: false,
                            captured_locals: Vec::new(),
                            solver_let_seqs: Vec::new(),
                            atom_perm: Vec::new(),
                        },
                    ),
                })),
            ],
            sp,
        )
        .unwrap();

        for (label, dom) in [
            ("nested_cross", dom_cross),
            ("nested_union", dom_union),
            ("nested_record_set", dom_rec),
            ("nested_set_pred", dom_setpred),
        ] {
            let lf = build_runtime_lazy_func_from_wire(
                Arc::clone(&spec),
                Arc::clone(&eval_ctx),
                LazyFuncWireRepr {
                    eval: LazyFuncEvalWireRepr::Runtime {
                        domain: dom,
                        self_local: None,
                        binders: vec![Binder {
                            pattern: BinderPattern::Single(LocalId(1)),
                            set: Box::new(HirExpr::Int(0)),
                            span: sp,
                        }],
                        body: Box::new(HirExpr::FuncApp {
                            func: Box::new(HirExpr::FuncApp {
                                func: Box::new(HirExpr::LocalVar {
                                    local: LocalId(1),
                                    span: sp,
                                }),
                                args: vec![HirExpr::Int(1)],
                                span: sp,
                            }),
                            args: Vec::new(),
                            span: sp,
                        }),
                        view: SetPredWireView::PartialInit(Box::new([])),
                        in_prime: false,
                        captured_locals: Vec::new(),
                        solver_let_seqs: Vec::new(),
                        atom_perm: Vec::new(),
                    },
                    overrides: Vec::new(),
                },
            );
            let bytes = encode_value_with_ctx(&lf, &codec_ctx).expect("encode lazy func");
            let decoded = decode_value_with_ctx(&bytes, &codec_ctx).expect("decode lazy func");
            assert_eq!(lf, decoded, "{label}: pre-wire != post-wire");
            assert_eq!(
                lf.fingerprint128().unwrap(),
                decoded.fingerprint128().unwrap(),
                "{label}: pre-wire fp != post-wire fp"
            );
        }
    }
}
