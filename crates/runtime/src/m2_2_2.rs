//! Clean-room implementations of M2.2.2 `CommunityModules` & `TLCExt` built-in operators.
//!
//! Shared by both `HirEvaluator` (`eval.rs`) and `FastEvalCtx` (`fast_ctx.rs`)
//! to guarantee HIR, AOT, and Distributed Cluster parity.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use eistla_ir::{
    BuiltinSet, CompiledSpec, EvalContext, EvalError, EvalErrorKind, EvalResult, InternTable,
    LazySet, Span, State, StrId, TraceState, Value, current_tlc_init_state, current_tlc_trace,
};

fn type_err(span: Span, msg: impl Into<String>) -> EvalError {
    EvalError::new(
        EvalErrorKind::TypeError {
            message: msg.into(),
        },
        span,
    )
}

fn eval_err(span: Span, msg: impl Into<String>) -> EvalError {
    EvalError::new(
        EvalErrorKind::EvalFailure {
            message: msg.into(),
        },
        span,
    )
}

fn as_str(val: &Value, intern: &InternTable, span: Span, msg: &str) -> EvalResult<String> {
    match val {
        Value::Str(sid) => {
            if intern.has_unpaired_surrogate(*sid) {
                return Err(eval_err(
                    span,
                    "String contains an unpaired UTF-16 surrogate",
                ));
            }
            Ok(intern.get_str(*sid))
        }
        _ => Err(type_err(span, msg)),
    }
}

fn ensure_parent_dir(path: &Path, span: Span, ctx_name: &str) -> EvalResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            eval_err(
                span,
                format!(
                    "{ctx_name} failed to create parent directory {}: {e}",
                    parent.display()
                ),
            )
        })?;
    }
    Ok(())
}

// ============================================================================
// TLCExt (#11.14)
// ============================================================================

/// `TLCExt!AssertEq(a, b)`: prints diff on mismatch and returns `FALSE` without throwing.
pub(crate) fn assert_eq(
    a: &Value,
    b: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    if a.tla_eq(b, span)? {
        Ok(Value::Bool(true))
    } else {
        eprintln!(
            "AssertEq failed:\n  lhs: {}\n  rhs: {}",
            a.format_tla(intern),
            b.format_tla(intern)
        );
        Ok(Value::Bool(false))
    }
}

/// `TLCExt!TLCModelValue(str)`: dynamically interns and returns `Value::Atom`.
pub(crate) fn tlc_model_value(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let name = as_str(
        val,
        intern,
        span,
        &format!(
            "The argument of TLCModelValue should be a string, but instead it is:\n{}",
            val.format_tla(intern)
        ),
    )?;
    Ok(Value::Atom(intern.intern_atom(&name)))
}

/// `TLCExt!TLCGetOrDefault(key, defaultVal)`.
pub(crate) fn tlc_get_or_default(
    ctx: &dyn EvalContext,
    key: &Value,
    default_val: Value,
    in_prime: bool,
    span: Span,
) -> EvalResult<Value> {
    let res = match key {
        Value::Int(reg) => ctx.tlc_get(*reg, span),
        Value::Str(sid) => {
            let k = ctx.intern().get_str(*sid);
            ctx.tlc_get_str_with_prime(&k, in_prime, span)
        }
        _ => {
            return Err(type_err(
                span,
                "TLCGetOrDefault first argument must be an integer or string",
            ));
        }
    };
    match res {
        Ok(v) => Ok(v),
        Err(err) if matches!(err.kind, EvalErrorKind::EvalFailure { .. }) => Ok(default_val),
        Err(err) => Err(err),
    }
}

pub(crate) fn state_to_record(
    spec: &CompiledSpec,
    intern: &InternTable,
    state: &State,
    span: Span,
) -> EvalResult<Value> {
    let mut entries = Vec::with_capacity(spec.vars.len());
    for (idx, var) in spec.vars.iter().enumerate() {
        let k = Value::Str(intern.intern_str(&var.name));
        let v = state.0.get(idx).cloned().unwrap_or(Value::Bool(false));
        entries.push((k, v));
    }
    Value::make_func(entries, span)
}

/// `TLCExt!Trace`.
pub(crate) fn eval_trace(
    spec: &CompiledSpec,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    if let Some(trace) = current_tlc_trace()? {
        let mut records = Vec::with_capacity(trace.len());
        for ts in &trace {
            records.push(state_to_record(spec, intern, &ts.state, span)?);
        }
        return Ok(Value::Seq(Arc::from(records)));
    }
    if let Some(bound_vars) = current_tlc_init_state() {
        let mut rec: Vec<(StrId, Value)> = Vec::with_capacity(bound_vars.len());
        for (idx, val) in bound_vars {
            if let Some(var) = spec.vars.get(idx) {
                rec.push((intern.intern_str(&var.name), val));
            }
        }
        rec.sort_by_key(|(s, _)| *s);
        return Ok(Value::Seq(Arc::from([Value::Record(Arc::from(rec))])));
    }
    Ok(Value::empty_seq())
}

fn parse_action_label(label: &str) -> (String, String, i64, i64, i64, i64) {
    // Format from `format_action_label`: "<name> line L1, col C1 to line L2, col C2 of module M"
    if let Some((prefix, rest)) = label.split_once(" line ")
        && let Some((coords, mod_name)) = rest.split_once(" of module ")
        && let Some((start_s, end_s)) = coords.split_once(" to line ")
        && let Some((sl, sc)) = start_s.split_once(", col ")
        && let Some((el, ec)) = end_s.split_once(", col ")
    {
        return (
            prefix.trim().to_owned(),
            mod_name.trim().to_owned(),
            sl.trim().parse().unwrap_or(0),
            sc.trim().parse().unwrap_or(0),
            el.trim().parse().unwrap_or(0),
            ec.trim().parse().unwrap_or(0),
        );
    }
    (label.to_owned(), String::new(), 0, 0, 0, 0)
}

/// `TLCExt!CounterExample`.
pub(crate) fn eval_counter_example(
    spec: &CompiledSpec,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let trace: Vec<TraceState> = current_tlc_trace()?.unwrap_or_default();
    let mut state_pairs = Vec::with_capacity(trace.len());
    let mut records = Vec::with_capacity(trace.len());
    for (i, ts) in trace.iter().enumerate() {
        let id = Value::Int(i64::try_from(i + 1).unwrap_or(i64::MAX));
        let rec = state_to_record(spec, intern, &ts.state, span)?;
        records.push(rec.clone());
        state_pairs.push(Value::Seq(Arc::from(vec![id, rec])));
    }
    let mut action_triples = Vec::new();
    for i in 0..trace.len().saturating_sub(1) {
        let from_id = Value::Int(i64::try_from(i + 1).unwrap_or(i64::MAX));
        let to_id = Value::Int(i64::try_from(i + 2).unwrap_or(i64::MAX));
        let from_pair = Value::Seq(Arc::from(vec![from_id, records[i].clone()]));
        let to_pair = Value::Seq(Arc::from(vec![to_id, records[i + 1].clone()]));
        let (name, mod_name, bl, bc, el, ec) = parse_action_label(&trace[i + 1].action_label);
        let loc = Value::make_func(
            vec![
                (Value::Str(intern.intern_str("beginLine")), Value::Int(bl)),
                (Value::Str(intern.intern_str("beginColumn")), Value::Int(bc)),
                (Value::Str(intern.intern_str("endLine")), Value::Int(el)),
                (Value::Str(intern.intern_str("endColumn")), Value::Int(ec)),
                (
                    Value::Str(intern.intern_str("module")),
                    Value::Str(intern.intern_str(&mod_name)),
                ),
            ],
            span,
        )?;
        let act_rec = Value::make_func(
            vec![
                (
                    Value::Str(intern.intern_str("name")),
                    Value::Str(intern.intern_str(&name)),
                ),
                (Value::Str(intern.intern_str("location")), loc),
            ],
            span,
        )?;
        action_triples.push(Value::Seq(Arc::from(vec![from_pair, act_rec, to_pair])));
    }
    let states_set = Value::make_set(state_pairs, span)?;
    let actions_set = Value::make_set(action_triples, span)?;
    Value::make_func(
        vec![
            (Value::Str(intern.intern_str("state")), states_set),
            (Value::Str(intern.intern_str("action")), actions_set),
        ],
        span,
    )
}

/// `TLCExt!ToTrace(ce)`.
pub(crate) fn eval_to_trace(ce: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let state_key = Value::Str(intern.intern_str("state"));
    let state_set = ce.apply(&state_key, span)?;
    let elems = state_set.enumerate_at(span)?;
    let mut pairs: Vec<(Value, Value)> = Vec::with_capacity(elems.len());
    for el in elems {
        let Value::Seq(items) = el else {
            return Err(type_err(
                span,
                "ToTrace counterexample state entry must be a pair <<id, rec>>",
            ));
        };
        if items.len() != 2 {
            return Err(type_err(
                span,
                "ToTrace counterexample state entry must have length 2",
            ));
        }
        pairs.push((items[0].clone(), items[1].clone()));
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let out: Vec<Value> = pairs.into_iter().map(|(_, r)| r).collect();
    Ok(Value::Seq(Arc::from(out)))
}

/// `TLCExt!PickSuccessor(exp)`.
pub(crate) fn eval_pick_successor(val: &Value, span: Span) -> EvalResult<Value> {
    match val {
        Value::Bool(b) => Ok(Value::Bool(*b)),
        _ => Err(type_err(
            span,
            "PickSuccessor argument must evaluate to BOOLEAN",
        )),
    }
}

// ============================================================================
// Json (#11.16) — clean-room RFC 8259
// ============================================================================

fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn func_entries_if_one_to_n(entries: &[(Value, Value)]) -> Option<Vec<Value>> {
    if entries.is_empty() {
        return Some(Vec::new());
    }
    let n = entries.len();
    let mut slots: Vec<Option<Value>> = vec![None; n];
    for (k, v) in entries {
        let Value::Int(idx) = *k else {
            return None;
        };
        if idx < 1 || usize::try_from(idx).ok().is_none_or(|u| u > n) {
            return None;
        }
        let pos = usize::try_from(idx - 1).ok()?;
        if slots[pos].is_some() {
            return None;
        }
        slots[pos] = Some(v.clone());
    }
    slots.into_iter().collect()
}

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn encode_json_into(
    val: &Value,
    intern: &InternTable,
    out: &mut String,
    span: Span,
) -> EvalResult<()> {
    match val {
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(n) => {
            let _ = write!(out, "{n}");
        }
        Value::Real(num, den) => {
            let f = (*num as f64) / (*den as f64);
            let _ = write!(out, "{f}");
        }
        Value::Infinity(_) => {
            return Err(eval_err(span, "ToJson cannot encode Infinity"));
        }
        Value::Str(sid) => {
            if intern.has_unpaired_surrogate(*sid) {
                return Err(eval_err(
                    span,
                    "ToJson cannot encode a string with an unpaired UTF-16 surrogate",
                ));
            }
            let s = intern.get_str(*sid);
            push_json_escaped_str(out, &s);
        }
        Value::Atom(aid) => {
            let name = intern.get_atom(*aid);
            push_json_escaped_str(out, &name);
        }
        Value::Seq(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                encode_json_into(it, intern, out, span)?;
            }
            out.push(']');
        }
        Value::Set(_) | Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_) => {
            let mut elems = val.enumerate_at(span)?;
            elems.sort_by(|a, b| json_tlc_total_cmp(a, b, intern));
            out.push('[');
            for (i, it) in elems.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                encode_json_into(it, intern, out, span)?;
            }
            out.push(']');
        }
        Value::Record(fields) => {
            if fields.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            let mut sorted: Vec<(String, &Value)> = fields
                .iter()
                .map(|(k, v)| (intern.get_str(*k), v))
                .collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_escaped_str(out, k);
                out.push(':');
                encode_json_into(v, intern, out, span)?;
            }
            out.push('}');
        }
        Value::AtomFunc(entries) => {
            let mut sorted: Vec<(String, &Value)> = entries
                .iter()
                .map(|(k, v)| (intern.get_atom(*k), v))
                .collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_json_escaped_str(out, k);
                out.push(':');
                encode_json_into(v, intern, out, span)?;
            }
            out.push('}');
        }
        Value::Func(entries) => {
            if let Some(seq) = func_entries_if_one_to_n(entries) {
                out.push('[');
                for (i, it) in seq.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    encode_json_into(it, intern, out, span)?;
                }
                out.push(']');
            } else {
                let mut pairs: Vec<(String, &Value)> = entries
                    .iter()
                    .map(|(k, v)| {
                        let key_s = match k {
                            Value::Str(sid) => intern.get_str(*sid),
                            Value::Atom(aid) => intern.get_atom(*aid),
                            other => other.format_tla(intern),
                        };
                        (key_s, v)
                    })
                    .collect();
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_escaped_str(out, k);
                    out.push(':');
                    encode_json_into(v, intern, out, span)?;
                }
                out.push('}');
            }
        }
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            encode_json_into(&canon, intern, out, span)?;
        }
    }
    Ok(())
}

/// `Json!ToJson(value)`.
pub(crate) fn to_json(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let mut out = String::new();
    encode_json_into(val, intern, &mut out, span)?;
    Ok(Value::Str(intern.intern_str(&out)))
}

/// `Json!ToJsonArray(value)`.
pub(crate) fn to_json_array(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let mut out = String::new();
    match val {
        Value::Seq(_)
        | Value::Set(_)
        | Value::AtomSet(_)
        | Value::IntRange(_, _)
        | Value::LazySet(_)
        | Value::Func(_)
        | Value::LazyFunc(_) => encode_json_into(val, intern, &mut out, span)?,
        _ => {
            out.push('[');
            encode_json_into(val, intern, &mut out, span)?;
            out.push(']');
        }
    }
    Ok(Value::Str(intern.intern_str(&out)))
}

/// `Json!ToJsonObject(value)`.
pub(crate) fn to_json_object(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let mut out = String::new();
    match val {
        Value::Seq(items) if items.is_empty() => out.push_str("{}"),
        Value::Func(entries) if entries.is_empty() => out.push_str("{}"),
        Value::AtomFunc(entries) if entries.is_empty() => out.push_str("{}"),
        Value::Record(fields) if fields.is_empty() => out.push_str("{}"),
        Value::AtomSet(0) => out.push_str("{}"),
        Value::Set(items) if items.is_empty() => out.push_str("{}"),
        Value::IntRange(lo, hi) if lo > hi => out.push_str("{}"),
        Value::LazySet(_) if val.is_empty_set_stream_checked(span)? => out.push_str("{}"),
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            return to_json_object(&canon, intern, span);
        }
        _ => encode_json_into(val, intern, &mut out, span)?,
    }
    Ok(Value::Str(intern.intern_str(&out)))
}

fn is_seq_or_record_for_json(val: &Value) -> bool {
    matches!(
        val,
        Value::Seq(_) | Value::Record(_) | Value::AtomFunc(_) | Value::Func(_) | Value::LazyFunc(_)
    )
}

fn format_tla_json_err(val: &Value, intern: &InternTable) -> String {
    if let Value::IntRange(lo, hi) = val
        && *lo <= *hi
        && (*hi - *lo) <= 32
    {
        let mut s = String::from("{");
        for (i, n) in (*lo..=*hi).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&n.to_string());
        }
        s.push('}');
        return s;
    }
    val.format_tla(intern)
}

/// `Json!JsonSerialize(path, value)`.
pub(crate) fn json_serialize(
    path_val: &Value,
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The first argument of JsonSerialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    if !is_seq_or_record_for_json(val) {
        return Err(type_err(
            span,
            format!(
                "The second argument of JsonSerialize should be a sequence or record, but instead it is:\n{}",
                format_tla_json_err(val, intern)
            ),
        ));
    }
    let mut json = String::new();
    encode_json_into(val, intern, &mut json, span)?;
    let path = Path::new(&path_str);
    ensure_parent_dir(path, span, "JsonSerialize")?;
    std::fs::write(path, json).map_err(|e| {
        eval_err(
            span,
            format!("JsonSerialize failed to write {path_str}: {e}"),
        )
    })?;
    Ok(Value::Bool(true))
}

/// `Json!ndJsonSerialize(path, value)`.
pub(crate) fn ndjson_serialize(
    path_val: &Value,
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The first argument of ndJsonSerialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    let items: &[Value] = match val {
        Value::Seq(items) => items.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => {
            return Err(type_err(
                span,
                format!(
                    "The second argument of ndJsonSerialize should be a sequence, but instead it is:\n{}",
                    format_tla_json_err(val, intern)
                ),
            ));
        }
    };
    let mut buf = String::new();
    for item in items {
        encode_json_into(item, intern, &mut buf, span)?;
        buf.push('\n');
    }
    let path = Path::new(&path_str);
    ensure_parent_dir(path, span, "ndJsonSerialize")?;
    std::fs::write(path, buf).map_err(|e| {
        eval_err(
            span,
            format!("ndJsonSerialize failed to write {path_str}: {e}"),
        )
    })?;
    Ok(Value::Bool(true))
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    intern: &'a InternTable,
    span: Span,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str, intern: &'a InternTable, span: Span) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            intern,
            span,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn err(&self, msg: impl Into<String>) -> EvalError {
        eval_err(self.span, msg)
    }

    fn parse_root(&mut self) -> EvalResult<Value> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.err(format!(
                "Unexpected trailing JSON data at byte {}",
                self.pos
            )));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> EvalResult<Value> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(self.err("Unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => {
                let s = self.parse_string()?;
                Ok(Value::Str(self.intern.intern_str(&s)))
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(Value::Bool(true))
                } else {
                    Err(self.err(format!("Invalid JSON token at byte {}", self.pos)))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(Value::Bool(false))
                } else {
                    Err(self.err(format!("Invalid JSON token at byte {}", self.pos)))
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(Value::Atom(self.intern.intern_atom("null")))
                } else {
                    Err(self.err(format!("Invalid JSON token at byte {}", self.pos)))
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!(
                "Unexpected JSON byte 0x{b:02x} at byte {}",
                self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> EvalResult<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.err(format!("Expected '\"' at byte {}", self.pos)));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err(self.err("Unterminated escape in JSON string"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(self.err("Unpaired high surrogate in JSON string"));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.err("Invalid low surrogate in JSON string"));
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.err("Invalid surrogate pair in JSON string"))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("Invalid \\uXXXX escape in JSON string"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err(format!("Invalid JSON escape '\\{}'", esc as char))),
                }
            } else if b < 0x20 {
                return Err(self.err("Unescaped control character in JSON string"));
            } else {
                let tail = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| self.err("Invalid UTF-8 in JSON string"))?;
                let ch = tail.chars().next().expect("non-empty tail");
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("Unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> EvalResult<u16> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(self.err("Truncated \\uXXXX escape in JSON string"));
        };
        let s = std::str::from_utf8(slice).map_err(|_| self.err("Invalid \\uXXXX escape"))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| self.err(format!("Invalid hex digits in \\u{s}")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> EvalResult<Value> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            return Err(self.err(format!("Invalid JSON number at byte {start}")));
        }
        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err(format!("Invalid JSON fraction at byte {start}")));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err(format!("Invalid JSON exponent at byte {start}")));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("Invalid UTF-8 in JSON number"))?;
        if is_float {
            let f: f64 = raw
                .parse()
                .map_err(|_| self.err(format!("Invalid JSON float '{raw}'")))?;
            let rounded = f.round();
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            if (f - rounded).abs() < 1e-12
                && rounded >= (i64::MIN as f64)
                && rounded <= (i64::MAX as f64)
            {
                Ok(Value::Int(rounded as i64))
            } else {
                // Convert decimal fraction to reduced rational.
                #[allow(clippy::cast_possible_truncation)]
                Value::make_rational((f * 1_000_000.0).round() as i128, 1_000_000, self.span)
            }
        } else {
            let n = raw
                .parse::<i64>()
                .map_err(|_| self.err(format!("JSON integer '{raw}' out of i64 range")))?;
            Ok(Value::Int(n))
        }
    }

    fn parse_array(&mut self) -> EvalResult<Value> {
        self.pos += 1; // skip '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Value::Seq(Arc::from(items)));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(Value::Seq(Arc::from(items)));
                }
                _ => {
                    return Err(self.err(format!(
                        "Expected ',' or ']' in JSON array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> EvalResult<Value> {
        self.pos += 1; // skip '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Value::empty_seq());
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.err(format!("Expected ':' in JSON object at byte {}", self.pos)));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((Value::Str(self.intern.intern_str(&key)), val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Value::make_func(entries, self.span);
                }
                _ => {
                    return Err(self.err(format!(
                        "Expected ',' or '}}' in JSON object at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// `Json!JsonDeserialize(path)`.
pub(crate) fn json_deserialize(
    path_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The argument of JsonDeserialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    let text = std::fs::read_to_string(&path_str).map_err(|e| {
        eval_err(
            span,
            format!("JsonDeserialize failed to read {path_str}: {e}"),
        )
    })?;
    JsonParser::new(&text, intern, span).parse_root()
}

/// `Json!ndJsonDeserialize(path)`.
pub(crate) fn ndjson_deserialize(
    path_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The argument of ndJsonDeserialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    let text = std::fs::read_to_string(&path_str).map_err(|e| {
        eval_err(
            span,
            format!("ndJsonDeserialize failed to read {path_str}: {e}"),
        )
    })?;
    let mut items = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        items.push(JsonParser::new(trimmed, intern, span).parse_root()?);
    }
    Ok(Value::Seq(Arc::from(items)))
}

// ============================================================================
// CBOR (#11.16) — clean-room RFC 8949 canonical byte-sorted & iterative (>512)
// ============================================================================

fn format_cbor_err_val(val: &Value, intern: &InternTable) -> String {
    match val {
        Value::LazySet(lazy) => match lazy.as_ref() {
            LazySet::Builtin(BuiltinSet::Nat) => "Nat".to_owned(),
            LazySet::Builtin(BuiltinSet::Int) => "Int".to_owned(),
            LazySet::Builtin(BuiltinSet::Str) => "STRING".to_owned(),
            LazySet::Builtin(BuiltinSet::Real) => "Real".to_owned(),
            LazySet::Builtin(BuiltinSet::Any) => "ANY".to_owned(),
            LazySet::Subset(inner) => format!("SUBSET {}", format_cbor_err_val(inner, intern)),
            _ => val.format_tla(intern),
        },
        _ => val.format_tla(intern),
    }
}

fn write_cbor_head(major: u8, arg: u64, out: &mut Vec<u8>) {
    let m = major << 5;
    if arg <= 23 {
        #[allow(clippy::cast_possible_truncation)]
        out.push(m | (arg as u8));
    } else if let Ok(v8) = u8::try_from(arg) {
        out.push(m | 0x18);
        out.push(v8);
    } else if let Ok(v16) = u16::try_from(arg) {
        out.push(m | 0x19);
        out.extend_from_slice(&v16.to_be_bytes());
    } else if let Ok(v32) = u32::try_from(arg) {
        out.push(m | 0x1a);
        out.extend_from_slice(&v32.to_be_bytes());
    } else {
        out.push(m | 0x1b);
        out.extend_from_slice(&arg.to_be_bytes());
    }
}

enum CborEncContainer {
    Seq { items: Vec<Vec<u8>> },
    Set { items: Vec<Vec<u8>> },
    Map { parts: Vec<Vec<u8>> },
    Fcn { parts: Vec<Vec<u8>> },
}

enum CborEncWork {
    RefVal(Value),
    FinishContainer,
}

fn cbor_for_each_raw_elem(
    val: &Value,
    span: Span,
    f: &mut dyn FnMut(Value) -> EvalResult<bool>,
) -> EvalResult<bool> {
    if let Value::LazySet(lazy) = val {
        match lazy.as_ref() {
            LazySet::Unnorm { items, .. } => {
                for it in items.iter() {
                    if !f(it.clone())? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            LazySet::Union(parts) => {
                for p in parts.iter() {
                    if !cbor_for_each_raw_elem(p, span, f)? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            LazySet::SetPred { base, pred } => {
                if !base.is_finite_set(span)? {
                    return Err(EvalError::new(
                        EvalErrorKind::InfiniteSet {
                            message: "Attempted to enumerate infinite set filter".to_owned(),
                        },
                        span,
                    ));
                }
                if let Some(res) = pred.const_pred_result(span) {
                    if !res? {
                        return Ok(true);
                    }
                    return cbor_for_each_raw_elem(base, span, f);
                }
                return cbor_for_each_raw_elem(base, span, &mut |cand| {
                    if pred.pred_holds(&cand, span)? {
                        f(cand)
                    } else {
                        Ok(true)
                    }
                });
            }
            _ => {}
        }
    }
    val.for_each_elem(span, f)
}

fn cbor_set_raw_elems(val: &Value, span: Span, out: &mut Vec<Value>) -> EvalResult<()> {
    cbor_for_each_raw_elem(val, span, &mut |elem| {
        out.push(elem);
        eistla_ir::check_max_set_size_tlc(out.len(), span)?;
        Ok(true)
    })?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cbor_encode_bytes(
    root: &Value,
    intern: &InternTable,
    op_name: &str,
    span: Span,
) -> EvalResult<Vec<u8>> {
    use CborEncContainer as Container;
    use CborEncWork as Work;
    // Use an explicit buffer + frame stack so arbitrarily deep nesting (>512) never overflows the call stack.
    let mut out = Vec::new();
    // Each container pushes a dedicated accumulation frame onto `containers`.

    let mut work: Vec<Work> = vec![Work::RefVal(root.clone())];
    let mut containers: Vec<Container> = Vec::new();

    let push_completed = |bytes: Vec<u8>,
                          containers: &mut Vec<Container>,
                          root_out: &mut Vec<u8>| {
        if let Some(top) = containers.last_mut() {
            match top {
                Container::Seq { items, .. } | Container::Set { items, .. } => items.push(bytes),
                Container::Map { parts, .. } | Container::Fcn { parts, .. } => parts.push(bytes),
            }
        } else {
            *root_out = bytes;
        }
    };

    while let Some(task) = work.pop() {
        match task {
            Work::FinishContainer => {
                let c = containers.pop().expect("container stack balanced");
                let mut bytes = Vec::new();
                match c {
                    Container::Seq { items, .. } => {
                        write_cbor_head(4, items.len() as u64, &mut bytes);
                        for it in items {
                            bytes.extend_from_slice(&it);
                        }
                    }
                    Container::Set { mut items, .. } => {
                        items.sort();
                        items.dedup();
                        bytes.extend_from_slice(&[0xd9, 0x01, 0x02]);
                        write_cbor_head(4, items.len() as u64, &mut bytes);
                        for it in items {
                            bytes.extend_from_slice(&it);
                        }
                    }
                    Container::Map { parts, .. } => {
                        let mut pairs: Vec<(Vec<u8>, Vec<u8>)> =
                            Vec::with_capacity(parts.len() / 2);
                        let mut it = parts.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            pairs.push((k, v));
                        }
                        pairs.sort_by(|a, b| a.0.cmp(&b.0));
                        write_cbor_head(5, pairs.len() as u64, &mut bytes);
                        for (k, v) in pairs {
                            bytes.extend_from_slice(&k);
                            bytes.extend_from_slice(&v);
                        }
                    }
                    Container::Fcn { parts, .. } => {
                        let mut pairs: Vec<(Vec<u8>, Vec<u8>)> =
                            Vec::with_capacity(parts.len() / 2);
                        let mut it = parts.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            pairs.push((k, v));
                        }
                        pairs.sort_by(|a, b| a.0.cmp(&b.0));
                        bytes.extend_from_slice(&[0xd9, 0x80, 0xe8]);
                        write_cbor_head(4, pairs.len() as u64, &mut bytes);
                        for (k, v) in pairs {
                            bytes.push(0x82);
                            bytes.extend_from_slice(&k);
                            bytes.extend_from_slice(&v);
                        }
                    }
                }
                push_completed(bytes, &mut containers, &mut out);
            }
            Work::RefVal(val) => match val {
                Value::Bool(b) => {
                    push_completed(vec![if b { 0xf5 } else { 0xf4 }], &mut containers, &mut out);
                }
                Value::Int(n) => {
                    let mut buf = Vec::with_capacity(9);
                    if n >= 0 {
                        write_cbor_head(0, n.cast_unsigned(), &mut buf);
                    } else {
                        let neg_arg = u64::try_from(-1i128 - i128::from(n)).unwrap_or(0);
                        write_cbor_head(1, neg_arg, &mut buf);
                    }
                    push_completed(buf, &mut containers, &mut out);
                }
                Value::Str(sid) => {
                    if intern.has_unpaired_surrogate(sid) {
                        return Err(eval_err(
                            span,
                            format!(
                                "{op_name} cannot encode a string that contains an unpaired UTF-16 surrogate."
                            ),
                        ));
                    }
                    let s = intern.get_str(sid);
                    let mut buf = Vec::with_capacity(9 + s.len());
                    write_cbor_head(3, s.len() as u64, &mut buf);
                    buf.extend_from_slice(s.as_bytes());
                    push_completed(buf, &mut containers, &mut out);
                }
                Value::Atom(aid) => {
                    let name = intern.get_atom(aid);
                    let mut buf = Vec::with_capacity(11 + name.len());
                    buf.extend_from_slice(&[0xd8, 0x27]);
                    write_cbor_head(3, name.len() as u64, &mut buf);
                    buf.extend_from_slice(name.as_bytes());
                    push_completed(buf, &mut containers, &mut out);
                }
                Value::Real(_, _) | Value::Infinity(_) => {
                    return Err(eval_err(
                        span,
                        format!("{op_name} cannot encode Real or Infinity"),
                    ));
                }
                Value::Seq(items) => {
                    if items.is_empty() {
                        push_completed(vec![0x80], &mut containers, &mut out);
                    } else {
                        containers.push(Container::Seq {
                            items: Vec::with_capacity(items.len()),
                        });
                        work.push(Work::FinishContainer);
                        for it in items.iter().rev() {
                            work.push(Work::RefVal(it.clone()));
                        }
                    }
                }
                Value::Set(_) | Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_) => {
                    if let Value::LazySet(lazy) = &val {
                        match lazy.as_ref() {
                            LazySet::Builtin(_) => {
                                return Err(eval_err(
                                    span,
                                    format!(
                                        "{op_name} cannot encode a special set constant:\n{}",
                                        format_cbor_err_val(&val, intern)
                                    ),
                                ));
                            }
                            _ if !val.is_finite_set(span)? => {
                                return Err(eval_err(
                                    span,
                                    format!(
                                        "{op_name} cannot encode an infinite set:\n{}",
                                        format_cbor_err_val(&val, intern)
                                    ),
                                ));
                            }
                            _ => {}
                        }
                    }
                    let mut elems = Vec::new();
                    cbor_set_raw_elems(&val, span, &mut elems)?;
                    if elems.is_empty() {
                        push_completed(vec![0xd9, 0x01, 0x02, 0x80], &mut containers, &mut out);
                    } else {
                        containers.push(Container::Set {
                            items: Vec::with_capacity(elems.len()),
                        });
                        work.push(Work::FinishContainer);
                        for el in elems.into_iter().rev() {
                            work.push(Work::RefVal(el));
                        }
                    }
                }
                Value::Record(fields) => {
                    if fields.is_empty() {
                        push_completed(vec![0x80], &mut containers, &mut out);
                    } else {
                        containers.push(Container::Map {
                            parts: Vec::with_capacity(fields.len() * 2),
                        });
                        work.push(Work::FinishContainer);
                        for (k, v) in fields.iter().rev() {
                            work.push(Work::RefVal(v.clone()));
                            work.push(Work::RefVal(Value::Str(*k)));
                        }
                    }
                }
                Value::AtomFunc(entries) => {
                    if entries.is_empty() {
                        push_completed(vec![0x80], &mut containers, &mut out);
                    } else {
                        containers.push(Container::Fcn {
                            parts: Vec::with_capacity(entries.len() * 2),
                        });
                        work.push(Work::FinishContainer);
                        for (k, v) in entries.iter().rev() {
                            work.push(Work::RefVal(v.clone()));
                            work.push(Work::RefVal(Value::Atom(*k)));
                        }
                    }
                }
                Value::Func(entries) => {
                    if entries.is_empty() {
                        push_completed(vec![0x80], &mut containers, &mut out);
                    } else if let Some(seq) = func_entries_if_one_to_n(&entries) {
                        containers.push(Container::Seq {
                            items: Vec::with_capacity(seq.len()),
                        });
                        work.push(Work::FinishContainer);
                        for it in seq.into_iter().rev() {
                            work.push(Work::RefVal(it));
                        }
                    } else if entries.iter().all(|(k, _)| matches!(k, Value::Str(_))) {
                        containers.push(Container::Map {
                            parts: Vec::with_capacity(entries.len() * 2),
                        });
                        work.push(Work::FinishContainer);
                        for (k, v) in entries.iter().rev() {
                            work.push(Work::RefVal(v.clone()));
                            work.push(Work::RefVal(k.clone()));
                        }
                    } else {
                        containers.push(Container::Fcn {
                            parts: Vec::with_capacity(entries.len() * 2),
                        });
                        work.push(Work::FinishContainer);
                        for (k, v) in entries.iter().rev() {
                            work.push(Work::RefVal(v.clone()));
                            work.push(Work::RefVal(k.clone()));
                        }
                    }
                }
                Value::LazyFunc(lf) => {
                    let dom = lf.eval.domain().clone();
                    if !dom.is_finite_set(span)? {
                        return Err(eval_err(
                            span,
                            format!(
                                "{op_name} cannot encode a function with the infinite domain:\n{}",
                                format_cbor_err_val(&dom, intern)
                            ),
                        ));
                    }
                    let canon = Value::LazyFunc(lf).to_canonical_func(span)?;
                    work.push(Work::RefVal(canon));
                }
            },
        }
    }
    Ok(out)
}

/// `CBOR!ToCBOR(value)`.
pub(crate) fn to_cbor(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let bytes = cbor_encode_bytes(val, intern, "ToCBOR", span)?;
    let seq: Vec<Value> = bytes
        .into_iter()
        .map(|b| Value::Int(i64::from(b)))
        .collect();
    Ok(Value::Seq(Arc::from(seq)))
}

struct CborDecoded {
    val: Value,
    is_array: bool,
    all_pair_arrays: bool,
}

impl CborDecoded {
    fn other(val: Value) -> Self {
        Self {
            val,
            is_array: false,
            all_pair_arrays: false,
        }
    }
}

enum CborDecFrame {
    Array {
        start_pos: usize,
        total: usize,
        items: Vec<Value>,
        all_pair_arrays: bool,
        reserved_added: usize,
    },
    Map {
        start_pos: usize,
        total_pairs: usize,
        items: Vec<Value>,
        reserved_added: usize,
    },
    Tag39 {
        start_pos: usize,
    },
    Tag258 {
        start_pos: usize,
    },
    Tag33000 {
        start_pos: usize,
    },
}

fn cbor_read_head(
    bytes: &[u8],
    pos: &mut usize,
    start_pos: usize,
    err_prefix: &str,
    span: Span,
) -> EvalResult<(u8, u8, u64)> {
    let Some(&ib) = bytes.get(*pos) else {
        return Err(eval_err(
            span,
            format!("{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."),
        ));
    };
    *pos += 1;
    let major = ib >> 5;
    let ai = ib & 0x1f;
    if ai <= 23 {
        return Ok((major, ai, u64::from(ai)));
    }
    match ai {
        24 => {
            let Some(&b) = bytes.get(*pos) else {
                return Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                    ),
                ));
            };
            *pos += 1;
            Ok((major, ai, u64::from(b)))
        }
        25 => {
            let Some(s) = bytes.get(*pos..*pos + 2) else {
                return Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                    ),
                ));
            };
            *pos += 2;
            Ok((major, ai, u64::from(u16::from_be_bytes([s[0], s[1]]))))
        }
        26 => {
            let Some(s) = bytes.get(*pos..*pos + 4) else {
                return Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                    ),
                ));
            };
            *pos += 4;
            Ok((
                major,
                ai,
                u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
            ))
        }
        27 => {
            let Some(s) = bytes.get(*pos..*pos + 8) else {
                return Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                    ),
                ));
            };
            *pos += 8;
            Ok((
                major,
                ai,
                u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
            ))
        }
        31 => {
            if matches!(major, 2..=5) {
                Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}indefinite-length items are not supported at byte {start_pos}."
                    ),
                ))
            } else {
                Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}the initial byte 0x{ib:02x} is not well-formed at byte {start_pos}."
                    ),
                ))
            }
        }
        28..=30 => Err(eval_err(
            span,
            format!(
                "{err_prefix}the initial byte 0x{ib:02x} is not well-formed at byte {start_pos}."
            ),
        )),
        _ => unreachable!(),
    }
}

fn json_val_rank(v: &Value) -> u8 {
    match v {
        Value::Bool(_) => 0,
        Value::Int(_) => 1,
        Value::Str(_) => 2,
        Value::Atom(_) => 3,
        Value::Seq(_)
        | Value::Record(_)
        | Value::AtomFunc(_)
        | Value::Func(_)
        | Value::LazyFunc(_) => 4,
        Value::Set(_) | Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_) => 5,
        Value::Real(_, _) | Value::Infinity(_) => 6,
    }
}

fn json_tlc_total_cmp(a: &Value, b: &Value, intern: &InternTable) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let ra = json_val_rank(a);
    let rb = json_val_rank(b);
    if ra != rb {
        return ra.cmp(&rb);
    }
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Int(x), Value::Int(y)) => x.cmp(y),
        (Value::Str(x), Value::Str(y)) => intern.get_str_utf16(*x).cmp(&intern.get_str_utf16(*y)),
        (Value::Atom(x), Value::Atom(y)) => intern.get_atom(*x).cmp(&intern.get_atom(*y)),
        _ if ra == 5 => {
            let mut ea = a.enumerate_at(Span::default()).unwrap_or_default();
            let mut eb = b.enumerate_at(Span::default()).unwrap_or_default();
            if ea.len() != eb.len() {
                return ea.len().cmp(&eb.len());
            }
            ea.sort_by(|x, y| json_tlc_total_cmp(x, y, intern));
            eb.sort_by(|x, y| json_tlc_total_cmp(x, y, intern));
            for (x, y) in ea.iter().zip(eb.iter()) {
                let ord = json_tlc_total_cmp(x, y, intern);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }
        _ if ra == 4 => {
            let mut pa = cbor_func_pairs(a, Span::default()).unwrap_or_default();
            let mut pb = cbor_func_pairs(b, Span::default()).unwrap_or_default();
            if pa.len() != pb.len() {
                return pa.len().cmp(&pb.len());
            }
            pa.sort_by(|(kx, _), (ky, _)| json_tlc_total_cmp(kx, ky, intern));
            pb.sort_by(|(kx, _), (ky, _)| json_tlc_total_cmp(kx, ky, intern));
            for ((kx, vx), (ky, vy)) in pa.iter().zip(pb.iter()) {
                let ord = json_tlc_total_cmp(kx, ky, intern);
                if ord != Ordering::Equal {
                    return ord;
                }
                let ord = json_tlc_total_cmp(vx, vy, intern);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }
        _ => Ordering::Equal,
    }
}

fn cbor_is_set(v: &Value) -> bool {
    matches!(
        v,
        Value::Set(_) | Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_)
    )
}

fn cbor_is_func(v: &Value) -> bool {
    matches!(
        v,
        Value::Seq(_) | Value::Record(_) | Value::AtomFunc(_) | Value::Func(_) | Value::LazyFunc(_)
    )
}

fn cbor_func_pairs(v: &Value, span: Span) -> EvalResult<Vec<(Value, Value)>> {
    match v {
        Value::Seq(items) => Ok(items
            .iter()
            .enumerate()
            .map(|(i, val)| {
                (
                    Value::Int(i64::try_from(i + 1).unwrap_or(i64::MAX)),
                    val.clone(),
                )
            })
            .collect()),
        Value::Record(fields) => Ok(fields
            .iter()
            .map(|(k, val)| (Value::Str(*k), val.clone()))
            .collect()),
        Value::AtomFunc(entries) => Ok(entries
            .iter()
            .map(|(k, val)| (Value::Atom(*k), val.clone()))
            .collect()),
        Value::Func(entries) => Ok(entries.to_vec()),
        Value::LazyFunc(_) => {
            let canon = v.to_canonical_func(span)?;
            cbor_func_pairs(&canon, span)
        }
        _ => Ok(Vec::new()),
    }
}

#[allow(clippy::too_many_lines)]
fn cbor_tla_cmp(a: &Value, b: &Value) -> Result<std::cmp::Ordering, ()> {
    use std::cmp::Ordering;
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(y)),
        (Value::Int(x), Value::Int(y)) => Ok(x.cmp(y)),
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::Atom(x), Value::Atom(y)) => Ok(x.cmp(y)),
        (Value::Atom(_), _) => Ok(Ordering::Greater),
        (_, Value::Atom(_)) => Ok(Ordering::Less),
        (Value::Func(xs), Value::Seq(ys)) if xs.is_empty() => Ok(0usize.cmp(&ys.len())),
        (Value::Seq(xs), Value::Func(ys)) if ys.is_empty() => Ok(xs.len().cmp(&0usize)),
        (Value::Seq(xs), Value::Seq(ys)) | (Value::Set(xs), Value::Set(ys)) => {
            if xs.len() != ys.len() {
                return Ok(xs.len().cmp(&ys.len()));
            }
            for (x, y) in xs.iter().zip(ys.iter()) {
                let ord = cbor_tla_cmp(x, y)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        _ if cbor_is_set(a) && cbor_is_set(b) => {
            let mut ea = a.enumerate_at(Span::default()).map_err(|_| ())?;
            let mut eb = b.enumerate_at(Span::default()).map_err(|_| ())?;
            if ea.len() != eb.len() {
                return Ok(ea.len().cmp(&eb.len()));
            }
            // Sort deterministically using cbor_tla_cmp if comparable.
            for i in 1..ea.len() {
                let mut j = i;
                while j > 0 && cbor_tla_cmp(&ea[j - 1], &ea[j])? == Ordering::Greater {
                    ea.swap(j - 1, j);
                    j -= 1;
                }
            }
            for i in 1..eb.len() {
                let mut j = i;
                while j > 0 && cbor_tla_cmp(&eb[j - 1], &eb[j])? == Ordering::Greater {
                    eb.swap(j - 1, j);
                    j -= 1;
                }
            }
            for (x, y) in ea.iter().zip(eb.iter()) {
                let ord = cbor_tla_cmp(x, y)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        (Value::Record(xs), Value::Record(ys)) => {
            if xs.len() != ys.len() {
                return Ok(xs.len().cmp(&ys.len()));
            }
            for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                let ord = kx.cmp(ky);
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
                let ord = cbor_tla_cmp(vx, vy)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        (Value::AtomFunc(xs), Value::AtomFunc(ys)) => {
            if xs.len() != ys.len() {
                return Ok(xs.len().cmp(&ys.len()));
            }
            for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                let ord = kx.cmp(ky);
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
                let ord = cbor_tla_cmp(vx, vy)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        (Value::Func(xs), Value::Func(ys)) => {
            if xs.len() != ys.len() {
                return Ok(xs.len().cmp(&ys.len()));
            }
            for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                let ord = cbor_tla_cmp(kx, ky)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
                let ord = cbor_tla_cmp(vx, vy)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        _ if cbor_is_func(a) && cbor_is_func(b) => {
            let mut pa = cbor_func_pairs(a, Span::default()).map_err(|_| ())?;
            let mut pb = cbor_func_pairs(b, Span::default()).map_err(|_| ())?;
            if pa.len() != pb.len() {
                return Ok(pa.len().cmp(&pb.len()));
            }
            for i in 1..pa.len() {
                let mut j = i;
                while j > 0 && cbor_tla_cmp(&pa[j - 1].0, &pa[j].0)? == Ordering::Greater {
                    pa.swap(j - 1, j);
                    j -= 1;
                }
            }
            for i in 1..pb.len() {
                let mut j = i;
                while j > 0 && cbor_tla_cmp(&pb[j - 1].0, &pb[j].0)? == Ordering::Greater {
                    pb.swap(j - 1, j);
                    j -= 1;
                }
            }
            for ((kx, vx), (ky, vy)) in pa.iter().zip(pb.iter()) {
                let ord = cbor_tla_cmp(kx, ky)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
                let ord = cbor_tla_cmp(vx, vy)?;
                if ord != Ordering::Equal {
                    return Ok(ord);
                }
            }
            Ok(Ordering::Equal)
        }
        _ => Err(()),
    }
}

#[allow(clippy::too_many_lines)]
fn cbor_decode_bytes(
    bytes: &[u8],
    ctx: &dyn EvalContext,
    err_prefix: &str,
    span: Span,
) -> EvalResult<Value> {
    let intern = ctx.intern();
    let mut pos = 0usize;
    let mut frames: Vec<CborDecFrame> = Vec::new();
    let mut total_reserved: usize = 0;

    let mut result: Option<CborDecoded> = None;

    loop {
        // First check if top frame is a Tag waiting for its single enclosed item, or completed Array/Map.
        if let Some(decoded) = result.take() {
            let val = decoded.val;
            match frames.pop() {
                None => {
                    if pos != bytes.len() {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}there are bytes after the first CBOR data item at byte {pos}."
                            ),
                        ));
                    }
                    return Ok(val);
                }
                Some(CborDecFrame::Tag39 { start_pos }) => {
                    let Value::Str(sid) = val else {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}tag 39 must enclose a text string at byte {start_pos}."
                            ),
                        ));
                    };
                    let name = intern.get_str(sid);
                    let declared_in_cfg = ctx.cfg().constants.iter().any(|b| match b {
                        eistla_ir::ConstBinding::Assign {
                            value: eistla_ir::CfgValue::ModelValue(mv),
                            ..
                        } => mv == &name,
                        eistla_ir::ConstBinding::Assign {
                            value: eistla_ir::CfgValue::Set(items),
                            ..
                        } => items.iter().any(
                            |it| matches!(it, eistla_ir::CfgValue::ModelValue(mv) if mv == &name),
                        ),
                        _ => false,
                    });
                    let aid = if let Some(existing) = intern.lookup_atom(&name) {
                        existing
                    } else if declared_in_cfg {
                        intern.intern_atom(&name)
                    } else {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}the model value {name} is not defined in the model at byte {start_pos}. Declare it in the .cfg or create it with TLCExt!TLCModelValue(\"{name}\")."
                            ),
                        ));
                    };
                    result = Some(CborDecoded::other(Value::Atom(aid)));
                    continue;
                }
                Some(CborDecFrame::Tag258 { start_pos }) => {
                    let Value::Seq(items) = val else {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}tag 258 must enclose an array at byte {start_pos}."
                            ),
                        ));
                    };
                    if !decoded.is_array {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}tag 258 must enclose an array at byte {start_pos}."
                            ),
                        ));
                    }
                    // Validate pairwise comparability and duplicates in TLC order.
                    let mut checked: Vec<Value> = Vec::with_capacity(items.len());
                    for el in items.iter() {
                        for existing in &checked {
                            match cbor_tla_cmp(existing, el) {
                                Ok(std::cmp::Ordering::Equal) => {
                                    return Err(eval_err(
                                        span,
                                        format!(
                                            "{err_prefix}the element {} occurs twice at byte {start_pos}.",
                                            el.format_tla(intern)
                                        ),
                                    ));
                                }
                                Ok(_) => {}
                                Err(()) => {
                                    return Err(eval_err(
                                        span,
                                        format!(
                                            "{err_prefix}TLC cannot compare the elements {} and {} at byte {start_pos}.",
                                            existing.format_tla(intern),
                                            el.format_tla(intern)
                                        ),
                                    ));
                                }
                            }
                        }
                        checked.push(el.clone());
                    }
                    result = Some(CborDecoded::other(Value::make_set(checked, span)?));
                    continue;
                }
                Some(CborDecFrame::Tag33000 { start_pos }) => {
                    if !decoded.is_array || !decoded.all_pair_arrays {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}tag 33000 must enclose an array of [key, value] arrays at byte {start_pos}."
                            ),
                        ));
                    }
                    let Value::Seq(items) = val else {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}tag 33000 must enclose an array of [key, value] arrays at byte {start_pos}."
                            ),
                        ));
                    };
                    let mut pairs: Vec<(Value, Value)> = Vec::with_capacity(items.len());
                    for el in items.iter() {
                        let Value::Seq(kv) = el else {
                            return Err(eval_err(
                                span,
                                format!(
                                    "{err_prefix}tag 33000 must enclose an array of [key, value] arrays at byte {start_pos}."
                                ),
                            ));
                        };
                        if kv.len() != 2 {
                            return Err(eval_err(
                                span,
                                format!(
                                    "{err_prefix}tag 33000 must enclose an array of [key, value] arrays at byte {start_pos}."
                                ),
                            ));
                        }
                        let k = &kv[0];
                        let v = &kv[1];
                        for (ek, _) in &pairs {
                            match cbor_tla_cmp(ek, k) {
                                Ok(std::cmp::Ordering::Equal) => {
                                    return Err(eval_err(
                                        span,
                                        format!(
                                            "{err_prefix}the key {} occurs twice at byte {start_pos}.",
                                            k.format_tla(intern)
                                        ),
                                    ));
                                }
                                Ok(_) => {}
                                Err(()) => {
                                    return Err(eval_err(
                                        span,
                                        format!(
                                            "{err_prefix}TLC cannot compare the keys {} and {} at byte {start_pos}.",
                                            ek.format_tla(intern),
                                            k.format_tla(intern)
                                        ),
                                    ));
                                }
                            }
                        }
                        pairs.push((k.clone(), v.clone()));
                    }
                    result = Some(CborDecoded::other(Value::make_func(pairs, span)?));
                    continue;
                }
                Some(CborDecFrame::Array {
                    start_pos,
                    total,
                    mut items,
                    mut all_pair_arrays,
                    mut reserved_added,
                }) => {
                    all_pair_arrays &=
                        decoded.is_array && matches!(&val, Value::Seq(kv) if kv.len() == 2);
                    items.push(val);
                    if items.len() == total {
                        total_reserved -= reserved_added;
                        result = Some(CborDecoded {
                            val: Value::Seq(Arc::from(items)),
                            is_array: true,
                            all_pair_arrays,
                        });
                        continue;
                    }
                    // Consumed 1 item, release 1 byte from reservation.
                    if reserved_added > 0 {
                        total_reserved -= 1;
                        reserved_added -= 1;
                    }
                    frames.push(CborDecFrame::Array {
                        start_pos,
                        total,
                        items,
                        all_pair_arrays,
                        reserved_added,
                    });
                }
                Some(CborDecFrame::Map {
                    start_pos,
                    total_pairs,
                    mut items,
                    mut reserved_added,
                }) => {
                    items.push(val);
                    if items.len() == total_pairs * 2 {
                        total_reserved -= reserved_added;
                        let mut pairs: Vec<(Value, Value)> = Vec::with_capacity(total_pairs);
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            for (ek, _) in &pairs {
                                match cbor_tla_cmp(ek, &k) {
                                    Ok(std::cmp::Ordering::Equal) => {
                                        return Err(eval_err(
                                            span,
                                            format!(
                                                "{err_prefix}the key {} occurs twice at byte {start_pos}.",
                                                k.format_tla(intern)
                                            ),
                                        ));
                                    }
                                    Ok(_) => {}
                                    Err(()) => {
                                        return Err(eval_err(
                                            span,
                                            format!(
                                                "{err_prefix}TLC cannot compare the keys {} and {} at byte {start_pos}.",
                                                ek.format_tla(intern),
                                                k.format_tla(intern)
                                            ),
                                        ));
                                    }
                                }
                            }
                            pairs.push((k, v));
                        }
                        result = Some(CborDecoded::other(Value::make_func(pairs, span)?));
                        continue;
                    }
                    if reserved_added > 0 {
                        total_reserved -= 1;
                        reserved_added -= 1;
                    }
                    frames.push(CborDecFrame::Map {
                        start_pos,
                        total_pairs,
                        items,
                        reserved_added,
                    });
                }
            }
        }

        // Decode next CBOR item at `pos`.
        let start_pos = pos;
        let (major, ai, arg) = cbor_read_head(bytes, &mut pos, start_pos, err_prefix, span)?;
        match major {
            0 => {
                if arg > i32::MAX as u64 {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}the integer {arg} is outside TLC's range -2147483648..2147483647 at byte {start_pos}."
                        ),
                    ));
                }
                #[allow(clippy::cast_possible_wrap)]
                {
                    result = Some(CborDecoded::other(Value::Int(arg as i64)));
                }
            }
            1 => {
                let val_i128 = -1i128 - i128::from(arg);
                if val_i128 < i128::from(i32::MIN) {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}the integer {val_i128} is outside TLC's range -2147483648..2147483647 at byte {start_pos}."
                        ),
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                {
                    result = Some(CborDecoded::other(Value::Int(val_i128 as i64)));
                }
            }
            2 => {
                return Err(eval_err(
                    span,
                    format!(
                        "{err_prefix}a byte string has no TLA+ counterpart at byte {start_pos}."
                    ),
                ));
            }
            3 => {
                let len = usize::try_from(arg).unwrap_or(usize::MAX);
                let available = bytes
                    .len()
                    .saturating_sub(pos)
                    .saturating_sub(total_reserved);
                if len > available {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                        ),
                    ));
                }
                let raw = &bytes[pos..pos + len];
                pos += len;
                let s = std::str::from_utf8(raw).map_err(|_| {
                    eval_err(
                        span,
                        format!(
                            "{err_prefix}a text string is not valid UTF-8 at byte {start_pos}."
                        ),
                    )
                })?;
                result = Some(CborDecoded::other(Value::Str(intern.intern_str(s))));
            }
            4 => {
                let len = usize::try_from(arg).unwrap_or(usize::MAX);
                if len == 0 {
                    result = Some(CborDecoded {
                        val: Value::empty_seq(),
                        is_array: true,
                        all_pair_arrays: true,
                    });
                } else {
                    let available = bytes
                        .len()
                        .saturating_sub(pos)
                        .saturating_sub(total_reserved);
                    if len > available {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                            ),
                        ));
                    }
                    let reserve = len - 1;
                    total_reserved += reserve;
                    frames.push(CborDecFrame::Array {
                        start_pos,
                        total: len,
                        items: Vec::with_capacity(len),
                        all_pair_arrays: true,
                        reserved_added: reserve,
                    });
                }
            }
            5 => {
                let pairs = usize::try_from(arg).unwrap_or(usize::MAX);
                if pairs == 0 {
                    result = Some(CborDecoded::other(Value::empty_seq()));
                } else {
                    let needed = pairs.saturating_mul(2);
                    let available = bytes
                        .len()
                        .saturating_sub(pos)
                        .saturating_sub(total_reserved);
                    if needed > available {
                        return Err(eval_err(
                            span,
                            format!(
                                "{err_prefix}the input ends inside a CBOR data item at byte {start_pos}."
                            ),
                        ));
                    }
                    let reserve = needed - 1;
                    total_reserved += reserve;
                    frames.push(CborDecFrame::Map {
                        start_pos,
                        total_pairs: pairs,
                        items: Vec::with_capacity(needed),
                        reserved_added: reserve,
                    });
                }
            }
            6 => match arg {
                39 => frames.push(CborDecFrame::Tag39 { start_pos }),
                258 => frames.push(CborDecFrame::Tag258 { start_pos }),
                33000 => frames.push(CborDecFrame::Tag33000 { start_pos }),
                other => {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}tag {other} has no TLA+ counterpart at byte {start_pos}."
                        ),
                    ));
                }
            },
            7 => match ai {
                20 => result = Some(CborDecoded::other(Value::Bool(false))),
                21 => result = Some(CborDecoded::other(Value::Bool(true))),
                22 => {
                    return Err(eval_err(
                        span,
                        format!("{err_prefix}null has no TLA+ counterpart at byte {start_pos}."),
                    ));
                }
                23 => {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}undefined has no TLA+ counterpart at byte {start_pos}."
                        ),
                    ));
                }
                25..=27 => {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}TLC cannot represent a floating-point number at byte {start_pos}."
                        ),
                    ));
                }
                _ => {
                    return Err(eval_err(
                        span,
                        format!(
                            "{err_prefix}a CBOR simple value has no TLA+ counterpart at byte {start_pos}."
                        ),
                    ));
                }
            },
            _ => unreachable!(),
        }
    }
}

/// `CBOR!FromCBOR(bytes)`.
pub(crate) fn from_cbor(ctx: &dyn EvalContext, val: &Value, span: Span) -> EvalResult<Value> {
    let intern = ctx.intern();
    let bad_arg = || {
        type_err(
            span,
            format!(
                "The argument of FromCBOR should be a sequence of integers in 0..255, but instead it is:\n{}",
                val.format_tla(intern)
            ),
        )
    };
    let items: &[Value] = match val {
        Value::Seq(items) => items.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => return Err(bad_arg()),
    };
    let mut bytes = Vec::with_capacity(items.len());
    for item in items {
        let Value::Int(b) = *item else {
            return Err(bad_arg());
        };
        let Ok(byte) = u8::try_from(b) else {
            return Err(bad_arg());
        };
        bytes.push(byte);
    }
    cbor_decode_bytes(&bytes, ctx, "FromCBOR: ", span)
}

/// `CBOR!CBORSerialize(path, value)`.
pub(crate) fn cbor_serialize(
    path_val: &Value,
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The first argument of CBORSerialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    // Encode FIRST so an invalid value never touches or creates the file.
    let bytes = cbor_encode_bytes(val, intern, "CBORSerialize", span)?;
    let path = Path::new(&path_str);
    ensure_parent_dir(path, span, "CBORSerialize")?;
    std::fs::write(path, bytes).map_err(|e| {
        eval_err(
            span,
            format!("CBORSerialize failed to write {path_str}: {e}"),
        )
    })?;
    Ok(Value::Bool(true))
}

/// `CBOR!CBORDeserialize(path)`.
pub(crate) fn cbor_deserialize(
    ctx: &dyn EvalContext,
    path_val: &Value,
    span: Span,
) -> EvalResult<Value> {
    let intern = ctx.intern();
    let path_str = as_str(
        path_val,
        intern,
        span,
        &format!(
            "The argument of CBORDeserialize should be a string, but instead it is:\n{}",
            path_val.format_tla(intern)
        ),
    )?;
    let bytes = match std::fs::read(&path_str) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(eval_err(
                span,
                format!("CBORDeserialize could not read {path_str}: the file does not exist."),
            ));
        }
        Err(e) => {
            return Err(eval_err(
                span,
                format!("CBORDeserialize could not read {path_str}: {e}"),
            ));
        }
    };
    let prefix = format!("CBORDeserialize could not read {path_str}: ");
    cbor_decode_bytes(&bytes, ctx, &prefix, span)
}

// ============================================================================
// IOUtils (#11.17)
// ============================================================================

fn format_printf_template(
    tmpl: &str,
    params: &[Value],
    intern: &InternTable,
    quote_strings: bool,
    span: Span,
) -> EvalResult<String> {
    let bytes = tmpl.as_bytes();
    let mut out = String::with_capacity(tmpl.len());
    let mut i = 0usize;
    let mut seq_idx = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            let tail = std::str::from_utf8(&bytes[i..])
                .map_err(|_| eval_err(span, "Invalid UTF-8 in format template"))?;
            let ch = tail.chars().next().expect("non-empty tail");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
            out.push('%');
            i += 2;
            continue;
        }
        // Parse optional `<n>$` followed by conversion specifier (`s`, `d`, etc.).
        let mut j = i + 1;
        let mut arg_idx: Option<usize> = None;
        let digit_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > digit_start && j < bytes.len() && bytes[j] == b'$' {
            let num_str = std::str::from_utf8(&bytes[digit_start..j]).unwrap_or("0");
            let one_based = num_str.parse::<usize>().unwrap_or(0);
            if one_based == 0 {
                return Err(eval_err(span, "Format placeholder index must be >= 1"));
            }
            arg_idx = Some(one_based - 1);
            j += 1;
        } else {
            j = i + 1;
        }
        // Skip optional flags/width/precision before conversion char.
        while j < bytes.len()
            && (bytes[j].is_ascii_digit()
                || matches!(bytes[j], b'-' | b'+' | b' ' | b'#' | b'0' | b'.'))
        {
            j += 1;
        }
        let Some(&conv) = bytes.get(j) else {
            return Err(eval_err(span, "Incomplete format specifier in template"));
        };
        if !matches!(conv, b's' | b'd' | b'i' | b'x' | b'X' | b'o') {
            return Err(eval_err(
                span,
                format!("Unsupported format specifier '%{}'", conv as char),
            ));
        }
        let idx = if let Some(pos) = arg_idx {
            pos
        } else {
            let cur = seq_idx;
            seq_idx += 1;
            cur
        };
        let Some(val) = params.get(idx) else {
            return Err(eval_err(
                span,
                format!("Missing format parameter {} for template", idx + 1),
            ));
        };
        let rendered = if quote_strings {
            val.format_tla(intern)
        } else {
            match val {
                Value::Str(sid) => intern.get_str(*sid),
                other => other.format_tla(intern),
            }
        };
        out.push_str(&rendered);
        i = j + 1;
    }
    Ok(out)
}

fn value_to_exec_env_pairs(
    env_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Vec<(String, String)>> {
    let val_to_str = |v: &Value| -> String {
        match v {
            Value::Str(sid) => intern.get_str(*sid),
            other => other.format_tla(intern),
        }
    };
    match env_val {
        Value::Record(fields) => Ok(fields
            .iter()
            .map(|(k, v)| (intern.get_str(*k), val_to_str(v)))
            .collect()),
        Value::Func(entries) => Ok(entries
            .iter()
            .map(|(k, v)| (val_to_str(k), val_to_str(v)))
            .collect()),
        Value::AtomFunc(entries) => Ok(entries
            .iter()
            .map(|(k, v)| (intern.get_atom(*k), val_to_str(v)))
            .collect()),
        Value::LazyFunc(_) => {
            let canon = env_val.to_canonical_func(span)?;
            value_to_exec_env_pairs(&canon, intern, span)
        }
        Value::Set(_) | Value::LazySet(_) => {
            let elems = env_val.enumerate_at(span)?;
            let mut out = Vec::with_capacity(elems.len());
            for el in elems {
                let Value::Seq(kv) = el else {
                    return Err(type_err(
                        span,
                        "IOEnvExec env set elements must be pairs <<k, v>>",
                    ));
                };
                if kv.len() != 2 {
                    return Err(type_err(span, "IOEnvExec env set pairs must have length 2"));
                }
                out.push((val_to_str(&kv[0]), val_to_str(&kv[1])));
            }
            Ok(out)
        }
        Value::Seq(items) if items.is_empty() => Ok(Vec::new()),
        _ => Err(type_err(
            span,
            "IOEnvExec env must be a record, function, or set of pairs",
        )),
    }
}

fn run_exec_cmd(
    cmd_args: &[String],
    env_pairs: Option<&[(String, String)]>,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    if cmd_args.is_empty() {
        return Err(eval_err(span, "IOExec command sequence must not be empty"));
    }
    let mut cmd = Command::new(&cmd_args[0]);
    cmd.args(&cmd_args[1..]);
    if let Some(pairs) = env_pairs {
        for (k, v) in pairs {
            cmd.env(k, v);
        }
    }
    let (exit_code, stdout, stderr) = match cmd.output() {
        Ok(out) => (
            i64::from(out.status.code().unwrap_or(-1)),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ),
        Err(e) => (1i64, String::new(), e.to_string()),
    };
    Value::make_func(
        vec![
            (
                Value::Str(intern.intern_str("exitValue")),
                Value::Int(exit_code),
            ),
            (
                Value::Str(intern.intern_str("stdout")),
                Value::Str(intern.intern_str(&stdout)),
            ),
            (
                Value::Str(intern.intern_str("stderr")),
                Value::Str(intern.intern_str(&stderr)),
            ),
        ],
        span,
    )
}

fn extract_cmd_strings(
    val: &Value,
    intern: &InternTable,
    span: Span,
    op_name: &str,
) -> EvalResult<Vec<String>> {
    let items: &[Value] = match val {
        Value::Seq(items) => items.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => {
            return Err(type_err(
                span,
                format!("{op_name} command must be a sequence of strings"),
            ));
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(as_str(
            item,
            intern,
            span,
            &format!("{op_name} command elements must be strings"),
        )?);
    }
    Ok(out)
}

/// `IOUtils!IOExec(command)`.
pub(crate) fn io_exec(cmd_val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let args = extract_cmd_strings(cmd_val, intern, span, "IOExec")?;
    run_exec_cmd(&args, None, intern, span)
}

/// `IOUtils!IOEnvExec(env, command)`.
pub(crate) fn io_env_exec(
    env_val: &Value,
    cmd_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let env_pairs = value_to_exec_env_pairs(env_val, intern, span)?;
    let args = extract_cmd_strings(cmd_val, intern, span, "IOEnvExec")?;
    run_exec_cmd(&args, Some(&env_pairs), intern, span)
}

/// `IOUtils!IOExecTemplate(template, params)`.
pub(crate) fn io_exec_template(
    tmpl_val: &Value,
    params_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let tmpl = extract_cmd_strings(tmpl_val, intern, span, "IOExecTemplate")?;
    let params: &[Value] = match params_val {
        Value::Seq(params) => params.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => {
            return Err(type_err(
                span,
                "IOExecTemplate parameters must be a sequence",
            ));
        }
    };
    let mut cmd_args = Vec::with_capacity(tmpl.len());
    for part in &tmpl {
        cmd_args.push(format_printf_template(part, params, intern, false, span)?);
    }
    run_exec_cmd(&cmd_args, None, intern, span)
}

/// `IOUtils!IOEnvExecTemplate(env, template, params)`.
pub(crate) fn io_env_exec_template(
    env_val: &Value,
    tmpl_val: &Value,
    params_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let env_pairs = value_to_exec_env_pairs(env_val, intern, span)?;
    let tmpl = extract_cmd_strings(tmpl_val, intern, span, "IOEnvExecTemplate")?;
    let params: &[Value] = match params_val {
        Value::Seq(params) => params.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => {
            return Err(type_err(
                span,
                "IOEnvExecTemplate parameters must be a sequence",
            ));
        }
    };
    let mut cmd_args = Vec::with_capacity(tmpl.len());
    for part in &tmpl {
        cmd_args.push(format_printf_template(part, params, intern, false, span)?);
    }
    run_exec_cmd(&cmd_args, Some(&env_pairs), intern, span)
}

/// `IOUtils!IOEnv`.
pub(crate) fn io_env(intern: &InternTable, span: Span) -> EvalResult<Value> {
    let mut entries = Vec::new();
    for (k, v) in std::env::vars() {
        entries.push((
            Value::Str(intern.intern_str(&k)),
            Value::Str(intern.intern_str(&v)),
        ));
    }
    Value::make_func(entries, span)
}

/// `IOUtils!atoi(str)`.
pub(crate) fn atoi(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let Value::Str(sid) = val else {
        return Err(type_err(
            span,
            format!(
                "The argument of atoi should be a string, but instead it is:\n{}",
                val.format_tla(intern)
            ),
        ));
    };
    let s = intern.get_str(*sid);
    if s.is_empty() {
        return Err(type_err(
            span,
            format!(
                "The argument of atoi should be a string, but instead it is:\n{}",
                val.format_tla(intern)
            ),
        ));
    }
    let parsed = s.parse::<i64>().map_err(|_| {
        type_err(
            span,
            format!(
                "The argument of atoi should be a string, but instead it is:\n{}",
                val.format_tla(intern)
            ),
        )
    })?;
    Ok(Value::Int(parsed))
}

// Clean-room self-contained binary serializer for `IOSerialize` / `IODeserialize`.
const IO_MAGIC: &[u8; 4] = b"EIO1";

fn encode_io_value(
    val: &Value,
    intern: &InternTable,
    out: &mut Vec<u8>,
    span: Span,
) -> EvalResult<()> {
    enum Work {
        Val(Value),
    }
    let mut stack = vec![Work::Val(val.clone())];
    while let Some(Work::Val(v)) = stack.pop() {
        match v {
            Value::Bool(b) => {
                out.push(0x01);
                out.push(u8::from(b));
            }
            Value::Int(n) => {
                out.push(0x02);
                out.extend_from_slice(&n.to_le_bytes());
            }
            Value::Real(num, den) => {
                out.push(0x03);
                out.extend_from_slice(&num.to_le_bytes());
                out.extend_from_slice(&den.to_le_bytes());
            }
            Value::Infinity(neg) => {
                out.push(0x04);
                out.push(u8::from(neg));
            }
            Value::Str(sid) => {
                out.push(0x05);
                let units = intern.get_str_utf16(sid);
                let len = u32::try_from(units.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for u in units {
                    out.extend_from_slice(&u.to_le_bytes());
                }
            }
            Value::Atom(aid) => {
                out.push(0x06);
                let name = intern.get_atom(aid);
                let len = u32::try_from(name.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(name.as_bytes());
            }
            Value::Seq(items) => {
                out.push(0x07);
                let len = u32::try_from(items.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for it in items.iter().rev() {
                    stack.push(Work::Val(it.clone()));
                }
            }
            Value::Set(_) | Value::AtomSet(_) | Value::IntRange(_, _) | Value::LazySet(_) => {
                let elems = v.enumerate_at(span)?;
                out.push(0x08);
                let len = u32::try_from(elems.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for it in elems.into_iter().rev() {
                    stack.push(Work::Val(it));
                }
            }
            Value::Record(fields) => {
                out.push(0x09);
                let len = u32::try_from(fields.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for (k, val) in fields.iter().rev() {
                    stack.push(Work::Val(val.clone()));
                    stack.push(Work::Val(Value::Str(*k)));
                }
            }
            Value::AtomFunc(entries) => {
                out.push(0x09);
                let len = u32::try_from(entries.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for (k, val) in entries.iter().rev() {
                    stack.push(Work::Val(val.clone()));
                    stack.push(Work::Val(Value::Atom(*k)));
                }
            }
            Value::Func(entries) => {
                out.push(0x09);
                let len = u32::try_from(entries.len()).unwrap_or(u32::MAX);
                out.extend_from_slice(&len.to_le_bytes());
                for (k, val) in entries.iter().rev() {
                    stack.push(Work::Val(val.clone()));
                    stack.push(Work::Val(k.clone()));
                }
            }
            Value::LazyFunc(_) => {
                let canon = v.to_canonical_func(span)?;
                stack.push(Work::Val(canon));
            }
        }
    }
    Ok(())
}

fn rle_compress(input: &[u8]) -> Vec<u8> {
    // Simple clean-room PackBits-style RLE: [0..=127]: (len+1) literal bytes; [128..=255]: (257-b) repeats of next byte.
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        let mut run = 1usize;
        while i + run < input.len() && run < 128 && input[i + run] == input[i] {
            run += 1;
        }
        if run >= 3 {
            #[allow(clippy::cast_possible_truncation)]
            out.push((257 - run) as u8);
            out.push(input[i]);
            i += run;
        } else {
            let lit_start = i;
            let mut lit_len = 0usize;
            while i < input.len() && lit_len < 128 {
                let mut next_run = 1usize;
                while i + next_run < input.len() && next_run < 3 && input[i + next_run] == input[i]
                {
                    next_run += 1;
                }
                if next_run >= 3 && lit_len > 0 {
                    break;
                }
                i += 1;
                lit_len += 1;
            }
            #[allow(clippy::cast_possible_truncation)]
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&input[lit_start..lit_start + lit_len]);
        }
    }
    out
}

fn rle_decompress(input: &[u8], span: Span) -> EvalResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < input.len() {
        let hdr = input[i];
        i += 1;
        if hdr <= 127 {
            let len = usize::from(hdr) + 1;
            let Some(slice) = input.get(i..i + len) else {
                return Err(eval_err(span, "Corrupt compressed IODeserialize stream"));
            };
            out.extend_from_slice(slice);
            i += len;
        } else {
            let rep = 257usize - usize::from(hdr);
            let Some(&b) = input.get(i) else {
                return Err(eval_err(span, "Corrupt compressed IODeserialize stream"));
            };
            i += 1;
            out.resize(out.len() + rep, b);
        }
    }
    Ok(out)
}

fn decode_io_value(
    bytes: &[u8],
    pos: &mut usize,
    intern: &InternTable,
    span: Span,
    depth: usize,
) -> EvalResult<Value> {
    if depth > 1024 {
        return Err(eval_err(span, "IODeserialize nesting depth exceeded"));
    }
    let Some(&tag) = bytes.get(*pos) else {
        return Err(eval_err(span, "Unexpected EOF in IODeserialize"));
    };
    *pos += 1;
    let take = |pos: &mut usize, n: usize| -> EvalResult<&[u8]> {
        let s = bytes
            .get(*pos..*pos + n)
            .ok_or_else(|| eval_err(span, "Unexpected EOF in IODeserialize"))?;
        *pos += n;
        Ok(s)
    };
    match tag {
        0x01 => Ok(Value::Bool(take(pos, 1)?[0] != 0)),
        0x02 => {
            let b = take(pos, 8)?;
            Ok(Value::Int(i64::from_le_bytes(b.try_into().unwrap())))
        }
        0x03 => {
            let n = i64::from_le_bytes(take(pos, 8)?.try_into().unwrap());
            let d = i64::from_le_bytes(take(pos, 8)?.try_into().unwrap());
            Value::make_rational(i128::from(n), i128::from(d), span)
        }
        0x04 => Ok(Value::Infinity(take(pos, 1)?[0] != 0)),
        0x05 => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let mut units = Vec::with_capacity(len);
            for _ in 0..len {
                let u = u16::from_le_bytes(take(pos, 2)?.try_into().unwrap());
                units.push(u);
            }
            Ok(Value::Str(intern.intern_utf16_raw(&units)))
        }
        0x06 => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let raw = take(pos, len)?;
            let name = std::str::from_utf8(raw)
                .map_err(|_| eval_err(span, "Invalid UTF-8 atom in IODeserialize"))?;
            Ok(Value::Atom(intern.intern_atom(name)))
        }
        0x07 => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(decode_io_value(bytes, pos, intern, span, depth + 1)?);
            }
            Ok(Value::Seq(Arc::from(items)))
        }
        0x08 => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(decode_io_value(bytes, pos, intern, span, depth + 1)?);
            }
            Value::make_set(items, span)
        }
        0x09 => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let mut pairs = Vec::with_capacity(len);
            for _ in 0..len {
                let k = decode_io_value(bytes, pos, intern, span, depth + 1)?;
                let v = decode_io_value(bytes, pos, intern, span, depth + 1)?;
                pairs.push((k, v));
            }
            Value::make_func(pairs, span)
        }
        other => Err(eval_err(
            span,
            format!("Invalid IODeserialize tag 0x{other:02x}"),
        )),
    }
}

/// `IOUtils!IOSerialize(val, path, compress)`.
pub(crate) fn io_serialize(
    val: &Value,
    path_val: &Value,
    compress_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        "IOSerialize second argument must be a string path",
    )?;
    let Value::Bool(compress) = *compress_val else {
        return Err(type_err(
            span,
            "IOSerialize third argument must be a BOOLEAN",
        ));
    };
    let mut payload = Vec::new();
    encode_io_value(val, intern, &mut payload, span)?;
    let mut file_bytes = Vec::with_capacity(5 + payload.len());
    file_bytes.extend_from_slice(IO_MAGIC);
    if compress {
        file_bytes.push(1);
        file_bytes.extend_from_slice(&rle_compress(&payload));
    } else {
        file_bytes.push(0);
        file_bytes.extend_from_slice(&payload);
    }
    let path = Path::new(&path_str);
    ensure_parent_dir(path, span, "IOSerialize")?;
    std::fs::write(path, file_bytes)
        .map_err(|e| eval_err(span, format!("IOSerialize failed to write {path_str}: {e}")))?;
    Ok(Value::Bool(true))
}

/// `IOUtils!IODeserialize(path, compressed)`.
pub(crate) fn io_deserialize(
    path_val: &Value,
    compress_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let path_str = as_str(
        path_val,
        intern,
        span,
        "IODeserialize first argument must be a string path",
    )?;
    let Value::Bool(_compressed) = *compress_val else {
        return Err(type_err(
            span,
            "IODeserialize second argument must be a BOOLEAN",
        ));
    };
    let raw = std::fs::read(&path_str).map_err(|e| {
        eval_err(
            span,
            format!("IODeserialize failed to read {path_str}: {e}"),
        )
    })?;
    if raw.len() >= 5 && &raw[..4] == IO_MAGIC {
        let payload = if raw[4] == 1 {
            rle_decompress(&raw[5..], span)?
        } else {
            raw[5..].to_vec()
        };
        let mut pos = 0usize;
        return decode_io_value(&payload, &mut pos, intern, span, 0);
    }
    if let Some(val) = decode_tlc_vos_value(&raw, intern, span)? {
        return Ok(val);
    }
    Err(eval_err(
        span,
        format!("IODeserialize: unsupported or corrupt file format in {path_str}"),
    ))
}

fn decode_tlc_vos_value(raw: &[u8], intern: &InternTable, span: Span) -> EvalResult<Option<Value>> {
    match raw.first().copied() {
        Some(0x00) if raw.len() == 2 => Ok(Some(Value::Bool(raw[1] != 0))),
        Some(0x01) if raw.len() == 5 => {
            let n = i32::from_be_bytes(raw[1..5].try_into().unwrap());
            Ok(Some(Value::Int(i64::from(n))))
        }
        Some(0x03) if raw.len() >= 13 && raw[1..5] == [0xff, 0xff, 0xff, 0xff] => {
            let len_u64 = u64::from_be_bytes(raw[5..13].try_into().unwrap());
            let Ok(len) = usize::try_from(len_u64) else {
                return Ok(None);
            };
            if 13usize.checked_add(len) != Some(raw.len()) {
                return Ok(None);
            }
            let s = std::str::from_utf8(&raw[13..])
                .map_err(|_| eval_err(span, "IODeserialize: invalid UTF-8 string in .vos"))?;
            Ok(Some(Value::Str(intern.intern_str(s))))
        }
        _ => Ok(None),
    }
}

fn status_record(
    exit_value: i64,
    stdout: &str,
    stderr: &str,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    Value::make_func(
        vec![
            (
                Value::Str(intern.intern_str("exitValue")),
                Value::Int(exit_value),
            ),
            (
                Value::Str(intern.intern_str("stdout")),
                Value::Str(intern.intern_str(stdout)),
            ),
            (
                Value::Str(intern.intern_str("stderr")),
                Value::Str(intern.intern_str(stderr)),
            ),
        ],
        span,
    )
}

fn opt_str_field(opts: &Value, field: &str, intern: &InternTable, span: Span) -> Option<String> {
    if matches!(opts, Value::Seq(s) if s.is_empty())
        || matches!(opts, Value::Func(e) if e.is_empty())
    {
        return None;
    }
    let key = Value::Str(intern.intern_str(field));
    if let Ok(Value::Str(sid)) = opts.apply(&key, span) {
        Some(intern.get_str(sid))
    } else {
        None
    }
}

/// `IOUtils!Serialize(val, dest, options)`.
pub(crate) fn serialize_with_opts(
    val: &Value,
    dest_val: &Value,
    opts: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let dest = as_str(dest_val, intern, span, "Serialize dest must be a string")?;
    let format = opt_str_field(opts, "format", intern, span).unwrap_or_else(|| "TXT".to_owned());
    if format != "TXT" {
        return status_record(
            1,
            "",
            &format!("Unsupported Serialize format: {format}"),
            intern,
            span,
        );
    }
    let charset =
        opt_str_field(opts, "charset", intern, span).unwrap_or_else(|| "UTF-8".to_owned());
    let text = match val {
        Value::Str(sid) => intern.get_str(*sid),
        other => other.format_tla(intern),
    };
    let bytes: Vec<u8> = if charset.eq_ignore_ascii_case("ISO-8859-1") {
        text.chars()
            .map(|c| u8::try_from(u32::from(c)).unwrap_or(b'?'))
            .collect()
    } else {
        text.into_bytes()
    };
    let append = match opts.apply(&Value::Str(intern.intern_str("openOptions")), span) {
        Ok(Value::Seq(items)) => items
            .iter()
            .any(|v| matches!(v, Value::Str(sid) if intern.get_str(*sid) == "APPEND")),
        _ => false,
    };
    let path = Path::new(&dest);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return status_record(1, "", &e.to_string(), intern, span);
    }
    let res = if append {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(&bytes))
    } else {
        std::fs::write(path, &bytes)
    };
    match res {
        Ok(()) => status_record(0, "", "", intern, span),
        Err(e) => status_record(1, "", &e.to_string(), intern, span),
    }
}

/// `IOUtils!Deserialize(src, options)`.
pub(crate) fn deserialize_with_opts(
    src_val: &Value,
    opts: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let src = as_str(src_val, intern, span, "Deserialize src must be a string")?;
    let format = opt_str_field(opts, "format", intern, span).unwrap_or_else(|| "TXT".to_owned());
    if format != "TXT" {
        return status_record(
            1,
            "",
            &format!("Unsupported Deserialize format: {format}"),
            intern,
            span,
        );
    }
    let charset =
        opt_str_field(opts, "charset", intern, span).unwrap_or_else(|| "UTF-8".to_owned());
    match std::fs::read(&src) {
        Ok(bytes) => {
            let text = if charset.eq_ignore_ascii_case("ISO-8859-1") {
                bytes.into_iter().map(char::from).collect()
            } else {
                match String::from_utf8(bytes) {
                    Ok(s) => s,
                    Err(e) => return status_record(1, "", &e.to_string(), intern, span),
                }
            };
            status_record(0, &text, "", intern, span)
        }
        Err(e) => status_record(1, "", &e.to_string(), intern, span),
    }
}

// ============================================================================
// CSV (#11.17)
// ============================================================================

/// `CSV!CSVWrite(template, val, file)`.
pub(crate) fn csv_write(
    tmpl_val: &Value,
    val: &Value,
    file_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let tmpl = as_str(
        tmpl_val,
        intern,
        span,
        "CSVWrite first argument must be a string template",
    )?;
    let file_str = as_str(
        file_val,
        intern,
        span,
        "CSVWrite third argument must be a string file path",
    )?;
    let params: Vec<Value> = match val {
        Value::Seq(items) => items.to_vec(),
        Value::Func(entries) if entries.is_empty() => Vec::new(),
        other => vec![other.clone()],
    };
    let formatted = format_printf_template(&tmpl, &params, intern, true, span)?;
    let path = Path::new(&file_str);
    ensure_parent_dir(path, span, "CSVWrite")?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| eval_err(span, format!("CSVWrite failed to open {file_str}: {e}")))?;
    writeln!(f, "{formatted}")
        .map_err(|e| eval_err(span, format!("CSVWrite failed to write {file_str}: {e}")))?;
    Ok(Value::Bool(true))
}

/// `CSV!CSVWriteRecord(record, delim, headers, file)`.
pub(crate) fn csv_write_record(
    rec_val: &Value,
    delim_val: &Value,
    headers_val: &Value,
    file_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let delim = as_str(
        delim_val,
        intern,
        span,
        "CSVWriteRecord delim must be a string",
    )?;
    let Value::Bool(write_headers) = *headers_val else {
        return Err(type_err(span, "CSVWriteRecord headers must be a BOOLEAN"));
    };
    let file_str = as_str(
        file_val,
        intern,
        span,
        "CSVWriteRecord file must be a string",
    )?;
    let pairs: Vec<(String, String)> = value_to_exec_env_pairs(rec_val, intern, span)?;
    let path = Path::new(&file_str);
    ensure_parent_dir(path, span, "CSVWriteRecord")?;
    let is_empty = std::fs::metadata(path).map_or(true, |m| m.len() == 0);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| {
            eval_err(
                span,
                format!("CSVWriteRecord failed to open {file_str}: {e}"),
            )
        })?;
    if write_headers && is_empty {
        let hdrs: Vec<&str> = pairs.iter().map(|(k, _)| k.as_str()).collect();
        writeln!(f, "{}", hdrs.join(&delim))
            .map_err(|e| eval_err(span, format!("CSVWriteRecord write failed: {e}")))?;
    }
    let vals: Vec<&str> = pairs.iter().map(|(_, v)| v.as_str()).collect();
    writeln!(f, "{}", vals.join(&delim))
        .map_err(|e| eval_err(span, format!("CSVWriteRecord write failed: {e}")))?;
    Ok(Value::Bool(true))
}

/// `CSV!CSVRead(columns, delimiter, file)`.
pub(crate) fn csv_read(
    cols_val: &Value,
    delim_val: &Value,
    file_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let cols: &[Value] = match cols_val {
        Value::Seq(cols) => cols.as_ref(),
        Value::Func(entries) if entries.is_empty() => &[],
        _ => {
            return Err(type_err(
                span,
                "CSVRead first argument must be a sequence of column names",
            ));
        }
    };
    let mut col_names = Vec::with_capacity(cols.len());
    for c in cols {
        col_names.push(as_str(
            c,
            intern,
            span,
            "CSVRead column names must be strings",
        )?);
    }
    let delim = as_str(
        delim_val,
        intern,
        span,
        "CSVRead delimiter must be a string",
    )?;
    let file_str = as_str(file_val, intern, span, "CSVRead file must be a string")?;
    let text = match std::fs::read_to_string(&file_str) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Value::empty_seq()),
        Err(e) => {
            return Err(eval_err(
                span,
                format!("CSVRead failed to read {file_str}: {e}"),
            ));
        }
    };
    let mut rows = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = if delim.is_empty() {
            vec![line]
        } else {
            line.split(&delim).collect()
        };
        let mut rec_entries = Vec::with_capacity(col_names.len());
        for (idx, col) in col_names.iter().enumerate() {
            let cell = fields.get(idx).copied().unwrap_or("");
            rec_entries.push((
                Value::Str(intern.intern_str(col)),
                Value::Str(intern.intern_str(cell)),
            ));
        }
        rows.push(Value::make_func(rec_entries, span)?);
    }
    Ok(Value::Seq(Arc::from(rows)))
}

/// `CSV!CSVRecords(file)`.
pub(crate) fn csv_records(file_val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let file_str = as_str(file_val, intern, span, "CSVRecords file must be a string")?;
    let text = match std::fs::read_to_string(&file_str) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Value::Int(0)),
        Err(e) => {
            return Err(eval_err(
                span,
                format!("CSVRecords failed to read {file_str}: {e}"),
            ));
        }
    };
    let count = text.lines().filter(|l| !l.is_empty()).count();
    Ok(Value::Int(i64::try_from(count).unwrap_or(i64::MAX)))
}

// ============================================================================
// SVG (#11.18)
// ============================================================================

fn escape_svg_text(s: &str) -> String {
    s.replace("<<", "&lt;&lt;").replace(">>", "&gt;&gt;")
}

fn svg_elem_children(val: &Value, span: Span) -> EvalResult<Vec<Value>> {
    match val {
        Value::Seq(items) => Ok(items.to_vec()),
        Value::Func(entries) => Ok(entries.iter().map(|(_, v)| v.clone()).collect()),
        Value::AtomFunc(entries) => Ok(entries.iter().map(|(_, v)| v.clone()).collect()),
        Value::Record(fields) => Ok(fields.iter().map(|(_, v)| v.clone()).collect()),
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            svg_elem_children(&canon, span)
        }
        _ => Err(type_err(
            span,
            "SVGElemToString children must be a sequence or function",
        )),
    }
}

fn svg_elem_attrs(
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Vec<(String, String)>> {
    let val_to_str = |v: &Value| -> String {
        match v {
            Value::Str(sid) => intern.get_str(*sid),
            other => other.format_tla(intern),
        }
    };
    match val {
        Value::Seq(items) if items.is_empty() => Ok(Vec::new()),
        Value::Record(fields) => Ok(fields
            .iter()
            .map(|(k, v)| (intern.get_str(*k).replace('_', "-"), val_to_str(v)))
            .collect()),
        Value::Func(entries) => Ok(entries
            .iter()
            .map(|(k, v)| (val_to_str(k).replace('_', "-"), val_to_str(v)))
            .collect()),
        Value::AtomFunc(entries) => Ok(entries
            .iter()
            .map(|(k, v)| (intern.get_atom(*k).replace('_', "-"), val_to_str(v)))
            .collect()),
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            svg_elem_attrs(&canon, intern, span)
        }
        _ => Err(type_err(
            span,
            "SVGElemToString attrs must be <<>>, record, or function",
        )),
    }
}

/// `SVG!SVGElemToString(elem)`.
pub(crate) fn svg_elem_to_string(
    elem: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    fn render(
        el: &Value,
        intern: &InternTable,
        out: &mut String,
        span: Span,
        depth: usize,
    ) -> EvalResult<()> {
        if depth > 512 {
            return Err(eval_err(span, "SVGElemToString recursion limit exceeded"));
        }
        let name_val = el.apply(&Value::Str(intern.intern_str("name")), span)?;
        let name = as_str(&name_val, intern, span, "SVGElem name must be a string")?;
        let attrs_val = el.apply(&Value::Str(intern.intern_str("attrs")), span)?;
        let attrs = svg_elem_attrs(&attrs_val, intern, span)?;
        let inner_val = el.apply(&Value::Str(intern.intern_str("innerText")), span)?;
        let inner = as_str(
            &inner_val,
            intern,
            span,
            "SVGElem innerText must be a string",
        )?;
        let children_val = el.apply(&Value::Str(intern.intern_str("children")), span)?;
        let children = svg_elem_children(&children_val, span)?;

        out.push('<');
        out.push_str(&name);
        for (k, v) in attrs {
            out.push(' ');
            out.push_str(&k);
            out.push_str("='");
            out.push_str(&v);
            out.push('\'');
        }
        out.push('>');
        if !inner.is_empty() {
            out.push_str(&escape_svg_text(&inner));
        }
        for child in &children {
            render(child, intern, out, span, depth + 1)?;
        }
        out.push_str("</");
        out.push_str(&name);
        out.push('>');
        Ok(())
    }

    let mut out = String::new();
    render(elem, intern, &mut out, span, 0)?;
    Ok(Value::Str(intern.intern_str(&out)))
}

/// `SVG!NodeOfRingNetwork(cx, cy, r, n, m)`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn node_of_ring_network(
    horiz_center_val: &Value,
    vert_center_val: &Value,
    radius_val: &Value,
    idx_val: &Value,
    total_val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let as_i = |v: &Value| -> EvalResult<i64> {
        match *v {
            Value::Int(x) => Ok(x),
            _ => Err(type_err(
                span,
                "NodeOfRingNetwork arguments must be integers",
            )),
        }
    };
    let center_x = as_i(horiz_center_val)? as f64;
    let center_y = as_i(vert_center_val)? as f64;
    let radius = as_i(radius_val)? as f64;
    let step_idx = as_i(idx_val)? as f64;
    let total_nodes = as_i(total_val)?;
    if total_nodes == 0 {
        return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
    }
    let angle = 2.0 * std::f64::consts::PI * step_idx / (total_nodes as f64);
    #[allow(clippy::cast_possible_truncation)]
    let coord_x = (center_x + radius * angle.cos()) as i64;
    #[allow(clippy::cast_possible_truncation)]
    let coord_y = (center_y + radius * angle.sin()) as i64;
    Value::make_func(
        vec![
            (Value::Str(intern.intern_str("x")), Value::Int(coord_x)),
            (Value::Str(intern.intern_str("y")), Value::Int(coord_y)),
        ],
        span,
    )
}

/// `SVG!PointOnLine(from, to, segment)`.
pub(crate) fn point_on_line(
    from_v: &Value,
    to_v: &Value,
    seg_v: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let Value::Int(seg) = *seg_v else {
        return Err(type_err(span, "PointOnLine segment must be an integer"));
    };
    if seg == 0 {
        return Err(EvalError::new(EvalErrorKind::DivisionByZero, span));
    }
    let kx = Value::Str(intern.intern_str("x"));
    let ky = Value::Str(intern.intern_str("y"));
    let get_coord = |rec: &Value, k: &Value| -> EvalResult<i64> {
        match rec.apply(k, span)? {
            Value::Int(v) => Ok(v),
            _ => Err(type_err(
                span,
                "PointOnLine point coordinates must be integers",
            )),
        }
    };
    let fx = get_coord(from_v, &kx)?;
    let fy = get_coord(from_v, &ky)?;
    let tx = get_coord(to_v, &kx)?;
    let ty = get_coord(to_v, &ky)?;
    let dx = tx
        .checked_sub(fx)
        .ok_or_else(|| eval_err(span, "Integer overflow in PointOnLine"))?;
    let dy = ty
        .checked_sub(fy)
        .ok_or_else(|| eval_err(span, "Integer overflow in PointOnLine"))?;
    let qx = crate::eval::floor_div(dx, seg, span)?;
    let qy = crate::eval::floor_div(dy, seg, span)?;
    let x = fx
        .checked_add(qx)
        .ok_or_else(|| eval_err(span, "Integer overflow in PointOnLine"))?;
    let y = fy
        .checked_add(qy)
        .ok_or_else(|| eval_err(span, "Integer overflow in PointOnLine"))?;
    Value::make_func(vec![(kx, Value::Int(x)), (ky, Value::Int(y))], span)
}

fn dfs_dag_break_cycles(
    u: usize,
    adj: &[Vec<usize>],
    dag_adj: &mut [Vec<usize>],
    state: &mut [u8],
) {
    state[u] = 1;
    for &v in &adj[u] {
        if state[v] == 0 {
            dag_adj[u].push(v);
            dfs_dag_break_cycles(v, adj, dag_adj, state);
        } else if state[v] == 2 {
            dag_adj[u].push(v);
        }
    }
    state[u] = 2;
}

/// `SVG!NodesOfDirectedMultiGraph(nodes, edges, options)`: clean-room Sugiyama/layered DAG layout.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub(crate) fn nodes_of_directed_multi_graph(
    nodes_v: &Value,
    edges_v: &Value,
    opts_v: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let nodes = nodes_v.enumerate_at(span)?;
    let edges = edges_v.enumerate_at(span)?;
    let n = nodes.len();
    if n == 0 {
        return Ok(Value::empty_seq());
    }

    let opt_i64 = |name: &str, default: i64| -> i64 {
        if matches!(opts_v, Value::Seq(s) if s.is_empty())
            || matches!(opts_v, Value::Func(e) if e.is_empty())
        {
            return default;
        }
        let k = Value::Str(intern.intern_str(name));
        match opts_v.apply(&k, span) {
            Ok(Value::Int(v)) if v > 0 => v,
            _ => default,
        }
    };
    let view_w = opt_i64("view_width", 1000);
    let view_h = opt_i64("view_height", 1000);
    let node_w = opt_i64("node_width", 40);
    let node_h = opt_i64("node_height", 40);

    let mut idx_map: BTreeMap<Value, usize> = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        idx_map.insert(node.clone(), i);
    }

    let mut adj = vec![Vec::<usize>::new(); n];
    for e in &edges {
        if let Value::Seq(parts) = e
            && parts.len() >= 2
            && let (Some(&u), Some(&v)) = (idx_map.get(&parts[0]), idx_map.get(&parts[1]))
            && u != v
        {
            adj[u].push(v);
        }
    }

    // Break cycles via DFS back-edge removal for acyclic layering.
    let mut dag_adj = vec![Vec::<usize>::new(); n];
    let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
    for u in 0..n {
        if state[u] == 0 {
            dfs_dag_break_cycles(u, &adj, &mut dag_adj, &mut state);
        }
    }

    // Longest-path layering on DAG.
    let mut indeg = vec![0usize; n];
    for edges_of_u in &dag_adj {
        for &v in edges_of_u {
            indeg[v] += 1;
        }
    }
    let mut layer = vec![0usize; n];
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for &v in &dag_adj[u] {
            if layer[v] < layer[u] + 1 {
                layer[v] = layer[u] + 1;
            }
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }

    let max_layer = layer.iter().copied().max().unwrap_or(0);
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); max_layer + 1];
    for (u, &l) in layer.iter().enumerate() {
        layers[l].push(u);
    }

    // Barycenter ordering sweep to minimize crossings.
    let mut preds = vec![Vec::<usize>::new(); n];
    for (u, edges_of_u) in dag_adj.iter().enumerate() {
        for &v in edges_of_u {
            preds[v].push(u);
        }
    }
    let mut pos_in_layer = vec![0usize; n];
    for l in &layers {
        for (p, &u) in l.iter().enumerate() {
            pos_in_layer[u] = p;
        }
    }
    for _ in 0..3 {
        for cur_layer in layers.iter_mut().skip(1) {
            cur_layer.sort_by(|&a, &b| {
                let avg = |u: usize| -> f64 {
                    if preds[u].is_empty() {
                        pos_in_layer[u] as f64
                    } else {
                        let sum: usize = preds[u].iter().map(|&p| pos_in_layer[p]).sum();
                        (sum as f64) / (preds[u].len() as f64)
                    }
                };
                avg(a)
                    .partial_cmp(&avg(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for (p, &u) in cur_layer.iter().enumerate() {
                pos_in_layer[u] = p;
            }
        }
    }

    // Assign coordinates inside [0..view_w, 0..view_h].
    let kx = Value::Str(intern.intern_str("x"));
    let ky = Value::Str(intern.intern_str("y"));
    let num_layers = i64::try_from(layers.len()).unwrap_or(1).max(1);
    let usable_h = (view_h - node_h).max(1);
    let usable_w = (view_w - node_w).max(1);
    let mut coords = vec![(0i64, 0i64); n];
    for (l_idx, l_nodes) in layers.iter().enumerate() {
        let y = if layers.len() == 1 {
            view_h / 2
        } else {
            let li = i64::try_from(l_idx).unwrap_or(0);
            node_h / 2 + (li * usable_h) / (num_layers - 1)
        };
        let cnt = i64::try_from(l_nodes.len()).unwrap_or(1).max(1);
        for (slot, &u) in l_nodes.iter().enumerate() {
            let x = if l_nodes.len() == 1 {
                view_w / 2
            } else {
                let si = i64::try_from(slot).unwrap_or(0);
                node_w / 2 + (si * usable_w) / (cnt - 1)
            };
            coords[u] = (x, y);
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, node) in nodes.into_iter().enumerate() {
        let (x, y) = coords[i];
        let pos_rec = Value::make_func(
            vec![(kx.clone(), Value::Int(x)), (ky.clone(), Value::Int(y))],
            span,
        )?;
        out.push((node, pos_rec));
    }
    Value::make_func(out, span)
}

// ============================================================================
// GraphViz (#11.18)
// ============================================================================

/// `GraphViz!DotDiGraph(G, VL(_), EL(_))`.
pub(crate) fn dot_di_graph(
    ctx: &dyn EvalContext,
    g: &Value,
    span: Span,
    mut eval_cb: impl FnMut(u8, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let intern = ctx.intern();
    let node_set = g.apply(&Value::Str(intern.intern_str("node")), span)?;
    let edge_set = g.apply(&Value::Str(intern.intern_str("edge")), span)?;
    let nodes = node_set.enumerate_at(span)?;
    let edges = edge_set.enumerate_at(span)?;

    let mut out = String::from("digraph MyGraph {");
    for v in &nodes {
        let id = ctx.tlc_fp(v, span)?;
        let label = eval_cb(0, v.clone())?.format_tla(intern);
        let _ = write!(out, "{id}[label={label}];");
    }
    for e in &edges {
        let Value::Seq(parts) = e else {
            return Err(type_err(span, "DotDiGraph edges must be sequences"));
        };
        if parts.len() < 2 {
            return Err(type_err(span, "DotDiGraph edges must have length >= 2"));
        }
        let u_id = ctx.tlc_fp(&parts[0], span)?;
        let v_id = ctx.tlc_fp(&parts[1], span)?;
        let label = eval_cb(1, e.clone())?.format_tla(intern);
        let _ = write!(out, "{u_id}->{v_id}[label={label}];");
    }
    out.push('}');
    Ok(Value::Str(intern.intern_str(&out)))
}

// ============================================================================
// Statistics (#11.18) — clean-room Chi-Square test
// ============================================================================

#[allow(clippy::cast_precision_loss)]
fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7, n=9 coefficients).
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let s = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - s.ln() - ln_gamma(1.0 - z);
    }
    let z1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z1 + (i as f64));
    }
    let t = z1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
}

fn regularized_gamma_q(alpha: f64, x_val: f64) -> f64 {
    if x_val <= 0.0 {
        return 1.0;
    }
    let gln = ln_gamma(alpha);
    if x_val < alpha + 1.0 {
        // Series expansion for lower incomplete gamma P(alpha, x_val).
        let mut ap = alpha;
        let mut sum = 1.0 / alpha;
        let mut del = sum;
        for _ in 0..200 {
            ap += 1.0;
            del *= x_val / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-x_val + alpha * x_val.ln() - gln).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for upper incomplete gamma Q(alpha, x_val).
        const TINY: f64 = 1e-30;
        let mut b_cf = x_val + 1.0 - alpha;
        let mut c_cf = 1.0 / TINY;
        let mut d_cf = 1.0 / b_cf;
        let mut h_cf = d_cf;
        for i in 1..=200 {
            let fi = f64::from(i);
            let an = -fi * (fi - alpha);
            b_cf += 2.0;
            d_cf = an * d_cf + b_cf;
            if d_cf.abs() < TINY {
                d_cf = TINY;
            }
            c_cf = b_cf + an / c_cf;
            if c_cf.abs() < TINY {
                c_cf = TINY;
            }
            d_cf = 1.0 / d_cf;
            let del = d_cf * c_cf;
            h_cf *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        (h_cf * (-x_val + alpha * x_val.ln() - gln).exp()).clamp(0.0, 1.0)
    }
}

fn func_to_kv_map(val: &Value, span: Span, name: &str) -> EvalResult<BTreeMap<Value, Value>> {
    let entries = match val {
        Value::Seq(items) => items
            .iter()
            .enumerate()
            .map(|(i, v)| {
                (
                    Value::Int(i64::try_from(i + 1).unwrap_or(i64::MAX)),
                    v.clone(),
                )
            })
            .collect::<Vec<_>>(),
        Value::Record(fields) => fields
            .iter()
            .map(|(k, v)| (Value::Str(*k), v.clone()))
            .collect(),
        Value::AtomFunc(entries) => entries
            .iter()
            .map(|(k, v)| (Value::Atom(*k), v.clone()))
            .collect(),
        Value::Func(entries) => entries.to_vec(),
        Value::LazyFunc(_) => return func_to_kv_map(&val.to_canonical_func(span)?, span, name),
        _ => return Err(type_err(span, format!("{name} requires a function"))),
    };
    Ok(entries.into_iter().collect())
}

/// `Statistics!ChiSquare(expected, actual, alpha)`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn chi_square(
    expected_v: &Value,
    actual_v: &Value,
    alpha_v: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let alpha_str = as_str(alpha_v, intern, span, "ChiSquare alpha must be a string")?;
    let alpha: f64 = alpha_str
        .parse()
        .map_err(|_| eval_err(span, format!("ChiSquare invalid alpha '{alpha_str}'")))?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(eval_err(
            span,
            format!("ChiSquare alpha {alpha} must be in 0..1"),
        ));
    }
    let exp_map = func_to_kv_map(expected_v, span, "ChiSquare")?;
    let act_map = func_to_kv_map(actual_v, span, "ChiSquare")?;
    if exp_map.len() != act_map.len() || exp_map.len() < 2 {
        return Err(eval_err(
            span,
            "ChiSquare expected and actual must have matching domains of size >= 2",
        ));
    }
    let mut exp_vals = Vec::with_capacity(exp_map.len());
    let mut act_vals = Vec::with_capacity(act_map.len());
    let mut sum_exp = 0.0f64;
    let mut sum_act = 0.0f64;
    for (k, ev) in &exp_map {
        let Some(av) = act_map.get(k) else {
            return Err(eval_err(
                span,
                "ChiSquare expected and actual domains do not match",
            ));
        };
        let (Value::Int(ei), Value::Int(ai)) = (ev, av) else {
            return Err(type_err(
                span,
                "ChiSquare expected and actual counts must be integers",
            ));
        };
        if *ei <= 0 || *ai < 0 {
            return Err(eval_err(
                span,
                "ChiSquare requires positive expected counts and non-negative observed counts",
            ));
        }
        let ef = *ei as f64;
        let af = *ai as f64;
        sum_exp += ef;
        sum_act += af;
        exp_vals.push(ef);
        act_vals.push(af);
    }
    let scale = if (sum_exp - sum_act).abs() > 1e-12 && sum_exp > 0.0 {
        sum_act / sum_exp
    } else {
        1.0
    };
    let mut chi2 = 0.0f64;
    for (e, a) in exp_vals.iter().zip(act_vals.iter()) {
        let es = *e * scale;
        let diff = *a - es;
        chi2 += (diff * diff) / es;
    }
    let df = (exp_vals.len() - 1) as f64;
    let p_value = regularized_gamma_q(df / 2.0, chi2 / 2.0);
    Ok(Value::Bool(p_value >= alpha))
}
