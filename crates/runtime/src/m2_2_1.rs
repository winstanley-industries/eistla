//! Clean-room implementations of M2.2.1 `CommunityModules` built-in operators.
//!
//! Shared by both `HirEvaluator` (`eval.rs`) and `FastEvalCtx` (`fast_ctx.rs`)
//! to guarantee HIR, AOT, and Distributed Cluster parity.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet, VecDeque};
use std::sync::Arc;

use eistla_ir::{EvalError, EvalErrorKind, EvalResult, InternTable, LazySet, Span, Value};

use crate::eval::{MAX_PERMUTATIONS_ELEMS, value_to_bag_entries};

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

fn as_int(val: &Value, span: Span, msg: &str) -> EvalResult<i64> {
    match val {
        Value::Int(n) => Ok(*n),
        _ => Err(type_err(span, msg)),
    }
}

fn as_bool(val: &Value, span: Span, msg: &str) -> EvalResult<bool> {
    match val {
        Value::Bool(b) => Ok(*b),
        _ => Err(type_err(span, msg)),
    }
}

fn as_seq<'a>(val: &'a Value, span: Span, msg: &str) -> EvalResult<&'a [Value]> {
    match val {
        Value::Seq(items) => Ok(items.as_ref()),
        Value::Func(entries) if entries.is_empty() => Ok(&[]),
        _ => Err(type_err(span, msg)),
    }
}

fn value_to_func_entries(
    val: &Value,
    intern: &InternTable,
    span: Span,
    ctx_name: &str,
) -> EvalResult<Vec<(Value, Value)>> {
    match val {
        Value::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, v) in items.iter().enumerate() {
                let idx = i64::try_from(i + 1)
                    .map_err(|_| eval_err(span, format!("{ctx_name}: sequence too long")))?;
                out.push((Value::Int(idx), v.clone()));
            }
            Ok(out)
        }
        Value::Record(fields) => {
            let mut out: Vec<(Value, Value)> = fields
                .iter()
                .map(|(k, v)| (Value::Str(*k), v.clone()))
                .collect();
            out.sort_by(|(a, _), (b, _)| a.cmp(b));
            Ok(out)
        }
        Value::AtomFunc(entries) => {
            let mut out: Vec<(Value, Value)> = entries
                .iter()
                .map(|(k, v)| (Value::Atom(*k), v.clone()))
                .collect();
            out.sort_by(|(a, _), (b, _)| a.cmp(b));
            Ok(out)
        }
        Value::Func(entries) => {
            let mut out = entries.to_vec();
            out.sort_by(|(a, _), (b, _)| a.cmp(b));
            Ok(out)
        }
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            value_to_func_entries(&canon, intern, span, ctx_name)
        }
        _ => {
            let arg_ord = match ctx_name {
                "FoldFunction" | "FoldFunctionOnSet" => "third argument ",
                _ => "argument ",
            };
            Err(type_err(
                span,
                format!(
                    "The {arg_ord}of {ctx_name} should be a function, but instead it is:\n{}",
                    val.format_tla(intern)
                ),
            ))
        }
    }
}

/// Streams a `Value` set over each element without materializing `IntRange`/`Set`/`AtomSet`.
pub(crate) fn for_each_set_elem(
    set: &Value,
    span: Span,
    mut f: impl FnMut(Value) -> EvalResult<bool>,
) -> EvalResult<()> {
    match set {
        Value::IntRange(lo, hi) => {
            for n in *lo..=*hi {
                if !f(Value::Int(n))? {
                    break;
                }
            }
            Ok(())
        }
        Value::AtomSet(mask) => {
            for bit in 0..64u16 {
                if (mask & (1u64 << bit)) != 0 && !f(Value::Atom(eistla_ir::AtomId(bit)))? {
                    break;
                }
            }
            Ok(())
        }
        Value::Set(items) => {
            for item in items.iter() {
                if !f(item.clone())? {
                    break;
                }
            }
            Ok(())
        }
        _ => {
            let elems = set.enumerate_at(span)?;
            for item in elems {
                if !f(item)? {
                    break;
                }
            }
            Ok(())
        }
    }
}

/// `Folds!MapThenFoldSet(op(_, _), base, f(_), choose(_), S)` (iterative, stack-safe).
pub(crate) fn map_then_fold_set(
    base: Value,
    set: &Value,
    intern: &InternTable,
    span: Span,
    mut dispatch: impl FnMut(u8, Value, Option<Value>) -> EvalResult<Value>,
) -> EvalResult<Value> {
    if !matches!(
        set,
        Value::Set(_) | Value::IntRange(_, _) | Value::AtomSet(_) | Value::LazySet(_)
    ) {
        let s = set.format_tla(intern);
        return Err(type_err(
            span,
            format!(
                "Attempted to check if the non-enumerable value\n{s}\nis element of\nSUBSET {s}"
            ),
        ));
    }
    let mut rem = set.enumerate_at(span)?;
    if rem.is_empty() {
        return Ok(base);
    }
    let mut mapped = Vec::with_capacity(rem.len());
    while !rem.is_empty() {
        let rem_set = Value::make_set(rem.clone(), span)?;
        let chosen = dispatch(2, rem_set, None)?;
        let mut found = None;
        for (idx, elem) in rem.iter().enumerate() {
            if elem.tla_eq(&chosen, span)? {
                found = Some(idx);
                break;
            }
        }
        let Some(pos) = found else {
            return Err(eval_err(
                span,
                "MapThenFoldSet: choose operator did not return an element of the set",
            ));
        };
        rem.remove(pos);
        let fx = dispatch(1, chosen, None)?;
        mapped.push(fx);
    }
    let mut acc = base;
    for fx in mapped.into_iter().rev() {
        acc = dispatch(0, fx, Some(acc))?;
    }
    Ok(acc)
}

/// `FiniteSetsExt!FoldSet(op(_, _), base, set)` (`op(elem, acc)`).
pub(crate) fn fold_set(
    base: Value,
    set: &Value,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let mut acc = base;
    for_each_set_elem(set, span, |elem| {
        acc = op(elem, acc.clone())?;
        Ok(true)
    })?;
    Ok(acc)
}

/// `FiniteSetsExt!Quantify(S, P(_))` (streaming, no intermediate set materialization).
pub(crate) fn quantify(
    set: &Value,
    span: Span,
    mut pred: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let mut count = 0i64;
    for_each_set_elem(set, span, |elem| {
        let b = as_bool(
            &pred(elem)?,
            span,
            "Quantify second argument must be a boolean-valued operator",
        )?;
        if b {
            count = count
                .checked_add(1)
                .ok_or_else(|| eval_err(span, "Quantify count overflow"))?;
        }
        Ok(true)
    })?;
    Ok(Value::Int(count))
}

/// `FiniteSetsExt!kSubset(k, S)` (combinatorial, no `SUBSET S`).
pub(crate) fn k_subset(k_val: &Value, set: &Value, span: Span) -> EvalResult<Value> {
    let k = as_int(k_val, span, "kSubset first argument must be an integer")?;
    let elems = set.enumerate_at(span)?;
    if k < 0 {
        return Ok(Value::empty_set());
    }
    let Ok(ku) = usize::try_from(k) else {
        return Ok(Value::empty_set());
    };
    if ku > elems.len() {
        return Ok(Value::empty_set());
    }
    if ku == 0 {
        return Value::make_set(vec![Value::empty_set()], span);
    }
    let n = elems.len();
    let mut indices: Vec<usize> = (0..ku).collect();
    let mut subsets = Vec::new();
    loop {
        let sub: Vec<Value> = indices.iter().map(|&i| elems[i].clone()).collect();
        subsets.push(Value::make_set(sub, span)?);
        let mut i = ku;
        while i > 0 {
            i -= 1;
            if indices[i] != i + n - ku {
                indices[i] += 1;
                for j in (i + 1)..ku {
                    indices[j] = indices[j - 1] + 1;
                }
                break;
            }
            if i == 0 {
                return Value::make_set(subsets, span);
            }
        }
    }
}

/// `FiniteSetsExt!ChooseUnique(S, P(_))` (fails on 0 or >1 matches).
pub(crate) fn choose_unique(
    set: &Value,
    span: Span,
    mut pred: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let mut found: Option<Value> = None;
    for_each_set_elem(set, span, |elem| {
        let b = as_bool(
            &pred(elem.clone())?,
            span,
            "ChooseUnique predicate must return BOOLEAN",
        )?;
        if b {
            if found.is_some() {
                return Err(eval_err(
                    span,
                    "Attempted to compute the value of an expression of form\n\
                     CHOOSE x \\in S: P, but no element of S satisfied P.\n\
                     line 163, col 26 to line 164, col 64 of module FiniteSetsExt",
                ));
            }
            found = Some(elem);
        }
        Ok(true)
    })?;
    found.ok_or_else(|| {
        eval_err(
            span,
            "Attempted to compute the value of an expression of form\n\
             CHOOSE x \\in S: P, but no element of S satisfied P.\n\
             line 163, col 26 to line 164, col 64 of module FiniteSetsExt",
        )
    })
}

/// `BagsExt!FoldBag(op(_, _), base, B)` (`op(acc, elem)`).
pub(crate) fn fold_bag(
    base: Value,
    bag: &Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let raw_entries = match bag {
        Value::Seq(items) => items
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let idx = i64::try_from(i + 1)
                    .map_err(|_| eval_err(span, "FoldBag: sequence too long"))?;
                Ok((Value::Int(idx), v.clone()))
            })
            .collect::<EvalResult<Vec<_>>>()?,
        Value::Record(fields) => fields
            .iter()
            .map(|(k, v)| (Value::Str(*k), v.clone()))
            .collect(),
        Value::AtomFunc(entries) => entries
            .iter()
            .map(|(k, v)| (Value::Atom(*k), v.clone()))
            .collect(),
        Value::Func(entries) => entries.to_vec(),
        Value::LazyFunc(_) => {
            let canon = bag.to_canonical_func(span)?;
            return fold_bag(base, &canon, intern, span, op);
        }
        _ => {
            return Err(type_err(
                span,
                format!(
                    "The third argument of FoldBag should be a bag, but instead it is:\n{}",
                    bag.format_tla(intern)
                ),
            ));
        }
    };
    let mut entries = Vec::with_capacity(raw_entries.len());
    for (elem, count_val) in &raw_entries {
        match count_val {
            Value::Int(c) if *c > 0 => entries.push((elem.clone(), *c)),
            _ => {
                let bag_repr = raw_entries
                    .iter()
                    .map(|(k, v)| format!("{}:>{}", k.format_tla(intern), v.format_tla(intern)))
                    .collect::<Vec<_>>()
                    .join(" @@ ");
                return Err(eval_err(
                    span,
                    format!(
                        "Applying FoldBag to the following value,\nwhich is not an element of Nat:\n{} (in: {bag_repr})",
                        count_val.format_tla(intern)
                    ),
                ));
            }
        }
    }
    let mut acc = base;
    for (elem, count) in entries {
        for _ in 0..count {
            acc = op(acc, elem.clone())?;
        }
    }
    Ok(acc)
}

/// `BagsExt!MapThenFoldBag(op(_, _), base, f(_), choose(_), B)` (iterative, stack-safe).
pub(crate) fn map_then_fold_bag(
    base: Value,
    bag: &Value,
    span: Span,
    mut dispatch: impl FnMut(u8, Value, Option<Value>) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let mut entries = value_to_bag_entries(bag, span)?;
    if entries.is_empty() {
        return Ok(base);
    }
    let mut mapped = Vec::with_capacity(entries.len());
    while !entries.is_empty() {
        let dom_elems: Vec<Value> = entries.iter().map(|(k, _)| k.clone()).collect();
        let dom = Value::make_set(dom_elems, span)?;
        let chosen = dispatch(2, dom, None)?;
        let mut found = None;
        for (idx, (k, _)) in entries.iter().enumerate() {
            if k.tla_eq(&chosen, span)? {
                found = Some(idx);
                break;
            }
        }
        let Some(pos) = found else {
            return Err(eval_err(
                span,
                "MapThenFoldBag: choose operator did not return an element of DOMAIN bag",
            ));
        };
        let (k, count) = entries.remove(pos);
        let fx = dispatch(1, k, None)?;
        let mut handle_val = dispatch(0, base.clone(), Some(fx.clone()))?;
        for _ in 1..count {
            handle_val = dispatch(0, handle_val, Some(fx.clone()))?;
        }
        mapped.push(handle_val);
    }
    let mut acc = base;
    for handle_val in mapped.into_iter().rev() {
        acc = dispatch(0, handle_val, Some(acc))?;
    }
    Ok(acc)
}

/// `Functions!IsInjective(f)` (also accepts `RecordSet` `[a: 1, b: 2]`).
pub(crate) fn is_injective(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let vals: Vec<Value> = if let Value::LazySet(lazy) = val
        && let LazySet::RecordSet(fields) = lazy.as_ref()
    {
        fields.iter().map(|(_, v)| v.clone()).collect()
    } else {
        value_to_func_entries(val, intern, span, "IsInjective")?
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    };
    if vals.len() <= 1 {
        return Ok(Value::Bool(true));
    }
    if vals.iter().any(Value::has_lazy_set) {
        for i in 0..vals.len() {
            for j in (i + 1)..vals.len() {
                if vals[i].tla_eq(&vals[j], span)? {
                    return Ok(Value::Bool(false));
                }
            }
        }
        return Ok(Value::Bool(true));
    }
    let mut sorted = vals;
    sorted.sort();
    for w in sorted.windows(2) {
        if w[0] == w[1] {
            return Ok(Value::Bool(false));
        }
    }
    Ok(Value::Bool(true))
}

/// `Functions!AntiFunction(f)`.
pub(crate) fn anti_function(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let entries = value_to_func_entries(val, intern, span, "AntiFunction")?;
    if entries.is_empty() {
        return Ok(Value::empty_seq());
    }
    let mut inv: Vec<(Value, Value)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let mut seen = false;
        for (ek, _) in &inv {
            if ek.tla_eq(&v, span)? {
                seen = true;
                break;
            }
        }
        if !seen {
            inv.push((v, k));
        }
    }
    Value::make_func(inv, span)
}

/// `Functions!FoldFunction(op(_, _), base, fun)` (`op(fun[i], acc)`).
pub(crate) fn fold_function(
    base: Value,
    fun: &Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let entries = value_to_func_entries(fun, intern, span, "FoldFunction")?;
    let mut acc = base;
    for (_, v) in entries {
        acc = op(v, acc)?;
    }
    Ok(acc)
}

/// `Functions!FoldFunctionOnSet(op(_, _), base, fun, set)` (`op(fun[i], acc)`).
pub(crate) fn fold_function_on_set(
    base: Value,
    fun: &Value,
    set: &Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    // Validate `fun` is a function even when `set` is empty.
    let _ = value_to_func_entries(fun, intern, span, "FoldFunctionOnSet")?;
    if !matches!(
        set,
        Value::Set(_) | Value::IntRange(_, _) | Value::AtomSet(_) | Value::LazySet(_)
    ) {
        return Err(type_err(
            span,
            format!(
                "The fourth argument of FoldFunctionOnSet should be a set, but instead it is:\n{}",
                set.format_tla(intern)
            ),
        ));
    }
    let mut acc = base;
    for_each_set_elem(set, span, |idx| {
        let val = fun.apply(&idx, span)?;
        acc = op(val, acc.clone())?;
        Ok(true)
    })?;
    Ok(acc)
}

/// `SequencesExt!SetToSeq(S)`.
pub(crate) fn set_to_seq(set: &Value, span: Span) -> EvalResult<Value> {
    let elems = set.enumerate_at(span)?;
    Ok(Value::Seq(Arc::from(elems)))
}

fn push_seq_perms(work: &mut [Value], pos: usize, out: &mut Vec<Value>) {
    if pos == work.len() {
        out.push(Value::Seq(Arc::from(work.to_vec())));
        return;
    }
    for i in pos..work.len() {
        work.swap(pos, i);
        push_seq_perms(work, pos + 1, out);
        work.swap(pos, i);
    }
}

/// `SequencesExt!SetToSeqs(S)`.
pub(crate) fn set_to_seqs(set: &Value, span: Span) -> EvalResult<Value> {
    let elems = set.enumerate_at(span)?;
    if elems.is_empty() {
        return Value::make_set(vec![Value::empty_seq()], span);
    }
    if elems.len() > MAX_PERMUTATIONS_ELEMS {
        return Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: format!(
                    "SetToSeqs of {} elements exceeds limit {MAX_PERMUTATIONS_ELEMS}",
                    elems.len()
                ),
            },
            span,
        ));
    }
    let mut perms = Vec::new();
    let mut work = elems;
    push_seq_perms(&mut work, 0, &mut perms);
    Value::make_set(perms, span)
}

/// `SequencesExt!Contains(s, e)`.
pub(crate) fn contains_seq(seq: &Value, elt: &Value, span: Span) -> EvalResult<Value> {
    let items = as_seq(seq, span, "Contains first argument must be a sequence")?;
    for item in items {
        if item.tla_eq(elt, span)? {
            return Ok(Value::Bool(true));
        }
    }
    Ok(Value::Bool(false))
}

/// `SequencesExt!SelectInSubSeq(seq, from, to, Test(_))`.
pub(crate) fn select_in_subseq(
    seq: &Value,
    from_val: &Value,
    to_val: &Value,
    span: Span,
    mut test: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(seq, span, "SelectInSubSeq requires a sequence")?;
    let from = as_int(from_val, span, "SelectInSubSeq 'from' must be an integer")?;
    let to = as_int(to_val, span, "SelectInSubSeq 'to' must be an integer")?;
    if from > to {
        return Ok(Value::Int(0));
    }
    let len_i = i64::try_from(items.len()).unwrap_or(i64::MAX);
    if from < 1 || to > len_i {
        return Err(EvalError::new(
            EvalErrorKind::IndexOutOfBounds {
                index: if from < 1 { from } else { to },
                len: items.len(),
            },
            span,
        ));
    }
    let start = usize::try_from(from - 1).unwrap_or(0);
    let end = usize::try_from(to).unwrap_or(items.len());
    for (offset, item) in items[start..end].iter().enumerate() {
        let keep = as_bool(
            &test(item.clone())?,
            span,
            "SelectInSubSeq predicate must return BOOLEAN",
        )?;
        if keep {
            let idx = i64::try_from(start + offset + 1).unwrap_or(i64::MAX);
            return Ok(Value::Int(idx));
        }
    }
    Ok(Value::Int(0))
}

/// `SequencesExt!SelectLastInSeq(seq, Test(_))`.
pub(crate) fn select_last_in_seq(
    seq: &Value,
    span: Span,
    mut test: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(seq, span, "SelectLastInSeq requires a sequence")?;
    for (i, item) in items.iter().enumerate().rev() {
        let keep = as_bool(
            &test(item.clone())?,
            span,
            "SelectLastInSeq predicate must return BOOLEAN",
        )?;
        if keep {
            let idx = i64::try_from(i + 1).unwrap_or(i64::MAX);
            return Ok(Value::Int(idx));
        }
    }
    Ok(Value::Int(0))
}

/// `SequencesExt!SelectLastInSubSeq(seq, from, to, Test(_))`.
pub(crate) fn select_last_in_subseq(
    seq: &Value,
    from_val: &Value,
    to_val: &Value,
    span: Span,
    mut test: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(seq, span, "SelectLastInSubSeq requires a sequence")?;
    let from = as_int(
        from_val,
        span,
        "SelectLastInSubSeq 'from' must be an integer",
    )?;
    let to = as_int(to_val, span, "SelectLastInSubSeq 'to' must be an integer")?;
    if from > to {
        return Ok(Value::Int(0));
    }
    let len_i = i64::try_from(items.len()).unwrap_or(i64::MAX);
    if from < 1 || to > len_i {
        return Err(EvalError::new(
            EvalErrorKind::IndexOutOfBounds {
                index: if from < 1 { from } else { to },
                len: items.len(),
            },
            span,
        ));
    }
    let start = usize::try_from(from - 1).unwrap_or(0);
    let end = usize::try_from(to).unwrap_or(items.len());
    for (offset, item) in items[start..end].iter().enumerate().rev() {
        let keep = as_bool(
            &test(item.clone())?,
            span,
            "SelectLastInSubSeq predicate must return BOOLEAN",
        )?;
        if keep {
            let idx = i64::try_from(start + offset + 1).unwrap_or(i64::MAX);
            return Ok(Value::Int(idx));
        }
    }
    Ok(Value::Int(0))
}

/// `SequencesExt!RemoveFirst(seq, elt)`.
pub(crate) fn remove_first(seq: &Value, elt: &Value, span: Span) -> EvalResult<Value> {
    let items = as_seq(seq, span, "RemoveFirst requires a sequence")?;
    for (i, item) in items.iter().enumerate() {
        if item.tla_eq(elt, span)? {
            let mut out = Vec::with_capacity(items.len() - 1);
            out.extend_from_slice(&items[..i]);
            out.extend_from_slice(&items[i + 1..]);
            return Ok(Value::Seq(Arc::from(out)));
        }
    }
    Ok(seq.clone())
}

/// `SequencesExt!RemoveFirstMatch(seq, Test(_))`.
pub(crate) fn remove_first_match(
    seq: &Value,
    span: Span,
    mut test: impl FnMut(Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(seq, span, "RemoveFirstMatch requires a sequence")?;
    for (i, item) in items.iter().enumerate() {
        let hit = as_bool(
            &test(item.clone())?,
            span,
            "RemoveFirstMatch predicate must return BOOLEAN",
        )?;
        if hit {
            let mut out = Vec::with_capacity(items.len() - 1);
            out.extend_from_slice(&items[..i]);
            out.extend_from_slice(&items[i + 1..]);
            return Ok(Value::Seq(Arc::from(out)));
        }
    }
    Ok(seq.clone())
}

fn as_seq_slice(val: &Value) -> Option<&[Value]> {
    match val {
        Value::Seq(items) => Some(items.as_ref()),
        Value::Func(entries) if entries.is_empty() => Some(&[]),
        _ => None,
    }
}

/// `SequencesExt!IsPrefix` / `IsStrictPrefix` / `IsSuffix` / `IsStrictSuffix` (dual Seq + String).
pub(crate) fn seq_or_str_affix(
    s: &Value,
    t: &Value,
    intern: &InternTable,
    is_suffix: bool,
    strict: bool,
    span: Span,
) -> EvalResult<Value> {
    match (s, t) {
        (Value::Str(sa), Value::Str(sb)) => {
            let a = intern.get_str(*sa);
            let b = intern.get_str(*sb);
            let matches = if is_suffix {
                b.ends_with(&*a)
            } else {
                b.starts_with(&*a)
            };
            let ok = matches && (!strict || a.len() < b.len());
            Ok(Value::Bool(ok))
        }
        _ => {
            if let (Some(a), Some(b)) = (as_seq_slice(s), as_seq_slice(t)) {
                if a.len() > b.len() || (strict && a.len() == b.len()) {
                    return Ok(Value::Bool(false));
                }
                let offset = if is_suffix { b.len() - a.len() } else { 0 };
                for (x, y) in a.iter().zip(b[offset..offset + a.len()].iter()) {
                    if !x.tla_eq(y, span)? {
                        return Ok(Value::Bool(false));
                    }
                }
                Ok(Value::Bool(true))
            } else {
                Err(type_err(
                    span,
                    "Prefix/Suffix requires two sequences or two strings",
                ))
            }
        }
    }
}

/// `SequencesExt!LongestCommonPrefix(S)` (dual Seq + String).
pub(crate) fn longest_common_prefix(
    set: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let elems = set.enumerate_at(span)?;
    if elems.is_empty() {
        return Err(eval_err(
            span,
            "first argument of LongestCommonPrefix should be a non-empty set",
        ));
    }
    match &elems[0] {
        Value::Str(first_id) => {
            let first = intern.get_str(*first_id);
            let mut prefix: Vec<char> = first.chars().collect();
            for item in &elems[1..] {
                let Value::Str(sid) = item else {
                    return Err(type_err(
                        span,
                        "LongestCommonPrefix elements must all be strings or all sequences",
                    ));
                };
                let s = intern.get_str(*sid);
                let mut matched = 0usize;
                for (c1, c2) in prefix.iter().zip(s.chars()) {
                    if *c1 != c2 {
                        break;
                    }
                    matched += 1;
                }
                prefix.truncate(matched);
                if prefix.is_empty() {
                    break;
                }
            }
            let out: String = prefix.into_iter().collect();
            Ok(Value::Str(intern.intern_str(&out)))
        }
        _ => {
            if let Some(first) = as_seq_slice(&elems[0]) {
                let mut prefix_len = first.len();
                for item in &elems[1..] {
                    let Some(seq) = as_seq_slice(item) else {
                        return Err(type_err(
                            span,
                            "LongestCommonPrefix elements must all be strings or all sequences",
                        ));
                    };
                    let lim = prefix_len.min(seq.len());
                    let mut matched = 0usize;
                    while matched < lim && first[matched].tla_eq(&seq[matched], span)? {
                        matched += 1;
                    }
                    prefix_len = matched;
                    if prefix_len == 0 {
                        break;
                    }
                }
                Ok(Value::Seq(Arc::from(&first[..prefix_len])))
            } else {
                Err(type_err(
                    span,
                    "LongestCommonPrefix requires a set of sequences or strings",
                ))
            }
        }
    }
}

/// `SequencesExt!Suffixes(s)` (dual Seq + String).
pub(crate) fn suffixes(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    if let Some(items) = as_seq_slice(val) {
        let mut out = Vec::with_capacity(items.len() + 1);
        for i in 0..=items.len() {
            out.push(Value::Seq(Arc::from(&items[i..])));
        }
        return Value::make_set(out, span);
    }
    match val {
        Value::Str(sid) => {
            let s = intern.get_str(*sid);
            let mut out = Vec::with_capacity(s.len() + 1);
            for (byte_idx, _) in s.char_indices() {
                out.push(Value::Str(intern.intern_str(&s[byte_idx..])));
            }
            out.push(Value::Str(intern.intern_str("")));
            Value::make_set(out, span)
        }
        _ => Err(type_err(span, "Suffixes requires a sequence or string")),
    }
}

/// `SequencesExt!AllSubSeqs(s)` (dual Seq + String).
pub(crate) fn all_subseqs(val: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    const MAX_ALL_SUBSEQS_LEN: usize = 20;
    if let Some(items) = as_seq_slice(val) {
        if items.len() > MAX_ALL_SUBSEQS_LEN {
            return Err(EvalError::new(
                EvalErrorKind::InfiniteSet {
                    message: format!(
                        "AllSubSeqs of sequence length {} exceeds limit {MAX_ALL_SUBSEQS_LEN}",
                        items.len()
                    ),
                },
                span,
            ));
        }
        let n = items.len();
        let count = 1usize << n;
        let mut out = Vec::with_capacity(count);
        for mask in 0..count {
            let mut sub = Vec::new();
            for (i, item) in items.iter().enumerate() {
                if (mask & (1usize << i)) != 0 {
                    sub.push(item.clone());
                }
            }
            out.push(Value::Seq(Arc::from(sub)));
        }
        return Value::make_set(out, span);
    }
    match val {
        Value::Str(sid) => {
            let s = intern.get_str(*sid);
            let chars: Vec<char> = s.chars().collect();
            if chars.len() > MAX_ALL_SUBSEQS_LEN {
                return Err(EvalError::new(
                    EvalErrorKind::InfiniteSet {
                        message: format!(
                            "AllSubSeqs of string length {} exceeds limit {MAX_ALL_SUBSEQS_LEN}",
                            chars.len()
                        ),
                    },
                    span,
                ));
            }
            let n = chars.len();
            let count = 1usize << n;
            let mut out = Vec::with_capacity(count);
            for mask in 0..count {
                let mut sub = String::new();
                for (i, &ch) in chars.iter().enumerate() {
                    if (mask & (1usize << i)) != 0 {
                        sub.push(ch);
                    }
                }
                out.push(Value::Str(intern.intern_str(&sub)));
            }
            Value::make_set(out, span)
        }
        _ => Err(type_err(span, "AllSubSeqs requires a sequence or string")),
    }
}

/// `SequencesExt!FoldSeq(op(_, _), base, seq)` (`op(seq[i], acc)`).
pub(crate) fn fold_seq(
    base: Value,
    seq: &Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let entries = value_to_func_entries(seq, intern, span, "FoldFunction")?;
    let mut acc = base;
    for (_, v) in entries {
        acc = op(v, acc)?;
    }
    Ok(acc)
}

/// `SequencesExt!FoldLeft(op(_, _), base, seq)` (`op(acc, seq[i])`).
pub(crate) fn fold_left(
    base: Value,
    seq: &Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(
        seq,
        span,
        &format!(
            "The third argument of FoldLeft should be a sequence, but instead it is:\n{}",
            seq.format_tla(intern)
        ),
    )?;
    let mut acc = base;
    for item in items {
        acc = op(acc, item.clone())?;
    }
    Ok(acc)
}

/// `SequencesExt!FoldRight(op(_, _), seq, base)` (`op(seq[i], acc)`).
pub(crate) fn fold_right(
    seq: &Value,
    base: Value,
    intern: &InternTable,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(
        seq,
        span,
        &format!(
            "The second argument of FoldRight should be a sequence, but instead it is:\n{}",
            seq.format_tla(intern)
        ),
    )?;
    let mut acc = base;
    for item in items.iter().rev() {
        acc = op(item.clone(), acc)?;
    }
    Ok(acc)
}

/// `SequencesExt!FoldLeftDomain(op(_, _), base, seq)` (`op(acc, i)`).
pub(crate) fn fold_left_domain(
    base: Value,
    seq: &Value,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(
        seq,
        span,
        "FoldLeftDomain third argument must be a sequence",
    )?;
    let mut acc = base;
    for i in 1..=items.len() {
        let idx = i64::try_from(i).unwrap_or(i64::MAX);
        acc = op(acc, Value::Int(idx))?;
    }
    Ok(acc)
}

/// `SequencesExt!FoldRightDomain(op(_, _), seq, base)` (`op(i, acc)`).
pub(crate) fn fold_right_domain(
    seq: &Value,
    base: Value,
    span: Span,
    mut op: impl FnMut(Value, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(
        seq,
        span,
        "FoldRightDomain second argument must be a sequence",
    )?;
    let mut acc = base;
    for i in (1..=items.len()).rev() {
        let idx = i64::try_from(i).unwrap_or(i64::MAX);
        acc = op(Value::Int(idx), acc)?;
    }
    Ok(acc)
}

fn slice_eq(a: &[Value], b: &[Value], span: Span) -> EvalResult<bool> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !x.tla_eq(y, span)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `SequencesExt!ReplaceFirstSubSeq(r, s, t)` (dual Seq + String).
pub(crate) fn replace_first_subseq(
    r: &Value,
    s: &Value,
    t: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    match (r, s, t) {
        (Value::Str(ri), Value::Str(si), Value::Str(ti)) => {
            let rs = intern.get_str(*ri);
            let ss = intern.get_str(*si);
            let ts = intern.get_str(*ti);
            let out = if ss.is_empty() {
                format!("{rs}{ts}")
            } else if let Some(pos) = ts.find(&*ss) {
                let mut buf = String::with_capacity(ts.len() - ss.len() + rs.len());
                buf.push_str(&ts[..pos]);
                buf.push_str(&rs);
                buf.push_str(&ts[pos + ss.len()..]);
                buf
            } else {
                ts
            };
            Ok(Value::Str(intern.intern_str(&out)))
        }
        _ => {
            if let (Some(rv), Some(sv), Some(tv)) =
                (as_seq_slice(r), as_seq_slice(s), as_seq_slice(t))
            {
                if sv.is_empty() {
                    let mut out = Vec::with_capacity(rv.len() + tv.len());
                    out.extend_from_slice(rv);
                    out.extend_from_slice(tv);
                    return Ok(Value::Seq(Arc::from(out)));
                }
                if sv.len() <= tv.len() {
                    for pos in 0..=(tv.len() - sv.len()) {
                        if slice_eq(&tv[pos..pos + sv.len()], sv, span)? {
                            let mut out = Vec::with_capacity(tv.len() - sv.len() + rv.len());
                            out.extend_from_slice(&tv[..pos]);
                            out.extend_from_slice(rv);
                            out.extend_from_slice(&tv[pos + sv.len()..]);
                            return Ok(Value::Seq(Arc::from(out)));
                        }
                    }
                }
                Ok(t.clone())
            } else {
                Err(type_err(
                    span,
                    "ReplaceFirstSubSeq arguments must be all sequences or all strings",
                ))
            }
        }
    }
}

/// `SequencesExt!ReplaceAllSubSeqs(r, s, t)` (dual Seq + String).
pub(crate) fn replace_all_subseqs(
    r: &Value,
    s: &Value,
    t: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    match (r, s, t) {
        (Value::Str(ri), Value::Str(si), Value::Str(ti)) => {
            let rs = intern.get_str(*ri);
            let ss = intern.get_str(*si);
            let ts = intern.get_str(*ti);
            let out = if ss.is_empty() {
                if ts.is_empty() {
                    rs
                } else {
                    let mut buf = String::new();
                    for ch in ts.chars() {
                        buf.push_str(&rs);
                        buf.push(ch);
                    }
                    buf
                }
            } else {
                let mut buf = String::new();
                let mut i = 0usize;
                while i < ts.len() {
                    if ts[i..].starts_with(&*ss) {
                        buf.push_str(&rs);
                        i += ss.len();
                    } else {
                        let ch = ts[i..].chars().next().expect("non-empty tail");
                        buf.push(ch);
                        i += ch.len_utf8();
                    }
                }
                buf
            };
            Ok(Value::Str(intern.intern_str(&out)))
        }
        _ => {
            if let (Some(rv), Some(sv), Some(tv)) =
                (as_seq_slice(r), as_seq_slice(s), as_seq_slice(t))
            {
                if sv.is_empty() {
                    if tv.is_empty() {
                        return Ok(r.clone());
                    }
                    let mut out = Vec::with_capacity(tv.len() * (rv.len() + 1));
                    for item in tv {
                        out.extend_from_slice(rv);
                        out.push(item.clone());
                    }
                    return Ok(Value::Seq(Arc::from(out)));
                }
                let mut out = Vec::new();
                let mut i = 0usize;
                while i < tv.len() {
                    if i + sv.len() <= tv.len() && slice_eq(&tv[i..i + sv.len()], sv, span)? {
                        out.extend_from_slice(rv);
                        i += sv.len();
                    } else {
                        out.push(tv[i].clone());
                        i += 1;
                    }
                }
                Ok(Value::Seq(Arc::from(out)))
            } else {
                Err(type_err(
                    span,
                    "ReplaceAllSubSeqs arguments must be all sequences or all strings",
                ))
            }
        }
    }
}

/// `Relation!TransitiveClosure(R, S)`.
pub(crate) fn relation_transitive_closure(
    rel: &Value,
    set: &Value,
    span: Span,
) -> EvalResult<Value> {
    let elems = set.enumerate_at(span)?;
    let n = elems.len();
    if n == 0 {
        return Ok(Value::empty_seq());
    }
    let mut adj = vec![false; n * n];
    for (i, u) in elems.iter().enumerate() {
        for (j, v) in elems.iter().enumerate() {
            let pair = Value::Seq(Arc::from(vec![u.clone(), v.clone()]));
            let res = rel.apply(&pair, span)?;
            let b = as_bool(&res, span, "Relation must map pairs to BOOLEAN")?;
            adj[i * n + j] = b;
        }
    }
    for k in 0..n {
        for i in 0..n {
            if adj[i * n + k] {
                for j in 0..n {
                    if adj[k * n + j] {
                        adj[i * n + j] = true;
                    }
                }
            }
        }
    }
    let mut entries = Vec::with_capacity(n * n);
    for (i, u) in elems.iter().enumerate() {
        for (j, v) in elems.iter().enumerate() {
            let pair = Value::Seq(Arc::from(vec![u.clone(), v.clone()]));
            entries.push((pair, Value::Bool(adj[i * n + j])));
        }
    }
    Value::make_func(entries, span)
}

fn non_neg_int(val: &Value, span: Span, op_name: &str) -> EvalResult<u64> {
    let n = as_int(val, span, &format!("{op_name} requires integer operands"))?;
    if n < 0 {
        return Err(eval_err(
            span,
            format!("{op_name} requires non-negative integers, got {n}"),
        ));
    }
    Ok(u64::try_from(n).expect("checked n >= 0"))
}

pub(crate) fn bitwise_and_i64(a: i64, b: i64, span: Span) -> EvalResult<i64> {
    if a < 0 || b < 0 {
        return Err(eval_err(span, "Bitwise & requires non-negative integers"));
    }
    Ok((a.cast_unsigned() & b.cast_unsigned()).cast_signed())
}

pub(crate) fn bitwise_or_i64(a: i64, b: i64, span: Span) -> EvalResult<i64> {
    if a < 0 || b < 0 {
        return Err(eval_err(span, "Bitwise | requires non-negative integers"));
    }
    Ok((a.cast_unsigned() | b.cast_unsigned()).cast_signed())
}

pub(crate) fn bitwise_xor_i64(a: i64, b: i64, span: Span) -> EvalResult<i64> {
    if a < 0 || b < 0 {
        return Err(eval_err(span, "Bitwise ^^ requires non-negative integers"));
    }
    Ok((a.cast_unsigned() ^ b.cast_unsigned()).cast_signed())
}

pub(crate) fn bitwise_not_i64(a: i64, span: Span) -> EvalResult<i64> {
    if a < 0 {
        return Err(eval_err(
            span,
            "Bitwise Not requires a non-negative integer",
        ));
    }
    let ua = a.cast_unsigned();
    if ua == 0 {
        return Ok(0);
    }
    let width = 64 - ua.leading_zeros();
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    Ok((!ua & mask).cast_signed())
}

pub(crate) fn bitwise_shiftr_i64(n: i64, pos: i64, span: Span) -> EvalResult<i64> {
    if n < 0 || pos < 0 {
        return Err(eval_err(
            span,
            "Bitwise shiftR requires non-negative integers",
        ));
    }
    if pos >= 64 {
        Ok(0)
    } else {
        let shift = u32::try_from(pos).expect("checked 0 <= pos < 64");
        Ok((n.cast_unsigned() >> shift).cast_signed())
    }
}

pub(crate) fn bitwise_and(a: &Value, b: &Value, span: Span) -> EvalResult<Value> {
    let x = non_neg_int(a, span, "&")?;
    let y = non_neg_int(b, span, "&")?;
    Ok(Value::Int((x & y).cast_signed()))
}

pub(crate) fn bitwise_or(a: &Value, b: &Value, span: Span) -> EvalResult<Value> {
    let x = non_neg_int(a, span, "|")?;
    let y = non_neg_int(b, span, "|")?;
    Ok(Value::Int((x | y).cast_signed()))
}

pub(crate) fn bitwise_xor(a: &Value, b: &Value, span: Span) -> EvalResult<Value> {
    let x = non_neg_int(a, span, "^^")?;
    let y = non_neg_int(b, span, "^^")?;
    Ok(Value::Int((x ^ y).cast_signed()))
}

pub(crate) fn bitwise_not(a: &Value, span: Span) -> EvalResult<Value> {
    let n = as_int(a, span, "Bitwise Not requires an integer")?;
    Ok(Value::Int(bitwise_not_i64(n, span)?))
}

pub(crate) fn bitwise_shiftr(n: &Value, pos: &Value, span: Span) -> EvalResult<Value> {
    let x = as_int(n, span, "Bitwise shiftR requires integers")?;
    let p = as_int(pos, span, "Bitwise shiftR requires integers")?;
    Ok(Value::Int(bitwise_shiftr_i64(x, p, span)?))
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// `Combinatorics!choose(n, k)` using exact GCD-reduced `u128` arithmetic.
pub(crate) fn combinatorics_choose_i64(n: i64, k: i64, span: Span) -> EvalResult<i64> {
    if n < 0 || k < 0 {
        return Err(eval_err(
            span,
            format!("Combinatorics!choose requires non-negative integers, got ({n}, {k})"),
        ));
    }
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    let n_u = u128::try_from(n).expect("checked n >= 0");
    let k_u = u128::try_from(k).expect("checked k >= 0");
    let mut res: u128 = 1;
    for i in 1..=k_u {
        let num = n_u - k_u + i;
        let den = i;
        let g1 = gcd_u128(num, den);
        let num_r = num / g1;
        let den_r = den / g1;
        let g2 = gcd_u128(res, den_r);
        res = (res / g2)
            .checked_mul(num_r / (den_r / g2))
            .ok_or_else(|| eval_err(span, "Combinatorics!choose overflow"))?;
    }
    i64::try_from(res).map_err(|_| eval_err(span, "Combinatorics!choose result exceeds i64"))
}

pub(crate) fn combinatorics_choose(n_val: &Value, k_val: &Value, span: Span) -> EvalResult<Value> {
    let n = as_int(n_val, span, "choose arguments must be integers")?;
    let k = as_int(k_val, span, "choose arguments must be integers")?;
    Ok(Value::Int(combinatorics_choose_i64(n, k, span)?))
}

/// `DyadicRationals!LOCAL Reduce(p)`.
pub(crate) fn dyadic_reduce(p: &Value, intern: &InternTable, span: Span) -> EvalResult<Value> {
    let num_id = intern.intern_str("num");
    let den_id = intern.intern_str("den");
    let (num_v, den_v) = match p {
        Value::Record(fields) => {
            let n = fields
                .iter()
                .find(|(k, _)| *k == num_id)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| type_err(span, "DyadicRational record missing field `num`"))?;
            let d = fields
                .iter()
                .find(|(k, _)| *k == den_id)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| type_err(span, "DyadicRational record missing field `den`"))?;
            (n, d)
        }
        _ => {
            return Err(type_err(
                span,
                "first argument of Reduce should be a record",
            ));
        }
    };
    let num = as_int(&num_v, span, "DyadicRational num must be an integer")?;
    let den = as_int(&den_v, span, "DyadicRational den must be an integer")?;
    if den == 0 {
        return Err(eval_err(span, "DyadicRational denominator cannot be 0"));
    }
    let (rn, rd) = if num == 0 {
        (0i64, 1i64)
    } else {
        let g = gcd_u128(
            u128::from(num.unsigned_abs()),
            u128::from(den.unsigned_abs()),
        );
        let g_i = i128::try_from(g).expect("gcd fits i128");
        let mut sn = i128::from(num) / g_i;
        let mut sd = i128::from(den) / g_i;
        if sd < 0 {
            sn = -sn;
            sd = -sd;
        }
        (
            i64::try_from(sn).map_err(|_| eval_err(span, "DyadicRational num overflow"))?,
            i64::try_from(sd).map_err(|_| eval_err(span, "DyadicRational den overflow"))?,
        )
    };
    Ok(Value::make_record(vec![
        (num_id, Value::Int(rn)),
        (den_id, Value::Int(rd)),
    ]))
}

/// `VectorClocks!CausalOrder(log, clock(_), node(_), domain(_))`.
pub(crate) fn causal_order(
    log: &Value,
    span: Span,
    mut dispatch: impl FnMut(u8, Value) -> EvalResult<Value>,
) -> EvalResult<Value> {
    let items = as_seq(log, span, "CausalOrder first argument must be a sequence")?;
    let n = items.len();
    if n <= 1 {
        return Ok(log.clone());
    }
    let mut clocks: Vec<BTreeMap<Value, i64>> = Vec::with_capacity(n);
    let mut node_times: Vec<i64> = Vec::with_capacity(n);
    for item in items {
        let vc = dispatch(0, item.clone())?;
        let nd = dispatch(1, item.clone())?;
        let dom_val = dispatch(2, vc.clone())?;
        let dom_elems = dom_val.enumerate_at(span)?;
        let mut map = BTreeMap::new();
        for k in dom_elems {
            let t = as_int(
                &vc.apply(&k, span)?,
                span,
                "VectorClock entry must be an integer",
            )?;
            map.insert(k, t);
        }
        let own_t = map.get(&nd).copied().unwrap_or(0);
        node_times.push(own_t);
        clocks.push(map);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            if vc_strictly_before(&clocks[i], &clocks[j]) {
                adj[i].push(j);
                indeg[j] += 1;
            }
        }
    }

    let mut ready: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    for i in 0..n {
        if indeg[i] == 0 {
            ready.push(Reverse((node_times[i], i)));
        }
    }
    let mut out = Vec::with_capacity(n);
    while let Some(Reverse((_, u))) = ready.pop() {
        out.push(items[u].clone());
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push(Reverse((node_times[v], v)));
            }
        }
    }
    if out.len() != n {
        return Err(eval_err(
            span,
            "CausalOrder: cyclic vector clock dependencies",
        ));
    }
    Ok(Value::Seq(Arc::from(out)))
}

fn vc_strictly_before(a: &BTreeMap<Value, i64>, b: &BTreeMap<Value, i64>) -> bool {
    let mut strictly_less = false;
    for (k, &va) in a {
        let vb = b.get(k).copied().unwrap_or(0);
        if va > vb {
            return false;
        }
        if va < vb {
            strictly_less = true;
        }
    }
    for (k, &vb) in b {
        if !a.contains_key(k) {
            if 0 > vb {
                return false;
            }
            if 0 < vb {
                strictly_less = true;
            }
        }
    }
    strictly_less
}

struct GraphAdj {
    nodes: Vec<Value>,
    adj: Vec<Vec<usize>>,
    rev_adj: Vec<Vec<usize>>,
}

fn extract_graph_adj(
    graph: &Value,
    directed: bool,
    intern: &InternTable,
    span: Span,
) -> EvalResult<GraphAdj> {
    let node_id = intern.intern_str("node");
    let edge_id = intern.intern_str("edge");
    let (node_set, edge_set) = match graph {
        Value::Record(fields) => {
            let n = fields
                .iter()
                .find(|(k, _)| *k == node_id)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| type_err(span, "Graph record missing field `node`"))?;
            let e = fields
                .iter()
                .find(|(k, _)| *k == edge_id)
                .map(|(_, v)| v.clone())
                .ok_or_else(|| type_err(span, "Graph record missing field `edge`"))?;
            (n, e)
        }
        _ => return Err(type_err(span, "Graph argument must be a record")),
    };
    let nodes = node_set.enumerate_at(span)?;
    let edges = edge_set.enumerate_at(span)?;
    let mut idx_by_node: BTreeMap<Value, usize> = BTreeMap::new();
    for (idx, node) in nodes.iter().enumerate() {
        idx_by_node.insert(node.clone(), idx);
    }
    let lookup_node = |v: &Value| -> EvalResult<Option<usize>> {
        if !v.has_lazy_set() {
            return Ok(idx_by_node.get(v).copied());
        }
        for (idx, node) in nodes.iter().enumerate() {
            if node.tla_eq(v, span)? {
                return Ok(Some(idx));
            }
        }
        Ok(None)
    };
    let mut adj = vec![Vec::new(); nodes.len()];
    let mut rev_adj = vec![Vec::new(); nodes.len()];
    for edge in edges {
        if directed {
            if let Value::Seq(tup) = edge
                && tup.len() == 2
                && let (Some(u), Some(v)) = (lookup_node(&tup[0])?, lookup_node(&tup[1])?)
            {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                }
                if !rev_adj[v].contains(&u) {
                    rev_adj[v].push(u);
                }
            }
        } else if let Ok(parts) = edge.enumerate_at(span)
            && parts.len() == 2
            && let (Some(u), Some(v)) = (lookup_node(&parts[0])?, lookup_node(&parts[1])?)
        {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
            if !adj[v].contains(&u) {
                adj[v].push(u);
            }
            if !rev_adj[u].contains(&v) {
                rev_adj[u].push(v);
            }
            if !rev_adj[v].contains(&u) {
                rev_adj[v].push(u);
            }
        }
    }
    Ok(GraphAdj {
        nodes,
        adj,
        rev_adj,
    })
}

fn find_node_index(nodes: &[Value], target: &Value, span: Span) -> EvalResult<Option<usize>> {
    for (i, n) in nodes.iter().enumerate() {
        if n.tla_eq(target, span)? {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

fn bfs_reachable(adj: &[Vec<usize>], start: usize) -> Vec<bool> {
    let mut seen = vec![false; adj.len()];
    let mut q = VecDeque::new();
    seen[start] = true;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                q.push_back(v);
            }
        }
    }
    seen
}

fn collect_simple_paths(graph_adj: &GraphAdj, span: Span) -> EvalResult<Value> {
    fn dfs(
        graph_adj: &GraphAdj,
        node_idx: usize,
        visited: &mut [bool],
        stack: &mut Vec<Value>,
        out: &mut Vec<Value>,
    ) {
        visited[node_idx] = true;
        stack.push(graph_adj.nodes[node_idx].clone());
        out.push(Value::Seq(Arc::from(stack.clone())));
        for &next_idx in &graph_adj.adj[node_idx] {
            if !visited[next_idx] {
                dfs(graph_adj, next_idx, visited, stack, out);
            }
        }
        stack.pop();
        visited[node_idx] = false;
    }

    let node_count = graph_adj.nodes.len();
    if node_count == 0 {
        return Ok(Value::empty_set());
    }
    let mut out = Vec::new();
    let mut visited = vec![false; node_count];
    let mut stack = Vec::new();
    for start in 0..node_count {
        dfs(graph_adj, start, &mut visited, &mut stack, &mut out);
    }
    Value::make_set(out, span)
}

pub(crate) fn graphs_simple_path(
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let graph_adj = extract_graph_adj(graph, true, intern, span)?;
    collect_simple_paths(&graph_adj, span)
}

pub(crate) fn graphs_are_connected_in(
    src_node: &Value,
    dst_node: &Value,
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let graph_adj = extract_graph_adj(graph, true, intern, span)?;
    let Some(src_idx) = find_node_index(&graph_adj.nodes, src_node, span)? else {
        return Ok(Value::Bool(false));
    };
    let Some(dst_idx) = find_node_index(&graph_adj.nodes, dst_node, span)? else {
        return Ok(Value::Bool(false));
    };
    if src_idx == dst_idx {
        return Ok(Value::Bool(true));
    }
    let reach = bfs_reachable(&graph_adj.adj, src_idx);
    Ok(Value::Bool(reach[dst_idx]))
}

pub(crate) fn graphs_is_strongly_connected(
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let graph_adj = extract_graph_adj(graph, true, intern, span)?;
    if graph_adj.nodes.is_empty() {
        return Ok(Value::Bool(true));
    }
    let fwd = bfs_reachable(&graph_adj.adj, 0);
    if !fwd.into_iter().all(|b| b) {
        return Ok(Value::Bool(false));
    }
    let bwd = bfs_reachable(&graph_adj.rev_adj, 0);
    Ok(Value::Bool(bwd.into_iter().all(|b| b)))
}

pub(crate) fn undirected_simple_path(
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let graph_adj = extract_graph_adj(graph, false, intern, span)?;
    collect_simple_paths(&graph_adj, span)
}

pub(crate) fn undirected_are_connected_in(
    src_node: &Value,
    dst_node: &Value,
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let graph_adj = extract_graph_adj(graph, false, intern, span)?;
    let Some(src_idx) = find_node_index(&graph_adj.nodes, src_node, span)? else {
        return Ok(Value::Bool(false));
    };
    let Some(dst_idx) = find_node_index(&graph_adj.nodes, dst_node, span)? else {
        return Ok(Value::Bool(false));
    };
    if src_idx == dst_idx {
        return Ok(Value::Bool(true));
    }
    let reach = bfs_reachable(&graph_adj.adj, src_idx);
    Ok(Value::Bool(reach[dst_idx]))
}

pub(crate) fn undirected_connected_components(
    graph: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Value> {
    let g = extract_graph_adj(graph, false, intern, span)?;
    let n = g.nodes.len();
    if n == 0 {
        return Ok(Value::empty_set());
    }
    let mut seen = vec![false; n];
    let mut comps = Vec::new();
    for i in 0..n {
        if seen[i] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        seen[i] = true;
        q.push_back(i);
        while let Some(u) = q.pop_front() {
            comp.push(g.nodes[u].clone());
            for &v in &g.adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        comps.push(Value::make_set(comp, span)?);
    }
    let _ = HashSet::<usize>::new;
    Value::make_set(comps, span)
}
