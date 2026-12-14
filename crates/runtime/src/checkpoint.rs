//! Binary checkpoint/recovery (`-checkpoint` / `-recover` `vars.chkpt`) for BFS.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use eistla_ir::{
    AtomId, Binder, BinderPattern, BuiltinSet, CompiledSpec, EvalContext, HirExpr, InternTable,
    LazyFuncEvalWireRepr, LazyFuncWireRepr, LazySet, LocalId, LocalOpDef, OpId, SetPredWireBinding,
    SetPredWireCallable, SetPredWireRepr, SetPredWireView, Span, State, Value,
};

use crate::bfs::ParentEntry;
use crate::eval::{build_runtime_lazy_func_from_wire, build_runtime_set_pred_from_wire_with_base};

const CHKPT_MAGIC: &[u8; 16] = b"EISTLA_CHKPT_V1\0";
const CHKPT_MAGIC_V2: &[u8; 16] = b"EISTLA_CHKPT_V2\0";

pub struct RecoveredCheckpoint {
    pub states_generated: u64,
    pub max_depth: usize,
    pub fps: Vec<u128>,
    pub parent_store: Vec<ParentEntry>,
    pub frontier: Vec<u32>,
    pub liveness_edges: Vec<(usize, usize, String)>,
    pub liveness_edge_targets: Vec<(usize, usize, State, String)>,
    pub liveness_init_states: Vec<State>,
}

/// Writes binary checkpoint state (`vars.chkpt`) for BFS resumption.
///
/// # Errors
///
/// Returns an error string if the checkpoint directory or file cannot be written.
#[allow(clippy::too_many_arguments)]
pub fn write_checkpoint(
    dir: &Path,
    states_generated: u64,
    max_depth: usize,
    fps: &[u128],
    parent_store: &[ParentEntry],
    frontier: &[u32],
    liveness_edges: &[(usize, usize, String)],
    liveness_edge_targets: &[(usize, usize, State, String)],
    liveness_init_states: &[State],
    intern: &InternTable,
) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create checkpoint dir {}: {e}", dir.display()))?;
    let tmp_path = dir.join("vars.chkpt.tmp");
    let final_path = dir.join("vars.chkpt");
    let file = File::create(&tmp_path).map_err(|e| {
        format!(
            "Failed to create checkpoint file {}: {e}",
            tmp_path.display()
        )
    })?;
    let mut w = BufWriter::new(file);

    let write_res: Result<(), String> = (|| {
        w.write_all(CHKPT_MAGIC_V2).map_err(|e| e.to_string())?;
        write_u64(&mut w, states_generated)?;
        write_u64(&mut w, u64::try_from(max_depth).unwrap_or(u64::MAX))?;

        write_u64(&mut w, u64::try_from(fps.len()).unwrap_or(u64::MAX))?;
        for &fp in fps {
            w.write_all(&fp.to_le_bytes()).map_err(|e| e.to_string())?;
        }

        write_u64(&mut w, u64::try_from(frontier.len()).unwrap_or(u64::MAX))?;
        for &sid in frontier {
            write_u32(&mut w, sid)?;
        }

        write_u64(
            &mut w,
            u64::try_from(parent_store.len()).unwrap_or(u64::MAX),
        )?;
        for entry in parent_store {
            write_u32(&mut w, entry.parent)?;
            write_str(&mut w, &entry.action_label)?;
            write_u64(
                &mut w,
                u64::try_from(entry.state.0.len()).unwrap_or(u64::MAX),
            )?;
            for v in &entry.state.0 {
                write_value(&mut w, v, intern)?;
            }
        }

        write_u64(
            &mut w,
            u64::try_from(liveness_edges.len()).unwrap_or(u64::MAX),
        )?;
        for (src, dst, label) in liveness_edges {
            write_u64(&mut w, u64::try_from(*src).unwrap_or(u64::MAX))?;
            write_u64(&mut w, u64::try_from(*dst).unwrap_or(u64::MAX))?;
            write_str(&mut w, label)?;
        }

        write_u64(
            &mut w,
            u64::try_from(liveness_edge_targets.len()).unwrap_or(u64::MAX),
        )?;
        for (src, dst, state, label) in liveness_edge_targets {
            write_u64(&mut w, u64::try_from(*src).unwrap_or(u64::MAX))?;
            write_u64(&mut w, u64::try_from(*dst).unwrap_or(u64::MAX))?;
            write_str(&mut w, label)?;
            write_u64(&mut w, u64::try_from(state.0.len()).unwrap_or(u64::MAX))?;
            for v in &state.0 {
                write_value(&mut w, v, intern)?;
            }
        }
        write_u64(
            &mut w,
            u64::try_from(liveness_init_states.len()).unwrap_or(u64::MAX),
        )?;
        for state in liveness_init_states {
            write_u64(&mut w, u64::try_from(state.0.len()).unwrap_or(u64::MAX))?;
            for v in &state.0 {
                write_value(&mut w, v, intern)?;
            }
        }
        w.flush().map_err(|e| e.to_string())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        if !final_path.exists() {
            let _ = fs::remove_dir(dir);
        }
        return Err(format!("Failed writing checkpoint: {err}"));
    }
    drop(w);
    fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        if !final_path.exists() {
            let _ = fs::remove_dir(dir);
        }
        format!("Failed finalizing checkpoint {}: {e}", final_path.display())
    })
}

/// Reads a binary checkpoint file (`vars.chkpt`) from `dir`.
///
/// # Errors
///
/// Returns an error string if `vars.chkpt` is missing, malformed, or fails decoding.
#[allow(clippy::too_many_lines)]
pub fn read_checkpoint(
    dir: &Path,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<RecoveredCheckpoint, String> {
    let chkpt_path = dir.join("vars.chkpt");
    let file = File::open(&chkpt_path).map_err(|e| {
        format!(
            "Cannot recover from checkpoint {}: {e}",
            chkpt_path.display()
        )
    })?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 16];
    r.read_exact(&mut magic)
        .map_err(|e| format!("Invalid checkpoint header in {}: {e}", chkpt_path.display()))?;
    let is_v2 = if &magic == CHKPT_MAGIC_V2 {
        true
    } else if &magic == CHKPT_MAGIC {
        false
    } else {
        return Err(format!(
            "Unrecognized checkpoint format in {}",
            chkpt_path.display()
        ));
    };

    let states_generated = read_u64(&mut r)?;
    let max_depth = usize::try_from(read_u64(&mut r)?)
        .map_err(|_| "Checkpoint max_depth overflow".to_owned())?;

    let fp_len = usize::try_from(read_u64(&mut r)?)
        .map_err(|_| "Checkpoint fp count overflow".to_owned())?;
    let mut fps = Vec::with_capacity(fp_len);
    for _ in 0..fp_len {
        let mut buf = [0u8; 16];
        r.read_exact(&mut buf).map_err(|e| e.to_string())?;
        fps.push(u128::from_le_bytes(buf));
    }

    let front_len = usize::try_from(read_u64(&mut r)?)
        .map_err(|_| "Checkpoint frontier count overflow".to_owned())?;
    let mut frontier = Vec::with_capacity(front_len);
    for _ in 0..front_len {
        frontier.push(read_u32(&mut r)?);
    }

    let store_len = usize::try_from(read_u64(&mut r)?)
        .map_err(|_| "Checkpoint parent_store count overflow".to_owned())?;
    let mut parent_store = Vec::with_capacity(store_len);
    for _ in 0..store_len {
        let parent = read_u32(&mut r)?;
        let action_label = read_str(&mut r)?;
        let n_vars = usize::try_from(read_u64(&mut r)?)
            .map_err(|_| "Checkpoint state var count overflow".to_owned())?;
        let mut vars = Vec::with_capacity(n_vars);
        for _ in 0..n_vars {
            vars.push(read_value(&mut r, intern, spec, eval_ctx)?);
        }
        parent_store.push(ParentEntry {
            parent,
            action_label,
            state: State(vars.into_boxed_slice()),
        });
    }

    let (liveness_edges, liveness_edge_targets, liveness_init_states) = if is_v2 {
        let edge_len = usize::try_from(read_u64(&mut r)?)
            .map_err(|_| "Checkpoint liveness_edges count overflow".to_owned())?;
        let mut edges = Vec::with_capacity(edge_len);
        for _ in 0..edge_len {
            let src = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint edge src overflow".to_owned())?;
            let dst = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint edge dst overflow".to_owned())?;
            let label = read_str(&mut r)?;
            edges.push((src, dst, label));
        }

        let target_len = usize::try_from(read_u64(&mut r)?)
            .map_err(|_| "Checkpoint liveness_edge_targets count overflow".to_owned())?;
        let mut targets = Vec::with_capacity(target_len);
        for _ in 0..target_len {
            let src = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint target src overflow".to_owned())?;
            let dst = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint target dst overflow".to_owned())?;
            let label = read_str(&mut r)?;
            let n_vars = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint target state var count overflow".to_owned())?;
            let mut vars = Vec::with_capacity(n_vars);
            for _ in 0..n_vars {
                vars.push(read_value(&mut r, intern, spec, eval_ctx)?);
            }
            targets.push((src, dst, State(vars.into_boxed_slice()), label));
        }
        let mut init_states = Vec::new();
        if !r.fill_buf().map_err(|e| e.to_string())?.is_empty() {
            let init_len = usize::try_from(read_u64(&mut r)?)
                .map_err(|_| "Checkpoint liveness_init_states count overflow".to_owned())?;
            init_states.reserve(init_len);
            for _ in 0..init_len {
                let n_vars = usize::try_from(read_u64(&mut r)?)
                    .map_err(|_| "Checkpoint init state var count overflow".to_owned())?;
                let mut vars = Vec::with_capacity(n_vars);
                for _ in 0..n_vars {
                    vars.push(read_value(&mut r, intern, spec, eval_ctx)?);
                }
                init_states.push(State(vars.into_boxed_slice()));
            }
        }
        (edges, targets, init_states)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    Ok(RecoveredCheckpoint {
        states_generated,
        max_depth,
        fps,
        parent_store,
        frontier,
        liveness_edges,
        liveness_edge_targets,
        liveness_init_states,
    })
}

fn write_u8(w: &mut impl Write, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(|e| e.to_string())
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_i64(w: &mut impl Write, v: i64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_i128(w: &mut impl Write, v: i128) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_str(w: &mut impl Write, s: &str) -> Result<(), String> {
    write_u64(w, u64::try_from(s.len()).unwrap_or(u64::MAX))?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

fn read_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf[0])
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64(r: &mut impl Read) -> Result<i64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(i64::from_le_bytes(buf))
}

fn read_i128(r: &mut impl Read) -> Result<i128, String> {
    let mut buf = [0u8; 16];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(i128::from_le_bytes(buf))
}

fn read_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(buf))
}

fn write_u16(w: &mut impl Write, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_bytes(w: &mut impl Write, b: &[u8]) -> Result<(), String> {
    write_u64(w, u64::try_from(b.len()).unwrap_or(u64::MAX))?;
    w.write_all(b).map_err(|e| e.to_string())
}

fn read_bytes(r: &mut impl Read) -> Result<Vec<u8>, String> {
    let len =
        usize::try_from(read_u64(r)?).map_err(|_| "Checkpoint byte slice too large".to_owned())?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn read_str(r: &mut impl Read) -> Result<String, String> {
    let len =
        usize::try_from(read_u64(r)?).map_err(|_| "Checkpoint string too large".to_owned())?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}

fn write_utf16_units(w: &mut impl Write, units: &[u16]) -> Result<(), String> {
    write_u64(w, u64::try_from(units.len()).unwrap_or(u64::MAX))?;
    for &u in units {
        write_u16(w, u)?;
    }
    Ok(())
}

fn read_utf16_units(r: &mut impl Read) -> Result<Vec<u16>, String> {
    let len = usize::try_from(read_u64(r)?)
        .map_err(|_| "Checkpoint UTF-16 string too large".to_owned())?;
    let mut units = Vec::with_capacity(len.min(4096));
    for _ in 0..len {
        units.push(read_u16(r)?);
    }
    Ok(units)
}

#[allow(clippy::too_many_lines)]
fn write_value(w: &mut impl Write, val: &Value, intern: &InternTable) -> Result<(), String> {
    match val {
        Value::Bool(b) => {
            write_u8(w, 1)?;
            write_u8(w, u8::from(*b))
        }
        Value::Int(n) => {
            write_u8(w, 2)?;
            write_i64(w, *n)
        }
        Value::Real(n, d) => {
            write_u8(w, 3)?;
            write_i128(w, i128::from(*n))?;
            write_i128(w, i128::from(*d))
        }
        Value::Infinity(neg) => {
            write_u8(w, 4)?;
            write_u8(w, u8::from(*neg))
        }
        Value::Str(sid) => {
            if intern.has_unpaired_surrogate(*sid) {
                write_u8(w, 25)?;
                write_utf16_units(w, &intern.get_str_utf16(*sid))
            } else {
                write_u8(w, 5)?;
                write_str(w, &intern.get_str(*sid))
            }
        }
        Value::Atom(aid) => {
            write_u8(w, 6)?;
            write_str(w, &intern.get_atom(*aid))
        }
        Value::AtomSet(mask) => {
            write_u8(w, 7)?;
            let mut bits = *mask;
            write_u32(w, bits.count_ones())?;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let aid = AtomId(u16::try_from(b).unwrap_or(0));
                write_str(w, &intern.get_atom(aid))?;
            }
            Ok(())
        }
        Value::IntRange(lo, hi) => {
            write_u8(w, 8)?;
            write_i64(w, *lo)?;
            write_i64(w, *hi)
        }
        Value::Set(items) => {
            write_u8(w, 9)?;
            write_u64(w, u64::try_from(items.len()).unwrap_or(u64::MAX))?;
            for it in items.iter() {
                write_value(w, it, intern)?;
            }
            Ok(())
        }
        Value::Seq(items) => {
            write_u8(w, 10)?;
            write_u64(w, u64::try_from(items.len()).unwrap_or(u64::MAX))?;
            for it in items.iter() {
                write_value(w, it, intern)?;
            }
            Ok(())
        }
        Value::Record(fields) => {
            if fields
                .iter()
                .any(|(k, _)| intern.has_unpaired_surrogate(*k))
            {
                write_u8(w, 26)?;
                write_u64(w, u64::try_from(fields.len()).unwrap_or(u64::MAX))?;
                for (k, v) in fields.iter() {
                    write_utf16_units(w, &intern.get_str_utf16(*k))?;
                    write_value(w, v, intern)?;
                }
            } else {
                write_u8(w, 11)?;
                write_u64(w, u64::try_from(fields.len()).unwrap_or(u64::MAX))?;
                for (k, v) in fields.iter() {
                    write_str(w, &intern.get_str(*k))?;
                    write_value(w, v, intern)?;
                }
            }
            Ok(())
        }
        Value::AtomFunc(entries) => {
            write_u8(w, 12)?;
            write_u64(w, u64::try_from(entries.len()).unwrap_or(u64::MAX))?;
            for (k, v) in entries.iter() {
                write_str(w, &intern.get_atom(*k))?;
                write_value(w, v, intern)?;
            }
            Ok(())
        }
        Value::Func(entries) => {
            write_u8(w, 13)?;
            write_u64(w, u64::try_from(entries.len()).unwrap_or(u64::MAX))?;
            for (k, v) in entries.iter() {
                write_value(w, k, intern)?;
                write_value(w, v, intern)?;
            }
            Ok(())
        }
        Value::LazySet(lazy) => {
            if lazy.is_finite()
                && val.allows_empty_cross_enum(Span::default())
                && !val.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canon) = val.to_canonical_with_span(Span::default())
                && !matches!(canon, Value::LazySet(_))
            {
                return write_value(w, &canon, intern);
            }
            match lazy.as_ref() {
                LazySet::Builtin(b) => {
                    write_u8(w, 14)?;
                    let tag = match b {
                        BuiltinSet::Nat => 0,
                        BuiltinSet::Int => 1,
                        BuiltinSet::Str => 2,
                        BuiltinSet::Real => 3,
                        BuiltinSet::Any => 4,
                    };
                    write_u8(w, tag)
                }
                LazySet::Subset(base) => {
                    write_u8(w, 15)?;
                    write_value(w, base, intern)
                }
                LazySet::FuncSet { domain, codomain } => {
                    write_u8(w, 16)?;
                    write_value(w, domain, intern)?;
                    write_value(w, codomain, intern)
                }
                LazySet::Seq(base) => {
                    write_u8(w, 17)?;
                    write_value(w, base, intern)
                }
                LazySet::RecordSet(fields) => {
                    if fields
                        .iter()
                        .any(|(k, _)| intern.has_unpaired_surrogate(*k))
                    {
                        write_u8(w, 27)?;
                        write_u64(w, u64::try_from(fields.len()).unwrap_or(u64::MAX))?;
                        for (k, v) in fields.iter() {
                            write_utf16_units(w, &intern.get_str_utf16(*k))?;
                            write_value(w, v, intern)?;
                        }
                    } else {
                        write_u8(w, 18)?;
                        write_u64(w, u64::try_from(fields.len()).unwrap_or(u64::MAX))?;
                        for (k, v) in fields.iter() {
                            write_str(w, &intern.get_str(*k))?;
                            write_value(w, v, intern)?;
                        }
                    }
                    Ok(())
                }
                LazySet::Cross(parts) => {
                    write_u8(w, 19)?;
                    write_u64(w, u64::try_from(parts.len()).unwrap_or(u64::MAX))?;
                    for p in parts.iter() {
                        write_value(w, p, intern)?;
                    }
                    Ok(())
                }
                LazySet::Union(parts) => {
                    write_u8(w, 20)?;
                    write_u64(w, u64::try_from(parts.len()).unwrap_or(u64::MAX))?;
                    for p in parts.iter() {
                        write_value(w, p, intern)?;
                    }
                    Ok(())
                }
                LazySet::Intersect(parts) => {
                    write_u8(w, 21)?;
                    write_u64(w, u64::try_from(parts.len()).unwrap_or(u64::MAX))?;
                    for p in parts.iter() {
                        write_value(w, p, intern)?;
                    }
                    Ok(())
                }
                LazySet::Diff(lhs, rhs) => {
                    write_u8(w, 22)?;
                    write_value(w, lhs, intern)?;
                    write_value(w, rhs, intern)
                }
                LazySet::SetPred { base, pred } => {
                    let Some(repr) = pred.to_wire_repr() else {
                        return Err(
                            "Cannot serialize SetPred without wire representation into checkpoint"
                                .to_owned(),
                        );
                    };
                    write_u8(w, 23)?;
                    write_value(w, base, intern)?;
                    write_set_pred_repr(w, &repr, intern)
                }
                LazySet::Unnorm { items, .. } => {
                    write_u8(w, 24)?;
                    write_u64(w, u64::try_from(items.len()).unwrap_or(u64::MAX))?;
                    for p in items.iter() {
                        write_value(w, p, intern)?;
                    }
                    Ok(())
                }
            }
        }
        Value::LazyFunc(lf) => {
            let dom = lf.eval.domain();
            if dom.allows_empty_cross_enum(Span::default())
                && !dom.exceeds_enum_limit(Span::default()).unwrap_or(true)
                && let Ok(canon) = val.to_canonical_func(Span::default())
            {
                return write_value(w, &canon, intern);
            }
            if let Some(repr) = lf.to_wire_repr() {
                return write_lazy_func_repr(w, &repr, intern);
            }
            let canon = val
                .to_canonical_func(Span::default())
                .map_err(|e| format!("Cannot serialize LazyFunc into checkpoint: {e}"))?;
            write_value(w, &canon, intern)
        }
    }
}

fn write_opt_value(
    w: &mut impl Write,
    v: Option<&Value>,
    intern: &InternTable,
) -> Result<(), String> {
    match v {
        None => write_u8(w, 0),
        Some(val) => {
            write_u8(w, 1)?;
            write_value(w, val, intern)
        }
    }
}

fn write_wire_locals(
    w: &mut impl Write,
    locals: &[(LocalId, SetPredWireBinding)],
    intern: &InternTable,
) -> Result<(), String> {
    write_u64(w, u64::try_from(locals.len()).unwrap_or(u64::MAX))?;
    for (id, binding) in locals {
        write_u16(w, id.0)?;
        match binding {
            SetPredWireBinding::Val(v) => {
                write_u8(w, 0)?;
                write_value(w, v, intern)?;
            }
            SetPredWireBinding::Call(call) => {
                write_u8(w, 1)?;
                match call {
                    SetPredWireCallable::OpRef(op) => {
                        write_u8(w, 0)?;
                        write_u16(w, op.0)?;
                    }
                    SetPredWireCallable::Lambda {
                        params,
                        body,
                        captured,
                    } => {
                        write_u8(w, 1)?;
                        write_u64(w, u64::try_from(params.len()).unwrap_or(u64::MAX))?;
                        for p in params {
                            write_u16(w, p.0)?;
                        }
                        write_bytes(w, &body.to_bytes())?;
                        write_wire_locals(w, captured, intern)?;
                    }
                    SetPredWireCallable::LocalOp {
                        def,
                        siblings,
                        captured,
                    } => {
                        write_u8(w, 2)?;
                        write_bytes(w, &def.to_bytes())?;
                        write_u64(w, u64::try_from(siblings.len()).unwrap_or(u64::MAX))?;
                        for sib in siblings {
                            write_bytes(w, &sib.to_bytes())?;
                        }
                        write_wire_locals(w, captured, intern)?;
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
                write_u8(w, 2)?;
                write_bytes(w, &expr.to_bytes())?;
                write_wire_locals(w, captured, intern)?;
                write_u64(w, u64::try_from(siblings.len()).unwrap_or(u64::MAX))?;
                for sib in siblings {
                    write_bytes(w, &sib.to_bytes())?;
                }
                write_u8(w, u8::from(*in_prime))?;
                write_u8(w, u8::from(*memoize))?;
                match enabled_scope_id {
                    None => write_u8(w, 0)?,
                    Some(sid) => {
                        write_u8(w, 1)?;
                        write_u32(w, *sid)?;
                    }
                }
                write_opt_value(w, cached.as_ref(), intern)?;
            }
        }
    }
    Ok(())
}

fn write_set_pred_view(
    w: &mut impl Write,
    view: &SetPredWireView,
    intern: &InternTable,
) -> Result<(), String> {
    match view {
        SetPredWireView::Complete {
            cur,
            next,
            enabled_next,
            enabled_cur,
        } => {
            write_u8(w, 0)?;
            write_u64(w, u64::try_from(cur.len()).unwrap_or(u64::MAX))?;
            for slot in cur {
                write_opt_value(w, slot.as_ref(), intern)?;
            }
            match next {
                None => write_u8(w, 0)?,
                Some(slots) => {
                    write_u8(w, 1)?;
                    write_u64(w, u64::try_from(slots.len()).unwrap_or(u64::MAX))?;
                    for slot in slots {
                        write_opt_value(w, slot.as_ref(), intern)?;
                    }
                }
            }
            match enabled_next {
                None => write_u8(w, 0)?,
                Some((sid, slots)) => {
                    write_u8(w, 1)?;
                    write_u32(w, *sid)?;
                    write_u64(w, u64::try_from(slots.len()).unwrap_or(u64::MAX))?;
                    for slot in slots {
                        write_opt_value(w, slot.as_ref(), intern)?;
                    }
                }
            }
            write_u64(w, u64::try_from(enabled_cur.len()).unwrap_or(u64::MAX))?;
            for (sid, vals) in enabled_cur {
                write_u32(w, *sid)?;
                write_u64(w, u64::try_from(vals.len()).unwrap_or(u64::MAX))?;
                for v in vals {
                    write_value(w, v, intern)?;
                }
            }
        }
        SetPredWireView::PartialInit(slots) => {
            write_u8(w, 1)?;
            write_u64(w, u64::try_from(slots.len()).unwrap_or(u64::MAX))?;
            for slot in slots {
                write_opt_value(w, slot.as_ref(), intern)?;
            }
        }
    }
    Ok(())
}

fn write_lazy_func_repr(
    w: &mut impl Write,
    repr: &LazyFuncWireRepr,
    intern: &InternTable,
) -> Result<(), String> {
    match &repr.eval {
        LazyFuncEvalWireRepr::Const { domain, val } => {
            write_u8(w, 28)?;
            write_value(w, domain, intern)?;
            write_value(w, val, intern)?;
        }
        LazyFuncEvalWireRepr::Lambda { domain, entries } => {
            write_u8(w, 29)?;
            write_value(w, domain, intern)?;
            write_u64(w, u64::try_from(entries.len()).unwrap_or(u64::MAX))?;
            for (k, v) in entries {
                write_value(w, k, intern)?;
                write_value(w, v, intern)?;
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
            write_u8(w, 30)?;
            write_value(w, domain, intern)?;
            match self_local {
                None => write_u8(w, 0)?,
                Some(lid) => {
                    write_u8(w, 1)?;
                    write_u16(w, lid.0)?;
                }
            }
            write_u64(w, u64::try_from(binders.len()).unwrap_or(u64::MAX))?;
            for b in binders {
                write_bytes(w, &b.to_bytes())?;
            }
            write_bytes(w, &body.to_bytes())?;
            write_set_pred_view(w, view, intern)?;
            write_u8(w, u8::from(*in_prime))?;
            write_wire_locals(w, captured_locals, intern)?;
            write_u64(w, u64::try_from(solver_let_seqs.len()).unwrap_or(u64::MAX))?;
            for &seq in solver_let_seqs {
                write_u32(w, seq)?;
            }
            write_u64(w, u64::try_from(atom_perm.len()).unwrap_or(u64::MAX))?;
            for &(orig, mapped) in atom_perm {
                write_str(w, &intern.get_atom(orig))?;
                write_str(w, &intern.get_atom(mapped))?;
            }
        }
    }
    write_u64(w, u64::try_from(repr.overrides.len()).unwrap_or(u64::MAX))?;
    for (k, v) in &repr.overrides {
        write_value(w, k, intern)?;
        write_value(w, v, intern)?;
    }
    Ok(())
}

fn write_set_pred_repr(
    w: &mut impl Write,
    repr: &SetPredWireRepr,
    intern: &InternTable,
) -> Result<(), String> {
    write_bytes(w, &repr.pattern.to_bytes())?;
    write_bytes(w, &repr.pred.to_bytes())?;
    write_u8(w, u8::from(repr.in_prime))?;
    write_set_pred_view(w, &repr.view, intern)?;
    write_wire_locals(w, &repr.captured_locals, intern)?;
    write_u64(
        w,
        u64::try_from(repr.solver_let_seqs.len()).unwrap_or(u64::MAX),
    )?;
    for &seq in &repr.solver_let_seqs {
        write_u32(w, seq)?;
    }
    write_u64(w, u64::try_from(repr.atom_perm.len()).unwrap_or(u64::MAX))?;
    for &(orig, mapped) in &repr.atom_perm {
        write_str(w, &intern.get_atom(orig))?;
        write_str(w, &intern.get_atom(mapped))?;
    }
    Ok(())
}

fn read_opt_value(
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<Option<Value>, String> {
    match read_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(read_value(r, intern, spec, eval_ctx)?)),
        other => Err(format!("Invalid checkpoint optional value tag {other}")),
    }
}

fn read_wire_locals(
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<Vec<(LocalId, SetPredWireBinding)>, String> {
    let len =
        usize::try_from(read_u64(r)?).map_err(|_| "Checkpoint locals too large".to_owned())?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let id = LocalId(read_u16(r)?);
        let binding = match read_u8(r)? {
            0 => SetPredWireBinding::Val(read_value(r, intern, spec, eval_ctx)?),
            1 => {
                let call = match read_u8(r)? {
                    0 => SetPredWireCallable::OpRef(OpId(read_u16(r)?)),
                    1 => {
                        let plen = usize::try_from(read_u64(r)?)
                            .map_err(|_| "Checkpoint lambda params too large".to_owned())?;
                        let mut params = Vec::with_capacity(plen);
                        for _ in 0..plen {
                            params.push(LocalId(read_u16(r)?));
                        }
                        let body = HirExpr::from_bytes(&read_bytes(r)?);
                        let captured = read_wire_locals(r, intern, spec, eval_ctx)?;
                        SetPredWireCallable::Lambda {
                            params,
                            body,
                            captured,
                        }
                    }
                    2 => {
                        let def = LocalOpDef::from_bytes(&read_bytes(r)?);
                        let slen = usize::try_from(read_u64(r)?)
                            .map_err(|_| "Checkpoint siblings too large".to_owned())?;
                        let mut siblings = Vec::with_capacity(slen);
                        for _ in 0..slen {
                            siblings.push(LocalOpDef::from_bytes(&read_bytes(r)?));
                        }
                        let captured = read_wire_locals(r, intern, spec, eval_ctx)?;
                        SetPredWireCallable::LocalOp {
                            def,
                            siblings,
                            captured,
                        }
                    }
                    other => return Err(format!("Invalid checkpoint callable tag {other}")),
                };
                SetPredWireBinding::Call(call)
            }
            2 => {
                let expr = HirExpr::from_bytes(&read_bytes(r)?);
                let captured = read_wire_locals(r, intern, spec, eval_ctx)?;
                let slen = usize::try_from(read_u64(r)?)
                    .map_err(|_| "Checkpoint lazy siblings too large".to_owned())?;
                let mut siblings = Vec::with_capacity(slen);
                for _ in 0..slen {
                    siblings.push(LocalOpDef::from_bytes(&read_bytes(r)?));
                }
                let in_prime = read_u8(r)? != 0;
                let memoize = read_u8(r)? != 0;
                let enabled_scope_id = match read_u8(r)? {
                    0 => None,
                    1 => Some(read_u32(r)?),
                    other => return Err(format!("Invalid checkpoint scope flag {other}")),
                };
                let cached = read_opt_value(r, intern, spec, eval_ctx)?;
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
            other => return Err(format!("Invalid checkpoint binding tag {other}")),
        };
        out.push((id, binding));
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn read_set_pred_view(
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<SetPredWireView, String> {
    match read_u8(r)? {
        0 => {
            let cur_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint cur len overflow".to_owned())?;
            let mut cur = Vec::with_capacity(cur_len);
            for _ in 0..cur_len {
                cur.push(read_opt_value(r, intern, spec, eval_ctx)?);
            }
            let next = match read_u8(r)? {
                0 => None,
                1 => {
                    let n_len = usize::try_from(read_u64(r)?)
                        .map_err(|_| "Checkpoint next len overflow".to_owned())?;
                    let mut slots = Vec::with_capacity(n_len);
                    for _ in 0..n_len {
                        slots.push(read_opt_value(r, intern, spec, eval_ctx)?);
                    }
                    Some(slots.into_boxed_slice())
                }
                other => return Err(format!("Invalid checkpoint view next tag {other}")),
            };
            let enabled_next = match read_u8(r)? {
                0 => None,
                1 => {
                    let sid = read_u32(r)?;
                    let e_len = usize::try_from(read_u64(r)?)
                        .map_err(|_| "Checkpoint enabled_next len overflow".to_owned())?;
                    let mut slots = Vec::with_capacity(e_len);
                    for _ in 0..e_len {
                        slots.push(read_opt_value(r, intern, spec, eval_ctx)?);
                    }
                    Some((sid, slots.into_boxed_slice()))
                }
                other => return Err(format!("Invalid checkpoint enabled_next tag {other}")),
            };
            let ec_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint enabled_cur len overflow".to_owned())?;
            let mut enabled_cur = Vec::with_capacity(ec_len);
            for _ in 0..ec_len {
                let sid = read_u32(r)?;
                let v_len = usize::try_from(read_u64(r)?)
                    .map_err(|_| "Checkpoint enabled_cur vals len overflow".to_owned())?;
                let mut vals = Vec::with_capacity(v_len);
                for _ in 0..v_len {
                    vals.push(read_value(r, intern, spec, eval_ctx)?);
                }
                enabled_cur.push((sid, vals.into_boxed_slice()));
            }
            Ok(SetPredWireView::Complete {
                cur: cur.into_boxed_slice(),
                next,
                enabled_next,
                enabled_cur: enabled_cur.into_boxed_slice(),
            })
        }
        1 => {
            let p_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint partial_init len overflow".to_owned())?;
            let mut slots = Vec::with_capacity(p_len);
            for _ in 0..p_len {
                slots.push(read_opt_value(r, intern, spec, eval_ctx)?);
            }
            Ok(SetPredWireView::PartialInit(slots.into_boxed_slice()))
        }
        other => Err(format!("Invalid checkpoint SetPredView tag {other}")),
    }
}

fn read_set_pred_repr(
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<SetPredWireRepr, String> {
    let pattern = BinderPattern::from_bytes(&read_bytes(r)?);
    let pred = HirExpr::from_bytes(&read_bytes(r)?);
    let in_prime = read_u8(r)? != 0;
    let view = read_set_pred_view(r, intern, spec, eval_ctx)?;
    let captured_locals = read_wire_locals(r, intern, spec, eval_ctx)?;
    let seq_len = usize::try_from(read_u64(r)?)
        .map_err(|_| "Checkpoint solver_let_seqs len overflow".to_owned())?;
    let mut solver_let_seqs = Vec::with_capacity(seq_len);
    for _ in 0..seq_len {
        solver_let_seqs.push(read_u32(r)?);
    }
    let perm_len = usize::try_from(read_u64(r)?)
        .map_err(|_| "Checkpoint atom_perm len overflow".to_owned())?;
    let mut atom_perm = Vec::with_capacity(perm_len);
    for _ in 0..perm_len {
        let orig = intern.intern_atom(&read_str(r)?);
        let mapped = intern.intern_atom(&read_str(r)?);
        atom_perm.push((orig, mapped));
    }
    Ok(SetPredWireRepr {
        pattern,
        pred,
        view,
        in_prime,
        captured_locals,
        solver_let_seqs,
        atom_perm,
    })
}

#[allow(clippy::too_many_lines)]
fn read_lazy_func_value(
    tag: u8,
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<Value, String> {
    let eval = match tag {
        28 => {
            let domain = read_value(r, intern, spec, eval_ctx)?;
            let val = read_value(r, intern, spec, eval_ctx)?;
            LazyFuncEvalWireRepr::Const { domain, val }
        }
        29 => {
            let domain = read_value(r, intern, spec, eval_ctx)?;
            let len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint LazyFunc Lambda entries len overflow".to_owned())?;
            let mut entries = Vec::with_capacity(len);
            for _ in 0..len {
                let k = read_value(r, intern, spec, eval_ctx)?;
                let v = read_value(r, intern, spec, eval_ctx)?;
                entries.push((k, v));
            }
            LazyFuncEvalWireRepr::Lambda { domain, entries }
        }
        30 => {
            let domain = read_value(r, intern, spec, eval_ctx)?;
            let self_local = match read_u8(r)? {
                0 => None,
                1 => Some(LocalId(read_u16(r)?)),
                other => return Err(format!("Invalid checkpoint self_local tag {other}")),
            };
            let b_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint LazyFunc binders len overflow".to_owned())?;
            let mut binders = Vec::with_capacity(b_len);
            for _ in 0..b_len {
                binders.push(Binder::from_bytes(&read_bytes(r)?));
            }
            let body = Box::new(HirExpr::from_bytes(&read_bytes(r)?));
            let view = read_set_pred_view(r, intern, spec, eval_ctx)?;
            let in_prime = read_u8(r)? != 0;
            let captured_locals = read_wire_locals(r, intern, spec, eval_ctx)?;
            let seq_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint LazyFunc solver_let_seqs len overflow".to_owned())?;
            let mut solver_let_seqs = Vec::with_capacity(seq_len);
            for _ in 0..seq_len {
                solver_let_seqs.push(read_u32(r)?);
            }
            let perm_len = usize::try_from(read_u64(r)?)
                .map_err(|_| "Checkpoint LazyFunc atom_perm len overflow".to_owned())?;
            let mut atom_perm = Vec::with_capacity(perm_len);
            for _ in 0..perm_len {
                let orig = intern.intern_atom(&read_str(r)?);
                let mapped = intern.intern_atom(&read_str(r)?);
                atom_perm.push((orig, mapped));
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
            }
        }
        _ => unreachable!("only called for tags 28..=30"),
    };
    let ov_len = usize::try_from(read_u64(r)?)
        .map_err(|_| "Checkpoint LazyFunc overrides len overflow".to_owned())?;
    let mut overrides = Vec::with_capacity(ov_len);
    for _ in 0..ov_len {
        let k = read_value(r, intern, spec, eval_ctx)?;
        let v = read_value(r, intern, spec, eval_ctx)?;
        overrides.push((k, v));
    }
    let repr = LazyFuncWireRepr { eval, overrides };
    match &repr.eval {
        LazyFuncEvalWireRepr::Const { domain, val } => Ok(Value::make_lazy_func_from_static_wire(
            domain.clone(),
            val.clone(),
            repr.overrides,
        )),
        LazyFuncEvalWireRepr::Lambda { .. } | LazyFuncEvalWireRepr::Runtime { .. } => {
            let (Some(spec_arc), Some(ctx_arc)) = (spec, eval_ctx) else {
                return Err(
                    "Cannot recover Value::LazyFunc from checkpoint without spec and context"
                        .to_owned(),
                );
            };
            Ok(build_runtime_lazy_func_from_wire(
                Arc::clone(spec_arc),
                Arc::clone(ctx_arc),
                repr,
            ))
        }
    }
}

#[allow(clippy::too_many_lines)]
fn read_value(
    r: &mut impl Read,
    intern: &InternTable,
    spec: Option<&Arc<CompiledSpec>>,
    eval_ctx: Option<&Arc<dyn EvalContext>>,
) -> Result<Value, String> {
    let tag = read_u8(r)?;
    match tag {
        1 => Ok(Value::Bool(read_u8(r)? != 0)),
        2 => Ok(Value::Int(read_i64(r)?)),
        3 => {
            let n = read_i128(r)?;
            let d = read_i128(r)?;
            Value::make_rational(n, d, Span::default()).map_err(|e| e.message())
        }
        4 => Ok(Value::Infinity(read_u8(r)? != 0)),
        5 => Ok(Value::Str(intern.intern_str(&read_str(r)?))),
        6 => Ok(Value::Atom(intern.intern_atom(&read_str(r)?))),
        7 => {
            let count = usize::try_from(read_u32(r)?).unwrap_or(0);
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(Value::Atom(intern.intern_atom(&read_str(r)?)));
            }
            Value::make_set(items, Span::default()).map_err(|e| e.message())
        }
        8 => {
            let lo = read_i64(r)?;
            let hi = read_i64(r)?;
            Ok(Value::make_int_range(lo, hi))
        }
        9 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Set too large".to_owned())?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Value::make_set(items, Span::default()).map_err(|e| e.message())
        }
        10 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Seq too large".to_owned())?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Ok(Value::Seq(Arc::from(items)))
        }
        11 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Record too large".to_owned())?;
            let mut fields = Vec::with_capacity(len);
            for _ in 0..len {
                let k = intern.intern_str(&read_str(r)?);
                let v = read_value(r, intern, spec, eval_ctx)?;
                fields.push((k, v));
            }
            Ok(Value::make_record(fields))
        }
        12 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "AtomFunc too large".to_owned())?;
            let mut entries = Vec::with_capacity(len);
            for _ in 0..len {
                let k = Value::Atom(intern.intern_atom(&read_str(r)?));
                let v = read_value(r, intern, spec, eval_ctx)?;
                entries.push((k, v));
            }
            Value::make_func(entries, Span::default()).map_err(|e| e.message())
        }
        13 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Func too large".to_owned())?;
            let mut entries = Vec::with_capacity(len);
            for _ in 0..len {
                let k = read_value(r, intern, spec, eval_ctx)?;
                let v = read_value(r, intern, spec, eval_ctx)?;
                entries.push((k, v));
            }
            Value::make_func(entries, Span::default()).map_err(|e| e.message())
        }
        14 => {
            let b = match read_u8(r)? {
                0 => BuiltinSet::Nat,
                1 => BuiltinSet::Int,
                2 => BuiltinSet::Str,
                3 => BuiltinSet::Real,
                4 => BuiltinSet::Any,
                other => return Err(format!("Invalid BuiltinSet tag {other}")),
            };
            Ok(Value::LazySet(Arc::new(LazySet::Builtin(b))))
        }
        15 => Ok(Value::make_subset(read_value(r, intern, spec, eval_ctx)?)),
        16 => {
            let dom = read_value(r, intern, spec, eval_ctx)?;
            let cod = read_value(r, intern, spec, eval_ctx)?;
            Ok(Value::make_func_set(dom, cod))
        }
        17 => Ok(Value::make_seq_set(read_value(r, intern, spec, eval_ctx)?)),
        18 => {
            let len =
                usize::try_from(read_u64(r)?).map_err(|_| "RecordSet too large".to_owned())?;
            let mut fields = Vec::with_capacity(len);
            for _ in 0..len {
                let k = intern.intern_str(&read_str(r)?);
                let v = read_value(r, intern, spec, eval_ctx)?;
                fields.push((k, v));
            }
            Ok(Value::make_record_set(fields))
        }
        19 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Cross too large".to_owned())?;
            let mut parts = Vec::with_capacity(len);
            for _ in 0..len {
                parts.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Ok(Value::LazySet(Arc::new(LazySet::Cross(Arc::from(parts)))))
        }
        20 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Union too large".to_owned())?;
            let mut parts = Vec::with_capacity(len);
            for _ in 0..len {
                parts.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Ok(Value::LazySet(Arc::new(LazySet::Union(Arc::from(parts)))))
        }
        21 => {
            let len =
                usize::try_from(read_u64(r)?).map_err(|_| "Intersect too large".to_owned())?;
            let mut parts = Vec::with_capacity(len);
            for _ in 0..len {
                parts.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Ok(Value::LazySet(Arc::new(LazySet::Intersect(Arc::from(
                parts,
            )))))
        }
        22 => {
            let lhs = read_value(r, intern, spec, eval_ctx)?;
            let rhs = read_value(r, intern, spec, eval_ctx)?;
            Ok(Value::LazySet(Arc::new(LazySet::Diff(lhs, rhs))))
        }
        23 => {
            let base = read_value(r, intern, spec, eval_ctx)?;
            let repr = read_set_pred_repr(r, intern, spec, eval_ctx)?;
            let (Some(spec_arc), Some(ctx_arc)) = (spec, eval_ctx) else {
                return Err(
                    "Cannot recover LazySet::SetPred from checkpoint without spec and context"
                        .to_owned(),
                );
            };
            let pred = build_runtime_set_pred_from_wire_with_base(
                Arc::clone(spec_arc),
                Arc::clone(ctx_arc),
                &base,
                repr,
            );
            Ok(Value::make_set_pred(base, pred))
        }
        24 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Unnorm too large".to_owned())?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_value(r, intern, spec, eval_ctx)?);
            }
            Ok(Value::LazySet(Arc::new(LazySet::unnorm(items))))
        }
        25 => Ok(Value::Str(intern.intern_utf16_raw(&read_utf16_units(r)?))),
        26 => {
            let len = usize::try_from(read_u64(r)?).map_err(|_| "Record too large".to_owned())?;
            let mut fields = Vec::with_capacity(len);
            for _ in 0..len {
                let k = intern.intern_utf16_raw(&read_utf16_units(r)?);
                let v = read_value(r, intern, spec, eval_ctx)?;
                fields.push((k, v));
            }
            Ok(Value::make_record(fields))
        }
        27 => {
            let len =
                usize::try_from(read_u64(r)?).map_err(|_| "RecordSet too large".to_owned())?;
            let mut fields = Vec::with_capacity(len);
            for _ in 0..len {
                let k = intern.intern_utf16_raw(&read_utf16_units(r)?);
                let v = read_value(r, intern, spec, eval_ctx)?;
                fields.push((k, v));
            }
            Ok(Value::make_record_set(fields))
        }
        28..=30 => read_lazy_func_value(tag, r, intern, spec, eval_ctx),
        other => Err(format!("Invalid checkpoint value tag {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn f6_iter17l_checkpoint_skips_huge_lazy_set_canonicalization() {
        let intern = InternTable::new();
        // `SUBSET (1..25)` has 2^25 elements: `is_finite() == true`, `exceeds_enum_limit == Ok(true)`.
        let huge = Value::LazySet(Arc::new(LazySet::Subset(Value::IntRange(1, 25))));
        let mut buf = Vec::new();
        write_value(&mut buf, &huge, &intern)
            .expect("write_value huge LazySet without enumerating");
        // Tag 15 = LazySet::Subset (not Tag 9 = enumerated Set).
        assert_eq!(buf.first().copied(), Some(15));
        let mut cur = Cursor::new(&buf);
        let roundtrip = read_value(&mut cur, &intern, None, None).expect("read_value Subset");
        assert_eq!(roundtrip, huge);
    }
}
