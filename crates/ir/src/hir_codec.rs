//! Compact deterministic binary codec for [`CompiledSpec`].
//!
//! Avoids generating hundreds of `hir_op_*()` AST constructor functions in
//! compiled checker binaries, reducing parser/typechecker compile time while
//! keeping zero external crate dependencies.

use crate::hir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, CompiledSpec, ConstDecl, ExceptStep,
    ExceptUpdate, ExternModuleDecl, HirExpr, LocalOpDef, OpBody, OpDef, OpLevel, OpParam, UnaryOp,
    VarDecl,
};
use crate::intern::{ConstId, ExternId, LocalId, ModuleId, OpId, Span, StrId, VarId};
use crate::value::BuiltinSet;

const MAGIC: [u8; 4] = *b"TLC1";

impl CompiledSpec {
    /// Encodes `self` into a deterministic little-endian binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(16 * 1024),
            strip_spans: false,
            alpha: None,
        };
        w.buf.extend_from_slice(&MAGIC);
        w.write_str(&self.root_module);
        w.write_slice(&self.module_names, Writer::write_string);
        w.write_slice(&self.module_std_mods, |w, mods| {
            w.write_slice(mods, Writer::write_string);
        });
        w.write_slice(&self.module_visible_user_mods, |w, mods| {
            w.write_slice(mods, |w, &m| w.write_u16(m));
        });
        w.write_slice(&self.strings, Writer::write_string);
        w.write_slice(&self.vars, Writer::write_var_decl);
        w.write_slice(&self.constants, Writer::write_const_decl);
        w.write_slice(&self.declared_atoms, Writer::write_string);
        w.write_slice(&self.ops, Writer::write_op_def);
        w.write_slice(&self.assumes, Writer::write_assume_def);
        w.write_slice(&self.extern_modules, Writer::write_extern_module);
        w.write_slice(&self.theorem_ops, |w, &op| w.write_u16(op.0));
        w.write_opt_op(self.default_init);
        w.write_opt_op(self.default_next);
        w.write_opt_op(self.default_spec);
        w.buf
    }

    /// Decodes a [`CompiledSpec`] produced by [`CompiledSpec::to_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is truncated, has an invalid header magic or unknown tag,
    /// contains invalid UTF-8, or has trailing bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = Reader { bytes, pos: 0 };
        let magic = r.read_bytes(4);
        assert_eq!(magic, MAGIC, "invalid CompiledSpec binary header");
        let root_module = r.read_string();
        let module_names = r.read_vec(Reader::read_string);
        let module_std_mods = r.read_vec(|r| r.read_vec(Reader::read_string));
        let module_visible_user_mods = r.read_vec(|r| r.read_vec(Reader::read_u16));
        let strings = r.read_vec(Reader::read_string);
        let vars = r.read_vec(Reader::read_var_decl);
        let constants = r.read_vec(Reader::read_const_decl);
        let declared_atoms = r.read_vec(Reader::read_string);
        let ops = r.read_vec(Reader::read_op_def);
        let assumes = r.read_vec(Reader::read_assume_def);
        let extern_modules = r.read_vec(Reader::read_extern_module);
        let theorem_ops = r.read_vec(|r| OpId(r.read_u16()));
        let default_init = r.read_opt_op();
        let default_next = r.read_opt_op();
        let default_spec = r.read_opt_op();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in CompiledSpec binary");
        Self {
            root_module,
            module_names,
            module_std_mods,
            module_visible_user_mods,
            strings,
            vars,
            constants,
            declared_atoms,
            ops,
            assumes,
            extern_modules,
            theorem_ops,
            default_init,
            default_next,
            default_spec,
        }
    }
}

struct AlphaScope {
    bound: Vec<(LocalId, u16)>,
    next_id: u16,
}

impl AlphaScope {
    const fn new() -> Self {
        Self {
            bound: Vec::new(),
            next_id: 0,
        }
    }

    fn bind(&mut self, orig: LocalId) -> u16 {
        let mapped = self.next_id;
        self.next_id = self.next_id.checked_add(1).expect("LocalId overflow");
        self.bound.push((orig, mapped));
        mapped
    }

    fn bind_at(&mut self, idx: usize, orig: LocalId) -> u16 {
        let mapped = self.next_id;
        self.next_id = self.next_id.checked_add(1).expect("LocalId overflow");
        self.bound.insert(idx, (orig, mapped));
        mapped
    }
}

struct Writer {
    buf: Vec<u8>,
    strip_spans: bool,
    alpha: Option<AlphaScope>,
}

impl Writer {
    fn write_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    fn write_u64(&mut self, mut v: u64) {
        loop {
            #[allow(clippy::cast_possible_truncation)]
            let low = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                self.buf.push(low);
                break;
            }
            self.buf.push(low | 0x80);
        }
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(u64::try_from(v).expect("usize fits u64"));
    }

    fn write_i64(&mut self, v: i64) {
        let zigzag = (v.cast_unsigned() << 1) ^ ((v >> 63).cast_unsigned());
        self.write_u64(zigzag);
    }

    fn write_u16(&mut self, v: u16) {
        self.write_u64(u64::from(v));
    }

    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v));
    }

    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    #[allow(clippy::ptr_arg)]
    fn write_string(&mut self, s: &String) {
        self.write_str(s);
    }

    fn write_slice<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.write_usize(items.len());
        for it in items {
            f(self, it);
        }
    }

    fn write_span(&mut self, sp: Span) {
        if self.strip_spans {
            return;
        }
        self.write_u16(sp.module.0);
        self.write_u32(sp.start_line);
        self.write_u32(sp.start_col);
        self.write_u32(sp.end_line);
        self.write_u32(sp.end_col);
    }

    fn write_opt_op(&mut self, op: Option<OpId>) {
        match op {
            None => self.write_u8(0),
            Some(id) => {
                self.write_u8(1);
                self.write_u16(id.0);
            }
        }
    }

    fn write_var_decl(&mut self, v: &VarDecl) {
        self.write_u16(v.id.0);
        self.write_str(&v.name);
        self.write_span(v.span);
    }

    fn write_const_decl(&mut self, c: &ConstDecl) {
        self.write_u16(c.id.0);
        self.write_u16(c.op_id.0);
        self.write_str(&c.name);
        self.write_span(c.span);
    }

    fn write_extern_module(&mut self, m: &ExternModuleDecl) {
        self.write_str(&m.module_name);
        self.write_slice(&m.symbols, |w, (eid, oid, name)| {
            w.write_u16(eid.0);
            w.write_u16(oid.0);
            w.write_str(name);
        });
    }

    fn write_local_ref(&mut self, id: LocalId) {
        if let Some(a) = &self.alpha {
            let mapped = a
                .bound
                .iter()
                .rev()
                .find(|(orig, _)| *orig == id)
                .map(|(_, m)| *m);
            if let Some(m) = mapped {
                self.write_u8(1);
                self.write_u16(m);
            } else {
                self.write_u8(0);
                self.write_u16(id.0);
            }
        } else {
            self.write_u16(id.0);
        }
    }

    fn write_bound_pattern_alpha(&mut self, pat: &BinderPattern) {
        match pat {
            BinderPattern::Single(id) => {
                self.write_u8(0);
                let mapped = self.alpha.as_mut().expect("alpha scope").bind(*id);
                self.write_u16(mapped);
            }
            BinderPattern::Tuple(ids) => {
                self.write_u8(1);
                self.write_usize(ids.len());
                for id in ids {
                    let mapped = self.alpha.as_mut().expect("alpha scope").bind(*id);
                    self.write_u16(mapped);
                }
            }
            BinderPattern::NestedTuple(pats) => {
                self.write_u8(2);
                self.write_slice(pats, Self::write_bound_pattern_alpha);
            }
        }
    }

    fn write_op_param(&mut self, p: &OpParam) {
        self.write_u16(p.local.0);
        self.write_str(&p.name);
        self.write_usize(p.arity);
    }

    fn write_local_op_def(&mut self, d: &LocalOpDef) {
        self.write_u16(d.local.0);
        self.write_str(&d.name);
        self.write_slice(&d.params, Self::write_op_param);
        self.write_expr(&d.body);
        self.write_span(d.span);
    }

    fn write_semantic_local_op_body(&mut self, d: &LocalOpDef) {
        let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
        self.write_usize(d.params.len());
        for p in &d.params {
            let mapped = self.alpha.as_mut().expect("alpha scope").bind(p.local);
            self.write_u16(mapped);
            self.write_usize(p.arity);
        }
        self.write_expr(&d.body);
        self.alpha
            .as_mut()
            .expect("alpha scope")
            .bound
            .truncate(saved);
    }

    fn write_assume_def(&mut self, a: &AssumeDef) {
        match &a.name {
            None => self.write_u8(0),
            Some(n) => {
                self.write_u8(1);
                self.write_str(n);
            }
        }
        self.write_expr(&a.expr);
        self.write_span(a.span);
    }

    fn write_op_def(&mut self, op: &OpDef) {
        self.write_u16(op.id.0);
        self.write_str(&op.name);
        self.write_u16(op.module.0);
        self.write_slice(&op.params, Self::write_op_param);
        let flags = u8::from(op.is_recursive)
            | (u8::from(op.overridable) << 1)
            | (level_to_u8(op.level) << 2)
            | (u8::from(op.is_inst_wrapper) << 4)
            | (u8::from(op.inst_isolated) << 5)
            | (u8::from(op.std_inst_isolated) << 6)
            | (u8::from(op.is_plain_literal) << 7);
        self.write_u8(flags);
        self.write_u16(op.inst_extra_params);
        self.write_span(op.span);
        match &op.body {
            OpBody::Expr(expr) => {
                self.write_u8(0);
                self.write_expr(expr);
            }
            OpBody::Constant(cid) => {
                self.write_u8(1);
                self.write_u16(cid.0);
            }
            OpBody::Extern(eid) => {
                self.write_u8(2);
                self.write_u16(eid.0);
            }
        }
    }

    fn write_binder_pattern(&mut self, pat: &BinderPattern) {
        match pat {
            BinderPattern::Single(id) => {
                self.write_u8(0);
                self.write_u16(id.0);
            }
            BinderPattern::Tuple(ids) => {
                self.write_u8(1);
                self.write_slice(ids, |w, id| w.write_u16(id.0));
            }
            BinderPattern::NestedTuple(pats) => {
                self.write_u8(2);
                self.write_slice(pats, Self::write_binder_pattern);
            }
        }
    }

    fn write_binder(&mut self, b: &Binder) {
        self.write_binder_pattern(&b.pattern);
        self.write_expr(&b.set);
        self.write_span(b.span);
    }

    fn write_except_update(&mut self, u: &ExceptUpdate) {
        self.write_slice(&u.path, |w, step| match step {
            ExceptStep::Field(s) => {
                w.write_u8(0);
                w.write_u16(s.0);
            }
            ExceptStep::Index(exprs) => {
                w.write_u8(1);
                w.write_slice(exprs, Self::write_expr);
            }
        });
        if self.alpha.is_some() {
            let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
            let mapped = self.alpha.as_mut().expect("alpha scope").bind(u.at_local);
            self.write_u16(mapped);
            self.write_expr(&u.value);
            self.alpha
                .as_mut()
                .expect("alpha scope")
                .bound
                .truncate(saved);
        } else {
            self.write_u16(u.at_local.0);
            self.write_expr(&u.value);
            self.write_span(u.span);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn write_expr(&mut self, expr: &HirExpr) {
        match expr {
            HirExpr::Bool(b) => {
                self.write_u8(0);
                self.write_u8(u8::from(*b));
            }
            HirExpr::Int(n) => {
                self.write_u8(1);
                self.write_i64(*n);
            }
            HirExpr::Str(s) => {
                self.write_u8(2);
                self.write_u16(s.0);
            }
            HirExpr::BuiltinSet(bs) => {
                self.write_u8(3);
                self.write_u8(builtin_set_to_u8(*bs));
            }
            HirExpr::StateVar { var, span } => {
                self.write_u8(4);
                self.write_u16(var.0);
                self.write_span(*span);
            }
            HirExpr::LocalVar { local, span } => {
                self.write_u8(5);
                self.write_local_ref(*local);
                self.write_span(*span);
            }
            HirExpr::Const { cid, op, span } => {
                self.write_u8(6);
                self.write_u16(cid.0);
                self.write_u16(op.0);
                self.write_span(*span);
            }
            HirExpr::OpCall { op, args, span } => {
                self.write_u8(7);
                self.write_u16(op.0);
                self.write_slice(args, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::OpRef { op, span } => {
                self.write_u8(8);
                self.write_u16(op.0);
                self.write_span(*span);
            }
            HirExpr::LocalCall { local, args, span } => {
                self.write_u8(9);
                self.write_local_ref(*local);
                self.write_slice(args, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Lambda { params, body, span } => {
                self.write_u8(10);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(params.len());
                    for p in params {
                        let mapped = self.alpha.as_mut().expect("alpha scope").bind(*p);
                        self.write_u16(mapped);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(params, |w, p| w.write_u16(p.0));
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::Not(e, span) => {
                self.write_u8(11);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::And(items, span) => {
                self.write_u8(12);
                self.write_slice(items, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Or(items, span) => {
                self.write_u8(13);
                self.write_slice(items, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Implies(a, b, span) => {
                self.write_u8(14);
                self.write_expr(a);
                self.write_expr(b);
                self.write_span(*span);
            }
            HirExpr::Iff(a, b, span) => {
                self.write_u8(15);
                self.write_expr(a);
                self.write_expr(b);
                self.write_span(*span);
            }
            HirExpr::If {
                cond,
                then_br,
                else_br,
                span,
            } => {
                self.write_u8(16);
                self.write_expr(cond);
                self.write_expr(then_br);
                self.write_expr(else_br);
                self.write_span(*span);
            }
            HirExpr::Case { arms, other, span } => {
                self.write_u8(17);
                self.write_slice(arms, |w, (c, b)| {
                    w.write_expr(c);
                    w.write_expr(b);
                });
                match other {
                    None => self.write_u8(0),
                    Some(o) => {
                        self.write_u8(1);
                        self.write_expr(o);
                    }
                }
                self.write_span(*span);
            }
            HirExpr::Let {
                defs,
                body,
                inst_seqs,
                span,
            } => {
                self.write_u8(18);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(defs.len());
                    let mut i = 0usize;
                    while i < defs.len() {
                        let self_or_forward_ref =
                            defs[i..].iter().any(|d| defs[i].body.uses_local(d.local));
                        if defs[i].params.is_empty() && !self_or_forward_ref {
                            self.write_u8(0);
                            self.write_semantic_local_op_body(&defs[i]);
                            let mapped = self
                                .alpha
                                .as_mut()
                                .expect("alpha scope")
                                .bind(defs[i].local);
                            self.write_u16(mapped);
                            i += 1;
                        } else {
                            self.write_u8(1);
                            let end = LocalOpDef::mutual_group_end(defs, i);
                            self.write_usize(end - i);
                            for d in &defs[i..end] {
                                let mapped =
                                    self.alpha.as_mut().expect("alpha scope").bind(d.local);
                                self.write_u16(mapped);
                            }
                            for d in &defs[i..end] {
                                self.write_semantic_local_op_body(d);
                            }
                            i = end;
                        }
                    }
                    self.write_expr(body);
                    self.write_slice(inst_seqs, |w, &s| w.write_u32(s));
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(defs, Self::write_local_op_def);
                    self.write_expr(body);
                    self.write_slice(inst_seqs, |w, &s| w.write_u32(s));
                    self.write_span(*span);
                }
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => {
                self.write_u8(19);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(binders.len());
                    for b in binders {
                        self.write_expr(&b.set);
                        self.write_bound_pattern_alpha(&b.pattern);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(binders, Self::write_binder);
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::Exists {
                binders,
                body,
                span,
            } => {
                self.write_u8(20);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(binders.len());
                    for b in binders {
                        self.write_expr(&b.set);
                        self.write_bound_pattern_alpha(&b.pattern);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(binders, Self::write_binder);
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::Choose { binder, body, span } => {
                self.write_u8(21);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_expr(&binder.set);
                    self.write_bound_pattern_alpha(&binder.pattern);
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_binder(binder);
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::UnaryOp { op, expr, span } => {
                self.write_u8(22);
                self.write_u8(unary_op_to_u8(*op));
                self.write_expr(expr);
                self.write_span(*span);
            }
            HirExpr::BinOp { op, lhs, rhs, span } => {
                self.write_u8(23);
                self.write_u8(bin_op_to_u8(*op));
                self.write_expr(lhs);
                self.write_expr(rhs);
                self.write_span(*span);
            }
            HirExpr::SetEnum(items, span) => {
                self.write_u8(24);
                self.write_slice(items, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::SetFilter { binder, pred, span } => {
                self.write_u8(25);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_expr(&binder.set);
                    self.write_bound_pattern_alpha(&binder.pattern);
                    self.write_expr(pred);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_binder(binder);
                    self.write_expr(pred);
                    self.write_span(*span);
                }
            }
            HirExpr::SetMap {
                expr,
                binders,
                span,
            } => {
                self.write_u8(26);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(binders.len());
                    for b in binders {
                        self.write_expr(&b.set);
                        self.write_bound_pattern_alpha(&b.pattern);
                    }
                    self.write_expr(expr);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_expr(expr);
                    self.write_slice(binders, Self::write_binder);
                    self.write_span(*span);
                }
            }
            HirExpr::Subset(s, span) => {
                self.write_u8(27);
                self.write_expr(s);
                self.write_span(*span);
            }
            HirExpr::BigUnion(s, span) => {
                self.write_u8(28);
                self.write_expr(s);
                self.write_span(*span);
            }
            HirExpr::Cross(items, span) => {
                self.write_u8(29);
                self.write_slice(items, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::FuncCtor {
                binders,
                body,
                span,
            } => {
                self.write_u8(30);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(binders.len());
                    for b in binders {
                        self.write_expr(&b.set);
                        self.write_bound_pattern_alpha(&b.pattern);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(binders, Self::write_binder);
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::FuncSet {
                domain,
                codomain,
                span,
            } => {
                self.write_u8(31);
                self.write_expr(domain);
                self.write_expr(codomain);
                self.write_span(*span);
            }
            HirExpr::FuncApp { func, args, span } => {
                self.write_u8(32);
                self.write_expr(func);
                self.write_slice(args, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Domain(e, span) => {
                self.write_u8(33);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::RecordCtor(fields, span) => {
                self.write_u8(34);
                self.write_slice(fields, |w, (k, v)| {
                    w.write_u16(k.0);
                    w.write_expr(v);
                });
                self.write_span(*span);
            }
            HirExpr::RecordSet(fields, span) => {
                self.write_u8(35);
                self.write_slice(fields, |w, (k, v)| {
                    w.write_u16(k.0);
                    w.write_expr(v);
                });
                self.write_span(*span);
            }
            HirExpr::FieldAccess {
                record,
                field,
                span,
            } => {
                self.write_u8(36);
                self.write_expr(record);
                self.write_u16(field.0);
                self.write_span(*span);
            }
            HirExpr::Except {
                base,
                updates,
                span,
            } => {
                self.write_u8(37);
                self.write_expr(base);
                self.write_slice(updates, Self::write_except_update);
                self.write_span(*span);
            }
            HirExpr::Tuple(items, span) => {
                self.write_u8(38);
                self.write_slice(items, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Prime(e, span) => {
                self.write_u8(39);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::Unchanged(e, span) => {
                self.write_u8(40);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::Enabled(e, span) => {
                self.write_u8(41);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::Builtin { op, args, span } => {
                self.write_u8(42);
                self.write_u8(builtin_op_to_u8(*op));
                self.write_slice(args, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Always(e, span) => {
                self.write_u8(43);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::Eventually(e, span) => {
                self.write_u8(44);
                self.write_expr(e);
                self.write_span(*span);
            }
            HirExpr::LeadsTo(a, b, span) => {
                self.write_u8(45);
                self.write_expr(a);
                self.write_expr(b);
                self.write_span(*span);
            }
            HirExpr::BoxAction { action, vars, span } => {
                self.write_u8(46);
                self.write_expr(action);
                self.write_expr(vars);
                self.write_span(*span);
            }
            HirExpr::WeakFairness { vars, action, span } => {
                self.write_u8(47);
                self.write_expr(vars);
                self.write_expr(action);
                self.write_span(*span);
            }
            HirExpr::StrongFairness { vars, action, span } => {
                self.write_u8(48);
                self.write_expr(vars);
                self.write_expr(action);
                self.write_span(*span);
            }
            HirExpr::RecFunc {
                self_local,
                binders,
                body,
                span,
            } => {
                self.write_u8(49);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(binders.len());
                    for b in binders {
                        self.write_expr(&b.set);
                        self.write_bound_pattern_alpha(&b.pattern);
                    }
                    let mapped_self = self
                        .alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bind_at(saved, *self_local);
                    self.write_u16(mapped_self);
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_u16(self_local.0);
                    self.write_slice(binders, Self::write_binder);
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::Real(s, span) => {
                self.write_u8(50);
                self.write_u16(s.0);
                self.write_span(*span);
            }
            HirExpr::ActionCompose(a, b, span) => {
                self.write_u8(51);
                self.write_expr(a);
                self.write_expr(b);
                self.write_span(*span);
            }
            HirExpr::WhilePlus(a, b, span) => {
                self.write_u8(52);
                self.write_expr(a);
                self.write_expr(b);
                self.write_span(*span);
            }
            HirExpr::TempForall { vars, body, span } => {
                self.write_u8(53);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(vars.len());
                    for v in vars {
                        let mapped = self.alpha.as_mut().expect("alpha scope").bind(*v);
                        self.write_u16(mapped);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(vars, |w, v| w.write_u16(v.0));
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::TempExists { vars, body, span } => {
                self.write_u8(54);
                if self.alpha.is_some() {
                    let saved = self.alpha.as_ref().expect("alpha scope").bound.len();
                    self.write_usize(vars.len());
                    for v in vars {
                        let mapped = self.alpha.as_mut().expect("alpha scope").bind(*v);
                        self.write_u16(mapped);
                    }
                    self.write_expr(body);
                    self.alpha
                        .as_mut()
                        .expect("alpha scope")
                        .bound
                        .truncate(saved);
                } else {
                    self.write_slice(vars, |w, v| w.write_u16(v.0));
                    self.write_expr(body);
                    self.write_span(*span);
                }
            }
            HirExpr::Unbounded(span) => {
                self.write_u8(55);
                self.write_span(*span);
            }
            HirExpr::EnabledVar {
                scope_id,
                slot,
                unprimed,
                span,
            } => {
                self.write_u8(56);
                self.write_u32(*scope_id);
                self.write_u16(*slot);
                self.write_expr(unprimed);
                self.write_span(*span);
            }
            HirExpr::EnabledScope {
                scope_id,
                body,
                num_vars,
                span,
            } => {
                self.write_u8(57);
                self.write_u32(*scope_id);
                self.write_expr(body);
                self.write_u16(*num_vars);
                self.write_span(*span);
            }
            HirExpr::AngleAction { action, vars, span } => {
                self.write_u8(58);
                self.write_expr(action);
                self.write_expr(vars);
                self.write_span(*span);
            }
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_u8(&mut self) -> u8 {
        let b = *self
            .bytes
            .get(self.pos)
            .expect("unexpected EOF in CompiledSpec binary");
        self.pos += 1;
        b
    }

    fn read_bytes(&mut self, len: usize) -> &'a [u8] {
        let end = self
            .pos
            .checked_add(len)
            .expect("byte slice overflow in CompiledSpec binary");
        let slice = self
            .bytes
            .get(self.pos..end)
            .expect("unexpected EOF reading slice in CompiledSpec binary");
        self.pos = end;
        slice
    }

    fn read_u64(&mut self) -> u64 {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.read_u8();
            assert!(shift < 64, "varint overflow in CompiledSpec binary");
            out |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return out;
            }
            shift += 7;
        }
    }

    fn read_usize(&mut self) -> usize {
        usize::try_from(self.read_u64()).expect("usize overflow in CompiledSpec binary")
    }

    fn read_i64(&mut self) -> i64 {
        let u = self.read_u64();
        let low = (u >> 1).cast_signed();
        let neg = ((u & 1).cast_signed()).wrapping_neg();
        low ^ neg
    }

    fn read_u16(&mut self) -> u16 {
        u16::try_from(self.read_u64()).expect("u16 overflow in CompiledSpec binary")
    }

    fn read_u32(&mut self) -> u32 {
        u32::try_from(self.read_u64()).expect("u32 overflow in CompiledSpec binary")
    }

    fn read_bool(&mut self) -> bool {
        match self.read_u8() {
            0 => false,
            1 => true,
            other => panic!("invalid bool tag {other} in CompiledSpec binary"),
        }
    }

    fn read_string(&mut self) -> String {
        let len = self.read_usize();
        let raw = self.read_bytes(len);
        std::str::from_utf8(raw)
            .expect("invalid UTF-8 in CompiledSpec binary")
            .to_owned()
    }

    fn read_vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> T) -> Vec<T> {
        let len = self.read_usize();
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            out.push(f(self));
        }
        out
    }

    fn read_span(&mut self) -> Span {
        let module = ModuleId(self.read_u16());
        let start_line = self.read_u32();
        let start_col = self.read_u32();
        let end_line = self.read_u32();
        let end_col = self.read_u32();
        Span::new(module, start_line, start_col, end_line, end_col)
    }

    fn read_opt_op(&mut self) -> Option<OpId> {
        match self.read_u8() {
            0 => None,
            1 => Some(OpId(self.read_u16())),
            other => panic!("invalid option tag {other} in CompiledSpec binary"),
        }
    }

    fn read_var_decl(&mut self) -> VarDecl {
        VarDecl {
            id: VarId(self.read_u16()),
            name: self.read_string(),
            span: self.read_span(),
        }
    }

    fn read_const_decl(&mut self) -> ConstDecl {
        ConstDecl {
            id: ConstId(self.read_u16()),
            op_id: OpId(self.read_u16()),
            name: self.read_string(),
            span: self.read_span(),
        }
    }

    fn read_extern_module(&mut self) -> ExternModuleDecl {
        ExternModuleDecl {
            module_name: self.read_string(),
            symbols: self
                .read_vec(|r| (ExternId(r.read_u16()), OpId(r.read_u16()), r.read_string())),
        }
    }

    fn read_op_param(&mut self) -> OpParam {
        OpParam {
            local: LocalId(self.read_u16()),
            name: self.read_string(),
            arity: self.read_usize(),
        }
    }

    fn read_local_op_def(&mut self) -> LocalOpDef {
        LocalOpDef {
            local: LocalId(self.read_u16()),
            name: self.read_string(),
            params: self.read_vec(Self::read_op_param),
            body: self.read_expr(),
            span: self.read_span(),
        }
    }

    fn read_assume_def(&mut self) -> AssumeDef {
        let name = match self.read_u8() {
            0 => None,
            1 => Some(self.read_string()),
            other => panic!("invalid assume name tag {other}"),
        };
        AssumeDef {
            name,
            expr: self.read_expr(),
            span: self.read_span(),
        }
    }

    fn read_op_def(&mut self) -> OpDef {
        let id = OpId(self.read_u16());
        let name = self.read_string();
        let module = ModuleId(self.read_u16());
        let params = self.read_vec(Self::read_op_param);
        let flags = self.read_u8();
        let is_recursive = (flags & 1) != 0;
        let overridable = (flags & 2) != 0;
        let level = u8_to_level((flags >> 2) & 0x03);
        let is_inst_wrapper = (flags & 16) != 0;
        let inst_isolated = (flags & 32) != 0;
        let std_inst_isolated = (flags & 64) != 0;
        let is_plain_literal = (flags & 128) != 0;
        let inst_extra_params = self.read_u16();
        let span = self.read_span();
        let body = match self.read_u8() {
            0 => OpBody::Expr(self.read_expr()),
            1 => OpBody::Constant(ConstId(self.read_u16())),
            2 => OpBody::Extern(ExternId(self.read_u16())),
            other => panic!("invalid OpBody tag {other}"),
        };
        OpDef {
            id,
            name,
            module,
            params,
            is_recursive,
            level,
            span,
            body,
            overridable,
            inst_extra_params,
            is_inst_wrapper,
            inst_isolated,
            std_inst_isolated,
            is_plain_literal,
        }
    }

    fn read_binder_pattern(&mut self) -> BinderPattern {
        match self.read_u8() {
            0 => BinderPattern::Single(LocalId(self.read_u16())),
            1 => BinderPattern::Tuple(self.read_vec(|r| LocalId(r.read_u16()))),
            2 => BinderPattern::NestedTuple(self.read_vec(Self::read_binder_pattern)),
            other => panic!("invalid BinderPattern tag {other}"),
        }
    }

    fn read_binder(&mut self) -> Binder {
        Binder {
            pattern: self.read_binder_pattern(),
            set: Box::new(self.read_expr()),
            span: self.read_span(),
        }
    }

    fn read_except_update(&mut self) -> ExceptUpdate {
        let path = self.read_vec(|r| match r.read_u8() {
            0 => ExceptStep::Field(StrId(r.read_u16())),
            1 => ExceptStep::Index(r.read_vec(Self::read_expr)),
            other => panic!("invalid ExceptStep tag {other}"),
        });
        ExceptUpdate {
            path,
            at_local: LocalId(self.read_u16()),
            value: self.read_expr(),
            span: self.read_span(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn read_expr(&mut self) -> HirExpr {
        match self.read_u8() {
            0 => HirExpr::Bool(self.read_bool()),
            1 => HirExpr::Int(self.read_i64()),
            2 => HirExpr::Str(StrId(self.read_u16())),
            3 => HirExpr::BuiltinSet(u8_to_builtin_set(self.read_u8())),
            4 => HirExpr::StateVar {
                var: VarId(self.read_u16()),
                span: self.read_span(),
            },
            5 => HirExpr::LocalVar {
                local: LocalId(self.read_u16()),
                span: self.read_span(),
            },
            6 => HirExpr::Const {
                cid: ConstId(self.read_u16()),
                op: OpId(self.read_u16()),
                span: self.read_span(),
            },
            7 => HirExpr::OpCall {
                op: OpId(self.read_u16()),
                args: self.read_vec(Self::read_expr),
                span: self.read_span(),
            },
            8 => HirExpr::OpRef {
                op: OpId(self.read_u16()),
                span: self.read_span(),
            },
            9 => HirExpr::LocalCall {
                local: LocalId(self.read_u16()),
                args: self.read_vec(Self::read_expr),
                span: self.read_span(),
            },
            10 => HirExpr::Lambda {
                params: self.read_vec(|r| LocalId(r.read_u16())),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            11 => HirExpr::Not(Box::new(self.read_expr()), self.read_span()),
            12 => HirExpr::And(self.read_vec(Self::read_expr), self.read_span()),
            13 => HirExpr::Or(self.read_vec(Self::read_expr), self.read_span()),
            14 => HirExpr::Implies(
                Box::new(self.read_expr()),
                Box::new(self.read_expr()),
                self.read_span(),
            ),
            15 => HirExpr::Iff(
                Box::new(self.read_expr()),
                Box::new(self.read_expr()),
                self.read_span(),
            ),
            16 => HirExpr::If {
                cond: Box::new(self.read_expr()),
                then_br: Box::new(self.read_expr()),
                else_br: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            17 => {
                let arms = self.read_vec(|r| (r.read_expr(), r.read_expr()));
                let other = match self.read_u8() {
                    0 => None,
                    1 => Some(Box::new(self.read_expr())),
                    tag => panic!("invalid Case other tag {tag}"),
                };
                HirExpr::Case {
                    arms,
                    other,
                    span: self.read_span(),
                }
            }
            18 => HirExpr::Let {
                defs: self.read_vec(Self::read_local_op_def),
                body: Box::new(self.read_expr()),
                inst_seqs: self.read_vec(Self::read_u32),
                span: self.read_span(),
            },
            19 => HirExpr::Forall {
                binders: self.read_vec(Self::read_binder),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            20 => HirExpr::Exists {
                binders: self.read_vec(Self::read_binder),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            21 => HirExpr::Choose {
                binder: self.read_binder(),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            22 => HirExpr::UnaryOp {
                op: u8_to_unary_op(self.read_u8()),
                expr: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            23 => HirExpr::BinOp {
                op: u8_to_bin_op(self.read_u8()),
                lhs: Box::new(self.read_expr()),
                rhs: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            24 => HirExpr::SetEnum(self.read_vec(Self::read_expr), self.read_span()),
            25 => HirExpr::SetFilter {
                binder: self.read_binder(),
                pred: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            26 => HirExpr::SetMap {
                expr: Box::new(self.read_expr()),
                binders: self.read_vec(Self::read_binder),
                span: self.read_span(),
            },
            27 => HirExpr::Subset(Box::new(self.read_expr()), self.read_span()),
            28 => HirExpr::BigUnion(Box::new(self.read_expr()), self.read_span()),
            29 => HirExpr::Cross(self.read_vec(Self::read_expr), self.read_span()),
            30 => HirExpr::FuncCtor {
                binders: self.read_vec(Self::read_binder),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            31 => HirExpr::FuncSet {
                domain: Box::new(self.read_expr()),
                codomain: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            32 => HirExpr::FuncApp {
                func: Box::new(self.read_expr()),
                args: self.read_vec(Self::read_expr),
                span: self.read_span(),
            },
            33 => HirExpr::Domain(Box::new(self.read_expr()), self.read_span()),
            34 => HirExpr::RecordCtor(
                self.read_vec(|r| (StrId(r.read_u16()), r.read_expr())),
                self.read_span(),
            ),
            35 => HirExpr::RecordSet(
                self.read_vec(|r| (StrId(r.read_u16()), r.read_expr())),
                self.read_span(),
            ),
            36 => HirExpr::FieldAccess {
                record: Box::new(self.read_expr()),
                field: StrId(self.read_u16()),
                span: self.read_span(),
            },
            37 => HirExpr::Except {
                base: Box::new(self.read_expr()),
                updates: self.read_vec(Self::read_except_update),
                span: self.read_span(),
            },
            38 => HirExpr::Tuple(self.read_vec(Self::read_expr), self.read_span()),
            39 => HirExpr::Prime(Box::new(self.read_expr()), self.read_span()),
            40 => HirExpr::Unchanged(Box::new(self.read_expr()), self.read_span()),
            41 => HirExpr::Enabled(Box::new(self.read_expr()), self.read_span()),
            42 => HirExpr::Builtin {
                op: u8_to_builtin_op(self.read_u8()),
                args: self.read_vec(Self::read_expr),
                span: self.read_span(),
            },
            43 => HirExpr::Always(Box::new(self.read_expr()), self.read_span()),
            44 => HirExpr::Eventually(Box::new(self.read_expr()), self.read_span()),
            45 => HirExpr::LeadsTo(
                Box::new(self.read_expr()),
                Box::new(self.read_expr()),
                self.read_span(),
            ),
            46 => HirExpr::BoxAction {
                action: Box::new(self.read_expr()),
                vars: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            47 => HirExpr::WeakFairness {
                vars: Box::new(self.read_expr()),
                action: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            48 => HirExpr::StrongFairness {
                vars: Box::new(self.read_expr()),
                action: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            49 => HirExpr::RecFunc {
                self_local: LocalId(self.read_u16()),
                binders: self.read_vec(Self::read_binder),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            50 => HirExpr::Real(StrId(self.read_u16()), self.read_span()),
            51 => HirExpr::ActionCompose(
                Box::new(self.read_expr()),
                Box::new(self.read_expr()),
                self.read_span(),
            ),
            52 => HirExpr::WhilePlus(
                Box::new(self.read_expr()),
                Box::new(self.read_expr()),
                self.read_span(),
            ),
            53 => HirExpr::TempForall {
                vars: self.read_vec(|r| LocalId(r.read_u16())),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            54 => HirExpr::TempExists {
                vars: self.read_vec(|r| LocalId(r.read_u16())),
                body: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            55 => HirExpr::Unbounded(self.read_span()),
            56 => HirExpr::EnabledVar {
                scope_id: self.read_u32(),
                slot: self.read_u16(),
                unprimed: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            57 => HirExpr::EnabledScope {
                scope_id: self.read_u32(),
                body: Box::new(self.read_expr()),
                num_vars: self.read_u16(),
                span: self.read_span(),
            },
            58 => HirExpr::AngleAction {
                action: Box::new(self.read_expr()),
                vars: Box::new(self.read_expr()),
                span: self.read_span(),
            },
            other => panic!("invalid HirExpr tag {other} in CompiledSpec binary"),
        }
    }
}

const fn level_to_u8(l: OpLevel) -> u8 {
    match l {
        OpLevel::Constant => 0,
        OpLevel::State => 1,
        OpLevel::Action => 2,
        OpLevel::Temporal => 3,
    }
}

fn u8_to_level(v: u8) -> OpLevel {
    match v {
        0 => OpLevel::Constant,
        1 => OpLevel::State,
        2 => OpLevel::Action,
        3 => OpLevel::Temporal,
        other => panic!("invalid OpLevel tag {other}"),
    }
}

const fn builtin_set_to_u8(b: BuiltinSet) -> u8 {
    match b {
        BuiltinSet::Nat => 0,
        BuiltinSet::Int => 1,
        BuiltinSet::Str => 2,
        BuiltinSet::Real => 3,
        BuiltinSet::Any => 4,
    }
}

fn u8_to_builtin_set(v: u8) -> BuiltinSet {
    match v {
        0 => BuiltinSet::Nat,
        1 => BuiltinSet::Int,
        2 => BuiltinSet::Str,
        3 => BuiltinSet::Real,
        4 => BuiltinSet::Any,
        other => panic!("invalid BuiltinSet tag {other}"),
    }
}

const fn unary_op_to_u8(u: UnaryOp) -> u8 {
    match u {
        UnaryOp::Neg => 0,
    }
}

fn u8_to_unary_op(v: u8) -> UnaryOp {
    match v {
        0 => UnaryOp::Neg,
        other => panic!("invalid UnaryOp tag {other}"),
    }
}

const fn bin_op_to_u8(op: BinOp) -> u8 {
    match op {
        BinOp::Eq => 0,
        BinOp::Neq => 1,
        BinOp::Lt => 2,
        BinOp::Le => 3,
        BinOp::Gt => 4,
        BinOp::Ge => 5,
        BinOp::Add => 6,
        BinOp::Sub => 7,
        BinOp::Mul => 8,
        BinOp::IntDiv => 9,
        BinOp::Mod => 10,
        BinOp::Pow => 11,
        BinOp::Range => 12,
        BinOp::In => 13,
        BinOp::NotIn => 14,
        BinOp::Subseteq => 15,
        BinOp::Union => 16,
        BinOp::Intersect => 17,
        BinOp::SetDiff => 18,
        BinOp::Concat => 19,
        BinOp::MapTo => 20,
        BinOp::FuncCombine => 21,
        BinOp::RealDiv => 22,
    }
}

fn u8_to_bin_op(v: u8) -> BinOp {
    match v {
        0 => BinOp::Eq,
        1 => BinOp::Neq,
        2 => BinOp::Lt,
        3 => BinOp::Le,
        4 => BinOp::Gt,
        5 => BinOp::Ge,
        6 => BinOp::Add,
        7 => BinOp::Sub,
        8 => BinOp::Mul,
        9 => BinOp::IntDiv,
        10 => BinOp::Mod,
        11 => BinOp::Pow,
        12 => BinOp::Range,
        13 => BinOp::In,
        14 => BinOp::NotIn,
        15 => BinOp::Subseteq,
        16 => BinOp::Union,
        17 => BinOp::Intersect,
        18 => BinOp::SetDiff,
        19 => BinOp::Concat,
        20 => BinOp::MapTo,
        21 => BinOp::FuncCombine,
        22 => BinOp::RealDiv,
        other => panic!("invalid BinOp tag {other}"),
    }
}

#[allow(clippy::too_many_lines)]
const fn builtin_op_to_u8(op: BuiltinOp) -> u8 {
    match op {
        BuiltinOp::Cardinality => 0,
        BuiltinOp::IsFiniteSet => 1,
        BuiltinOp::Len => 2,
        BuiltinOp::Head => 3,
        BuiltinOp::Tail => 4,
        BuiltinOp::Append => 5,
        BuiltinOp::SubSeq => 6,
        BuiltinOp::SelectSeq => 7,
        BuiltinOp::Seq => 8,
        BuiltinOp::Print => 9,
        BuiltinOp::PrintT => 10,
        BuiltinOp::Assert => 11,
        BuiltinOp::Permutations => 12,
        BuiltinOp::RandomElement => 13,
        BuiltinOp::SortSeq => 14,
        BuiltinOp::ToString => 15,
        BuiltinOp::Any => 16,
        BuiltinOp::TLCGet => 17,
        BuiltinOp::TLCSet => 18,
        BuiltinOp::JavaTime => 19,
        BuiltinOp::TLCEval => 20,
        BuiltinOp::TLCFP => 21,
        BuiltinOp::TLCDefer => 22,
        BuiltinOp::IsABag => 23,
        BuiltinOp::BagToSet => 24,
        BuiltinOp::SetToBag => 25,
        BuiltinOp::BagIn => 26,
        BuiltinOp::BagAdd => 27,
        BuiltinOp::BagSub => 28,
        BuiltinOp::BagLeq => 29,
        BuiltinOp::BagUnion => 30,
        BuiltinOp::SubBag => 31,
        BuiltinOp::BagOfAll => 32,
        BuiltinOp::BagCardinality => 33,
        BuiltinOp::CopiesIn => 34,
        BuiltinOp::RandomSubset => 35,
        BuiltinOp::RandomSetOfSubsets => 36,
        BuiltinOp::TestRandomSetOfSubsets => 37,
        BuiltinOp::Warshall => 38,
        BuiltinOp::Cons => 39,
        BuiltinOp::SelectInSeq => 40,
        BuiltinOp::InsertAt => 41,
        BuiltinOp::Infinity => 42,
        BuiltinOp::ToolboxTETrace => 43,
        BuiltinOp::ToolboxTEPosition => 44,
        BuiltinOp::EmptyBag => 45,
        BuiltinOp::RTBound => 46,
        BuiltinOp::RTnow => 47,
        BuiltinOp::MapThenFoldSet => 48,
        BuiltinOp::FoldSet => 49,
        BuiltinOp::Quantify => 50,
        BuiltinOp::KSubset => 51,
        BuiltinOp::ChooseUnique => 52,
        BuiltinOp::FoldBag => 53,
        BuiltinOp::MapThenFoldBag => 54,
        BuiltinOp::IsInjective => 55,
        BuiltinOp::AntiFunction => 56,
        BuiltinOp::FoldFunction => 57,
        BuiltinOp::FoldFunctionOnSet => 58,
        BuiltinOp::SetToSeq => 59,
        BuiltinOp::SetToSeqs => 60,
        BuiltinOp::Contains => 61,
        BuiltinOp::SelectInSubSeq => 62,
        BuiltinOp::SelectLastInSeq => 63,
        BuiltinOp::SelectLastInSubSeq => 64,
        BuiltinOp::RemoveFirst => 65,
        BuiltinOp::RemoveFirstMatch => 66,
        BuiltinOp::IsPrefix => 67,
        BuiltinOp::IsStrictPrefix => 68,
        BuiltinOp::IsSuffix => 69,
        BuiltinOp::IsStrictSuffix => 70,
        BuiltinOp::LongestCommonPrefix => 71,
        BuiltinOp::FoldSeq => 72,
        BuiltinOp::FoldLeft => 73,
        BuiltinOp::FoldRight => 74,
        BuiltinOp::FoldLeftDomain => 75,
        BuiltinOp::FoldRightDomain => 76,
        BuiltinOp::Suffixes => 77,
        BuiltinOp::AllSubSeqs => 78,
        BuiltinOp::ReplaceFirstSubSeq => 79,
        BuiltinOp::ReplaceAllSubSeqs => 80,
        BuiltinOp::RelationTransitiveClosure => 81,
        BuiltinOp::BitwiseAnd => 82,
        BuiltinOp::BitwiseOr => 83,
        BuiltinOp::BitwiseXor => 84,
        BuiltinOp::BitwiseNot => 85,
        BuiltinOp::BitwiseShiftR => 86,
        BuiltinOp::CombinatoricsChoose => 87,
        BuiltinOp::DyadicReduce => 88,
        BuiltinOp::CausalOrder => 89,
        BuiltinOp::GraphsSimplePath => 90,
        BuiltinOp::GraphsAreConnectedIn => 91,
        BuiltinOp::GraphsIsStronglyConnected => 92,
        BuiltinOp::UndirectedSimplePath => 93,
        BuiltinOp::UndirectedAreConnectedIn => 94,
        BuiltinOp::UndirectedConnectedComponents => 95,
        BuiltinOp::AssertEq => 96,
        BuiltinOp::AssertError => 97,
        BuiltinOp::TLCNoOp => 98,
        BuiltinOp::TLCModelValue => 99,
        BuiltinOp::TLCGetOrDefault => 100,
        BuiltinOp::Trace => 101,
        BuiltinOp::ToTrace => 102,
        BuiltinOp::CounterExample => 103,
        BuiltinOp::PickSuccessor => 104,
        BuiltinOp::TLCCache => 105,
        BuiltinOp::ToJson => 106,
        BuiltinOp::ToJsonArray => 107,
        BuiltinOp::ToJsonObject => 108,
        BuiltinOp::JsonSerialize => 109,
        BuiltinOp::JsonDeserialize => 110,
        BuiltinOp::NdJsonSerialize => 111,
        BuiltinOp::NdJsonDeserialize => 112,
        BuiltinOp::ToCBOR => 113,
        BuiltinOp::FromCBOR => 114,
        BuiltinOp::CBORSerialize => 115,
        BuiltinOp::CBORDeserialize => 116,
        BuiltinOp::IOSerialize => 117,
        BuiltinOp::IODeserialize => 118,
        BuiltinOp::Serialize => 119,
        BuiltinOp::Deserialize => 120,
        BuiltinOp::IOExec => 121,
        BuiltinOp::IOEnvExec => 122,
        BuiltinOp::IOExecTemplate => 123,
        BuiltinOp::IOEnvExecTemplate => 124,
        BuiltinOp::IOEnv => 125,
        BuiltinOp::Atoi => 126,
        BuiltinOp::CSVWrite => 127,
        BuiltinOp::CSVWriteRecord => 128,
        BuiltinOp::CSVRead => 129,
        BuiltinOp::CSVRecords => 130,
        BuiltinOp::SVGElemToString => 131,
        BuiltinOp::NodeOfRingNetwork => 132,
        BuiltinOp::NodesOfDirectedMultiGraph => 133,
        BuiltinOp::PointOnLine => 134,
        BuiltinOp::DotDiGraph => 135,
        BuiltinOp::ChiSquare => 136,
    }
}

#[allow(clippy::too_many_lines)]
fn u8_to_builtin_op(v: u8) -> BuiltinOp {
    match v {
        0 => BuiltinOp::Cardinality,
        1 => BuiltinOp::IsFiniteSet,
        2 => BuiltinOp::Len,
        3 => BuiltinOp::Head,
        4 => BuiltinOp::Tail,
        5 => BuiltinOp::Append,
        6 => BuiltinOp::SubSeq,
        7 => BuiltinOp::SelectSeq,
        8 => BuiltinOp::Seq,
        9 => BuiltinOp::Print,
        10 => BuiltinOp::PrintT,
        11 => BuiltinOp::Assert,
        12 => BuiltinOp::Permutations,
        13 => BuiltinOp::RandomElement,
        14 => BuiltinOp::SortSeq,
        15 => BuiltinOp::ToString,
        16 => BuiltinOp::Any,
        17 => BuiltinOp::TLCGet,
        18 => BuiltinOp::TLCSet,
        19 => BuiltinOp::JavaTime,
        20 => BuiltinOp::TLCEval,
        21 => BuiltinOp::TLCFP,
        22 => BuiltinOp::TLCDefer,
        23 => BuiltinOp::IsABag,
        24 => BuiltinOp::BagToSet,
        25 => BuiltinOp::SetToBag,
        26 => BuiltinOp::BagIn,
        27 => BuiltinOp::BagAdd,
        28 => BuiltinOp::BagSub,
        29 => BuiltinOp::BagLeq,
        30 => BuiltinOp::BagUnion,
        31 => BuiltinOp::SubBag,
        32 => BuiltinOp::BagOfAll,
        33 => BuiltinOp::BagCardinality,
        34 => BuiltinOp::CopiesIn,
        35 => BuiltinOp::RandomSubset,
        36 => BuiltinOp::RandomSetOfSubsets,
        37 => BuiltinOp::TestRandomSetOfSubsets,
        38 => BuiltinOp::Warshall,
        39 => BuiltinOp::Cons,
        40 => BuiltinOp::SelectInSeq,
        41 => BuiltinOp::InsertAt,
        42 => BuiltinOp::Infinity,
        43 => BuiltinOp::ToolboxTETrace,
        44 => BuiltinOp::ToolboxTEPosition,
        45 => BuiltinOp::EmptyBag,
        46 => BuiltinOp::RTBound,
        47 => BuiltinOp::RTnow,
        48 => BuiltinOp::MapThenFoldSet,
        49 => BuiltinOp::FoldSet,
        50 => BuiltinOp::Quantify,
        51 => BuiltinOp::KSubset,
        52 => BuiltinOp::ChooseUnique,
        53 => BuiltinOp::FoldBag,
        54 => BuiltinOp::MapThenFoldBag,
        55 => BuiltinOp::IsInjective,
        56 => BuiltinOp::AntiFunction,
        57 => BuiltinOp::FoldFunction,
        58 => BuiltinOp::FoldFunctionOnSet,
        59 => BuiltinOp::SetToSeq,
        60 => BuiltinOp::SetToSeqs,
        61 => BuiltinOp::Contains,
        62 => BuiltinOp::SelectInSubSeq,
        63 => BuiltinOp::SelectLastInSeq,
        64 => BuiltinOp::SelectLastInSubSeq,
        65 => BuiltinOp::RemoveFirst,
        66 => BuiltinOp::RemoveFirstMatch,
        67 => BuiltinOp::IsPrefix,
        68 => BuiltinOp::IsStrictPrefix,
        69 => BuiltinOp::IsSuffix,
        70 => BuiltinOp::IsStrictSuffix,
        71 => BuiltinOp::LongestCommonPrefix,
        72 => BuiltinOp::FoldSeq,
        73 => BuiltinOp::FoldLeft,
        74 => BuiltinOp::FoldRight,
        75 => BuiltinOp::FoldLeftDomain,
        76 => BuiltinOp::FoldRightDomain,
        77 => BuiltinOp::Suffixes,
        78 => BuiltinOp::AllSubSeqs,
        79 => BuiltinOp::ReplaceFirstSubSeq,
        80 => BuiltinOp::ReplaceAllSubSeqs,
        81 => BuiltinOp::RelationTransitiveClosure,
        82 => BuiltinOp::BitwiseAnd,
        83 => BuiltinOp::BitwiseOr,
        84 => BuiltinOp::BitwiseXor,
        85 => BuiltinOp::BitwiseNot,
        86 => BuiltinOp::BitwiseShiftR,
        87 => BuiltinOp::CombinatoricsChoose,
        88 => BuiltinOp::DyadicReduce,
        89 => BuiltinOp::CausalOrder,
        90 => BuiltinOp::GraphsSimplePath,
        91 => BuiltinOp::GraphsAreConnectedIn,
        92 => BuiltinOp::GraphsIsStronglyConnected,
        93 => BuiltinOp::UndirectedSimplePath,
        94 => BuiltinOp::UndirectedAreConnectedIn,
        95 => BuiltinOp::UndirectedConnectedComponents,
        96 => BuiltinOp::AssertEq,
        97 => BuiltinOp::AssertError,
        98 => BuiltinOp::TLCNoOp,
        99 => BuiltinOp::TLCModelValue,
        100 => BuiltinOp::TLCGetOrDefault,
        101 => BuiltinOp::Trace,
        102 => BuiltinOp::ToTrace,
        103 => BuiltinOp::CounterExample,
        104 => BuiltinOp::PickSuccessor,
        105 => BuiltinOp::TLCCache,
        106 => BuiltinOp::ToJson,
        107 => BuiltinOp::ToJsonArray,
        108 => BuiltinOp::ToJsonObject,
        109 => BuiltinOp::JsonSerialize,
        110 => BuiltinOp::JsonDeserialize,
        111 => BuiltinOp::NdJsonSerialize,
        112 => BuiltinOp::NdJsonDeserialize,
        113 => BuiltinOp::ToCBOR,
        114 => BuiltinOp::FromCBOR,
        115 => BuiltinOp::CBORSerialize,
        116 => BuiltinOp::CBORDeserialize,
        117 => BuiltinOp::IOSerialize,
        118 => BuiltinOp::IODeserialize,
        119 => BuiltinOp::Serialize,
        120 => BuiltinOp::Deserialize,
        121 => BuiltinOp::IOExec,
        122 => BuiltinOp::IOEnvExec,
        123 => BuiltinOp::IOExecTemplate,
        124 => BuiltinOp::IOEnvExecTemplate,
        125 => BuiltinOp::IOEnv,
        126 => BuiltinOp::Atoi,
        127 => BuiltinOp::CSVWrite,
        128 => BuiltinOp::CSVWriteRecord,
        129 => BuiltinOp::CSVRead,
        130 => BuiltinOp::CSVRecords,
        131 => BuiltinOp::SVGElemToString,
        132 => BuiltinOp::NodeOfRingNetwork,
        133 => BuiltinOp::NodesOfDirectedMultiGraph,
        134 => BuiltinOp::PointOnLine,
        135 => BuiltinOp::DotDiGraph,
        136 => BuiltinOp::ChiSquare,
        other => panic!("invalid BuiltinOp tag {other}"),
    }
}

impl HirExpr {
    /// Encodes a single [`HirExpr`] into the deterministic binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(256),
            strip_spans: false,
            alpha: None,
        };
        w.write_expr(self);
        w.buf
    }

    /// Encodes a single [`HirExpr`] ignoring source [`Span`] locations and alpha-renaming
    /// locally bound [`LocalId`]s for semantic comparison.
    #[must_use]
    pub fn to_semantic_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(256),
            strip_spans: true,
            alpha: Some(AlphaScope::new()),
        };
        w.write_expr(self);
        w.buf
    }

    /// Decodes a [`HirExpr`] encoded by [`HirExpr::to_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is malformed or has trailing bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = Reader { bytes, pos: 0 };
        let expr = r.read_expr();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in HirExpr binary");
        expr
    }
}

impl BinderPattern {
    /// Encodes a [`BinderPattern`] into the deterministic binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(32),
            strip_spans: false,
            alpha: None,
        };
        w.write_binder_pattern(self);
        w.buf
    }

    /// Encodes a [`BinderPattern`] ignoring source [`Span`] locations for semantic comparison.
    #[must_use]
    pub fn to_semantic_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(32),
            strip_spans: true,
            alpha: None,
        };
        w.write_binder_pattern(self);
        w.buf
    }

    /// Decodes a [`BinderPattern`] encoded by [`BinderPattern::to_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is malformed or has trailing bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = Reader { bytes, pos: 0 };
        let pat = r.read_binder_pattern();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in BinderPattern binary");
        pat
    }
}

impl Binder {
    /// Encodes a [`Binder`] into the deterministic binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(64),
            strip_spans: false,
            alpha: None,
        };
        w.write_binder(self);
        w.buf
    }

    /// Encodes a [`Binder`] ignoring source [`Span`] locations and alpha-renaming
    /// locally bound [`LocalId`]s inside its domain set for semantic comparison.
    #[must_use]
    pub fn to_semantic_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(64),
            strip_spans: true,
            alpha: Some(AlphaScope::new()),
        };
        w.write_binder_pattern(&self.pattern);
        w.write_expr(&self.set);
        w.buf
    }

    /// Decodes a [`Binder`] encoded by [`Binder::to_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is malformed or has trailing bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = Reader { bytes, pos: 0 };
        let b = r.read_binder();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in Binder binary");
        b
    }
}

impl LocalOpDef {
    /// Encodes a [`LocalOpDef`] into the deterministic binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer {
            buf: Vec::with_capacity(128),
            strip_spans: false,
            alpha: None,
        };
        w.write_local_op_def(self);
        w.buf
    }

    /// Encodes a [`LocalOpDef`] ignoring source [`Span`], names, and alpha-renaming
    /// locally bound [`LocalId`]s for semantic comparison.
    #[must_use]
    pub fn to_semantic_bytes(&self) -> Vec<u8> {
        let mut alpha = AlphaScope::new();
        let mapped_self = alpha.bind(self.local);
        let mut w = Writer {
            buf: Vec::with_capacity(128),
            strip_spans: true,
            alpha: Some(alpha),
        };
        w.write_u16(mapped_self);
        w.write_semantic_local_op_body(self);
        w.buf
    }

    /// Decodes a [`LocalOpDef`] encoded by [`LocalOpDef::to_bytes`].
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is malformed or has trailing bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut r = Reader { bytes, pos: 0 };
        let def = r.read_local_op_def();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in LocalOpDef binary");
        def
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sp(line: u32) -> Span {
        Span::new(
            ModuleId(u16::try_from(line & 3).expect("masked bits fit u16")),
            line,
            2,
            line + 1,
            20,
        )
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn compiled_spec_binary_round_trip_all_variants_and_mutations() {
        let b_single = Binder {
            pattern: BinderPattern::Single(LocalId(1)),
            set: Box::new(HirExpr::BuiltinSet(BuiltinSet::Nat)),
            span: sp(3),
        };
        let b_tuple = Binder {
            pattern: BinderPattern::Tuple(vec![LocalId(2), LocalId(3)]),
            set: Box::new(HirExpr::SetEnum(
                vec![HirExpr::Bool(true), HirExpr::Int(-42)],
                sp(4),
            )),
            span: sp(4),
        };

        let all_exprs = vec![
            HirExpr::Bool(false),
            HirExpr::Bool(true),
            HirExpr::Int(0),
            HirExpr::Int(-1),
            HirExpr::Int(i64::MIN),
            HirExpr::Int(i64::MAX),
            HirExpr::Str(StrId(7)),
            HirExpr::BuiltinSet(BuiltinSet::Int),
            HirExpr::BuiltinSet(BuiltinSet::Str),
            HirExpr::StateVar {
                var: VarId(3),
                span: sp(5),
            },
            HirExpr::LocalVar {
                local: LocalId(4),
                span: sp(6),
            },
            HirExpr::Const {
                cid: ConstId(2),
                op: OpId(9),
                span: sp(7),
            },
            HirExpr::OpCall {
                op: OpId(1),
                args: vec![HirExpr::Int(12)],
                span: sp(8),
            },
            HirExpr::OpRef {
                op: OpId(4),
                span: sp(9),
            },
            HirExpr::LocalCall {
                local: LocalId(5),
                args: vec![HirExpr::Str(StrId(1))],
                span: sp(10),
            },
            HirExpr::Lambda {
                params: vec![LocalId(6)],
                body: Box::new(HirExpr::LocalVar {
                    local: LocalId(6),
                    span: sp(11),
                }),
                span: sp(11),
            },
            HirExpr::Not(Box::new(HirExpr::Bool(true)), sp(12)),
            HirExpr::And(vec![HirExpr::Bool(true), HirExpr::Bool(false)], sp(13)),
            HirExpr::Or(vec![HirExpr::Bool(false)], sp(14)),
            HirExpr::Implies(
                Box::new(HirExpr::Bool(true)),
                Box::new(HirExpr::Bool(false)),
                sp(15),
            ),
            HirExpr::Iff(
                Box::new(HirExpr::Bool(false)),
                Box::new(HirExpr::Bool(false)),
                sp(16),
            ),
            HirExpr::If {
                cond: Box::new(HirExpr::Bool(true)),
                then_br: Box::new(HirExpr::Int(1)),
                else_br: Box::new(HirExpr::Int(2)),
                span: sp(17),
            },
            HirExpr::Case {
                arms: vec![(HirExpr::Bool(false), HirExpr::Int(10))],
                other: Some(Box::new(HirExpr::Int(20))),
                span: sp(18),
            },
            HirExpr::Case {
                arms: vec![(HirExpr::Bool(true), HirExpr::Int(30))],
                other: None,
                span: sp(19),
            },
            HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: LocalId(7),
                    name: "loc".to_owned(),
                    params: vec![OpParam {
                        local: LocalId(8),
                        name: "p".to_owned(),
                        arity: 1,
                    }],
                    body: HirExpr::Int(99),
                    span: sp(20),
                }],
                body: Box::new(HirExpr::LocalVar {
                    local: LocalId(7),
                    span: sp(20),
                }),
                inst_seqs: vec![0, 2],
                span: sp(20),
            },
            HirExpr::Forall {
                binders: vec![b_single.clone()],
                body: Box::new(HirExpr::Bool(true)),
                span: sp(21),
            },
            HirExpr::Exists {
                binders: vec![b_tuple.clone()],
                body: Box::new(HirExpr::Bool(false)),
                span: sp(22),
            },
            HirExpr::Choose {
                binder: b_single.clone(),
                body: Box::new(HirExpr::Bool(true)),
                span: sp(23),
            },
            HirExpr::UnaryOp {
                op: UnaryOp::Neg,
                expr: Box::new(HirExpr::Int(5)),
                span: sp(24),
            },
            HirExpr::BinOp {
                op: BinOp::FuncCombine,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(25),
            },
            HirExpr::SetFilter {
                binder: b_single.clone(),
                pred: Box::new(HirExpr::Bool(true)),
                span: sp(26),
            },
            HirExpr::SetMap {
                expr: Box::new(HirExpr::Int(3)),
                binders: vec![b_single.clone()],
                span: sp(27),
            },
            HirExpr::Subset(Box::new(HirExpr::SetEnum(vec![], sp(28))), sp(28)),
            HirExpr::BigUnion(Box::new(HirExpr::SetEnum(vec![], sp(29))), sp(29)),
            HirExpr::Cross(vec![HirExpr::BuiltinSet(BuiltinSet::Str)], sp(30)),
            HirExpr::FuncCtor {
                binders: vec![b_single.clone()],
                body: Box::new(HirExpr::Int(4)),
                span: sp(31),
            },
            HirExpr::FuncSet {
                domain: Box::new(HirExpr::SetEnum(vec![], sp(32))),
                codomain: Box::new(HirExpr::SetEnum(vec![], sp(32))),
                span: sp(32),
            },
            HirExpr::FuncApp {
                func: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(33),
                }),
                args: vec![HirExpr::Int(1), HirExpr::Int(2)],
                span: sp(33),
            },
            HirExpr::Domain(Box::new(HirExpr::Int(0)), sp(34)),
            HirExpr::RecordCtor(vec![(StrId(1), HirExpr::Int(5))], sp(35)),
            HirExpr::RecordSet(vec![(StrId(2), HirExpr::Int(6))], sp(36)),
            HirExpr::FieldAccess {
                record: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(37),
                }),
                field: StrId(3),
                span: sp(37),
            },
            HirExpr::Except {
                base: Box::new(HirExpr::StateVar {
                    var: VarId(0),
                    span: sp(38),
                }),
                updates: vec![ExceptUpdate {
                    path: vec![
                        ExceptStep::Field(StrId(1)),
                        ExceptStep::Index(vec![HirExpr::Int(1)]),
                    ],
                    at_local: LocalId(9),
                    value: HirExpr::Int(42),
                    span: sp(38),
                }],
                span: sp(38),
            },
            HirExpr::Tuple(vec![HirExpr::Int(1), HirExpr::Str(StrId(0))], sp(39)),
            HirExpr::Prime(Box::new(HirExpr::Int(1)), sp(40)),
            HirExpr::Unchanged(Box::new(HirExpr::Int(1)), sp(41)),
            HirExpr::Enabled(Box::new(HirExpr::Bool(true)), sp(42)),
            HirExpr::Builtin {
                op: BuiltinOp::SortSeq,
                args: vec![HirExpr::Tuple(vec![], sp(43))],
                span: sp(43),
            },
            HirExpr::Always(Box::new(HirExpr::Bool(true)), sp(44)),
            HirExpr::Eventually(Box::new(HirExpr::Bool(false)), sp(45)),
            HirExpr::LeadsTo(
                Box::new(HirExpr::Bool(true)),
                Box::new(HirExpr::Bool(false)),
                sp(46),
            ),
            HirExpr::BoxAction {
                action: Box::new(HirExpr::Bool(true)),
                vars: Box::new(HirExpr::Int(0)),
                span: sp(47),
            },
            HirExpr::WeakFairness {
                vars: Box::new(HirExpr::Int(0)),
                action: Box::new(HirExpr::Bool(true)),
                span: sp(48),
            },
            HirExpr::StrongFairness {
                vars: Box::new(HirExpr::Int(0)),
                action: Box::new(HirExpr::Bool(true)),
                span: sp(49),
            },
            HirExpr::RecFunc {
                self_local: LocalId(0),
                binders: vec![b_single.clone()],
                body: Box::new(HirExpr::FuncApp {
                    func: Box::new(HirExpr::LocalVar {
                        local: LocalId(0),
                        span: sp(50),
                    }),
                    args: vec![HirExpr::LocalVar {
                        local: LocalId(1),
                        span: sp(50),
                    }],
                    span: sp(50),
                }),
                span: sp(50),
            },
            HirExpr::Real(StrId(4), sp(51)),
            HirExpr::ActionCompose(
                Box::new(HirExpr::Bool(true)),
                Box::new(HirExpr::Bool(false)),
                sp(52),
            ),
            HirExpr::WhilePlus(
                Box::new(HirExpr::Bool(true)),
                Box::new(HirExpr::Bool(false)),
                sp(53),
            ),
            HirExpr::TempForall {
                vars: vec![LocalId(0), LocalId(1)],
                body: Box::new(HirExpr::Always(Box::new(HirExpr::Bool(true)), sp(54))),
                span: sp(54),
            },
            HirExpr::TempExists {
                vars: vec![LocalId(2)],
                body: Box::new(HirExpr::Eventually(Box::new(HirExpr::Bool(true)), sp(55))),
                span: sp(55),
            },
            HirExpr::Unbounded(sp(56)),
            HirExpr::AngleAction {
                action: Box::new(HirExpr::Bool(false)),
                vars: Box::new(HirExpr::Int(0)),
                span: sp(57),
            },
        ];

        let mut ops: Vec<OpDef> = all_exprs
            .into_iter()
            .enumerate()
            .map(|(i, e)| OpDef {
                id: OpId(u16::try_from(i).unwrap()),
                name: format!("Op{i}"),
                module: ModuleId(u16::try_from(i % 3).unwrap()),
                params: Vec::new(),
                is_recursive: i % 2 == 1,
                level: match i % 4 {
                    0 => OpLevel::Constant,
                    1 => OpLevel::State,
                    2 => OpLevel::Action,
                    _ => OpLevel::Temporal,
                },
                span: sp(u32::try_from(i).unwrap()),
                body: OpBody::Expr(e),
                overridable: i % 3 == 0,
                inst_extra_params: u16::try_from(i % 3).unwrap(),
                is_inst_wrapper: i % 4 == 0,
                inst_isolated: i % 5 == 0,
                std_inst_isolated: i % 6 == 0,
                is_plain_literal: i % 7 == 0,
            })
            .collect();
        let next_id = u16::try_from(ops.len()).unwrap();
        ops.push(OpDef {
            id: OpId(next_id),
            name: "K".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp(1),
            body: OpBody::Constant(ConstId(0)),
            overridable: true,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        ops.push(OpDef {
            id: OpId(next_id + 1),
            name: "Ext".to_owned(),
            module: ModuleId(1),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp(2),
            body: OpBody::Extern(ExternId(0)),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });

        let spec = CompiledSpec {
            root_module: "CodecRoot".to_owned(),
            module_names: vec!["CodecRoot".to_owned(), "SubMod".to_owned()],
            module_std_mods: vec![vec!["Integers".to_owned()], Vec::new()],
            module_visible_user_mods: vec![vec![0, 1], vec![1]],
            strings: vec!["s0".to_owned(), "s1".to_owned()],
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp(1),
            }],
            constants: vec![ConstDecl {
                id: ConstId(0),
                op_id: OpId(next_id),
                name: "K".to_owned(),
                span: sp(1),
            }],
            declared_atoms: vec!["a1".to_owned()],
            ops,
            assumes: vec![
                AssumeDef {
                    name: Some("A1".to_owned()),
                    expr: HirExpr::Bool(true),
                    span: sp(3),
                },
                AssumeDef {
                    name: None,
                    expr: HirExpr::Bool(true),
                    span: sp(4),
                },
            ],
            extern_modules: vec![ExternModuleDecl {
                module_name: "TraceData".to_owned(),
                symbols: vec![(ExternId(0), OpId(next_id + 1), "Ext".to_owned())],
            }],
            theorem_ops: Vec::new(),
            default_init: Some(OpId(0)),
            default_next: Some(OpId(1)),
            default_spec: None,
        };

        let bytes = spec.to_bytes();
        let decoded = CompiledSpec::from_bytes(&bytes);
        assert_eq!(decoded, spec);

        // Mutation checks: bad header, truncated buffer, and trailing byte all panic.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(std::panic::catch_unwind(|| CompiledSpec::from_bytes(&bad_magic)).is_err());
        let trunc = &bytes[..bytes.len() - 1];
        assert!(std::panic::catch_unwind(|| CompiledSpec::from_bytes(trunc)).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(std::panic::catch_unwind(|| CompiledSpec::from_bytes(&trailing)).is_err());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round_trip_m2_1_tags_preserve_exact_bytes() {
        let sp = |n: u32| Span::new(ModuleId(0), n, 1, n, 2);
        let builtins = [
            BuiltinOp::JavaTime,
            BuiltinOp::TLCEval,
            BuiltinOp::TLCFP,
            BuiltinOp::TLCDefer,
            BuiltinOp::IsABag,
            BuiltinOp::BagToSet,
            BuiltinOp::SetToBag,
            BuiltinOp::BagIn,
            BuiltinOp::BagAdd,
            BuiltinOp::BagSub,
            BuiltinOp::BagLeq,
            BuiltinOp::BagUnion,
            BuiltinOp::SubBag,
            BuiltinOp::BagOfAll,
            BuiltinOp::BagCardinality,
            BuiltinOp::CopiesIn,
            BuiltinOp::RandomSubset,
            BuiltinOp::RandomSetOfSubsets,
            BuiltinOp::TestRandomSetOfSubsets,
            BuiltinOp::Warshall,
            BuiltinOp::Cons,
            BuiltinOp::SelectInSeq,
            BuiltinOp::InsertAt,
            BuiltinOp::Infinity,
            BuiltinOp::ToolboxTETrace,
            BuiltinOp::ToolboxTEPosition,
            BuiltinOp::EmptyBag,
            BuiltinOp::RTBound,
            BuiltinOp::RTnow,
        ];
        let mut ops: Vec<OpDef> = builtins
            .into_iter()
            .enumerate()
            .map(|(i, op)| OpDef {
                id: OpId(u16::try_from(i).unwrap()),
                name: format!("B{i}"),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(u32::try_from(i).unwrap()),
                body: OpBody::Expr(HirExpr::Builtin {
                    op,
                    args: vec![HirExpr::Int(1)],
                    span: sp(1),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            })
            .collect();
        let extra = [
            HirExpr::BuiltinSet(BuiltinSet::Real),
            HirExpr::BuiltinSet(BuiltinSet::Any),
            HirExpr::BinOp {
                op: BinOp::RealDiv,
                lhs: Box::new(HirExpr::Int(1)),
                rhs: Box::new(HirExpr::Int(2)),
                span: sp(99),
            },
        ];
        for (j, expr) in extra.into_iter().enumerate() {
            let id = u16::try_from(ops.len()).unwrap();
            ops.push(OpDef {
                id: OpId(id),
                name: format!("E{j}"),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(100),
                body: OpBody::Expr(expr),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            });
        }
        let spec = CompiledSpec {
            root_module: "M21Codec".to_owned(),
            module_names: vec!["M21Codec".to_owned()],
            module_std_mods: vec![vec!["TLC".to_owned(), "Reals".to_owned()]],
            module_visible_user_mods: vec![vec![0]],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops,
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let bytes = spec.to_bytes();
        let decoded = CompiledSpec::from_bytes(&bytes);
        assert_eq!(decoded, spec);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round_trip_m2_2_1_tags_preserve_exact_bytes() {
        let sp = |n: u32| Span::new(ModuleId(0), n, 1, n, 2);
        let builtins = [
            (48u8, BuiltinOp::MapThenFoldSet),
            (49, BuiltinOp::FoldSet),
            (50, BuiltinOp::Quantify),
            (51, BuiltinOp::KSubset),
            (52, BuiltinOp::ChooseUnique),
            (53, BuiltinOp::FoldBag),
            (54, BuiltinOp::MapThenFoldBag),
            (55, BuiltinOp::IsInjective),
            (56, BuiltinOp::AntiFunction),
            (57, BuiltinOp::FoldFunction),
            (58, BuiltinOp::FoldFunctionOnSet),
            (59, BuiltinOp::SetToSeq),
            (60, BuiltinOp::SetToSeqs),
            (61, BuiltinOp::Contains),
            (62, BuiltinOp::SelectInSubSeq),
            (63, BuiltinOp::SelectLastInSeq),
            (64, BuiltinOp::SelectLastInSubSeq),
            (65, BuiltinOp::RemoveFirst),
            (66, BuiltinOp::RemoveFirstMatch),
            (67, BuiltinOp::IsPrefix),
            (68, BuiltinOp::IsStrictPrefix),
            (69, BuiltinOp::IsSuffix),
            (70, BuiltinOp::IsStrictSuffix),
            (71, BuiltinOp::LongestCommonPrefix),
            (72, BuiltinOp::FoldSeq),
            (73, BuiltinOp::FoldLeft),
            (74, BuiltinOp::FoldRight),
            (75, BuiltinOp::FoldLeftDomain),
            (76, BuiltinOp::FoldRightDomain),
            (77, BuiltinOp::Suffixes),
            (78, BuiltinOp::AllSubSeqs),
            (79, BuiltinOp::ReplaceFirstSubSeq),
            (80, BuiltinOp::ReplaceAllSubSeqs),
            (81, BuiltinOp::RelationTransitiveClosure),
            (82, BuiltinOp::BitwiseAnd),
            (83, BuiltinOp::BitwiseOr),
            (84, BuiltinOp::BitwiseXor),
            (85, BuiltinOp::BitwiseNot),
            (86, BuiltinOp::BitwiseShiftR),
            (87, BuiltinOp::CombinatoricsChoose),
            (88, BuiltinOp::DyadicReduce),
            (89, BuiltinOp::CausalOrder),
            (90, BuiltinOp::GraphsSimplePath),
            (91, BuiltinOp::GraphsAreConnectedIn),
            (92, BuiltinOp::GraphsIsStronglyConnected),
            (93, BuiltinOp::UndirectedSimplePath),
            (94, BuiltinOp::UndirectedAreConnectedIn),
            (95, BuiltinOp::UndirectedConnectedComponents),
        ];
        for &(tag, op) in &builtins {
            assert_eq!(builtin_op_to_u8(op), tag);
            assert_eq!(u8_to_builtin_op(tag), op);
        }
        assert_eq!(builtin_op_to_u8(BuiltinOp::Cardinality), 0);
        assert_eq!(builtin_op_to_u8(BuiltinOp::RTnow), 47);
        let ops: Vec<OpDef> = builtins
            .into_iter()
            .enumerate()
            .map(|(i, (_, op))| OpDef {
                id: OpId(u16::try_from(i).unwrap()),
                name: format!("M221_{i}"),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(u32::try_from(i).unwrap()),
                body: OpBody::Expr(HirExpr::Builtin {
                    op,
                    args: vec![HirExpr::Int(1)],
                    span: sp(1),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            })
            .collect();
        let spec = CompiledSpec {
            root_module: "M221Codec".to_owned(),
            module_names: vec!["M221Codec".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![vec![0]],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops,
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let bytes = spec.to_bytes();
        let decoded = CompiledSpec::from_bytes(&bytes);
        assert_eq!(decoded, spec);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn round_trip_m2_2_2_tags_preserve_exact_bytes() {
        let sp = |n: u32| Span::new(ModuleId(0), n, 1, n, 2);
        let builtins = [
            (96u8, BuiltinOp::AssertEq),
            (97, BuiltinOp::AssertError),
            (98, BuiltinOp::TLCNoOp),
            (99, BuiltinOp::TLCModelValue),
            (100, BuiltinOp::TLCGetOrDefault),
            (101, BuiltinOp::Trace),
            (102, BuiltinOp::ToTrace),
            (103, BuiltinOp::CounterExample),
            (104, BuiltinOp::PickSuccessor),
            (105, BuiltinOp::TLCCache),
            (106, BuiltinOp::ToJson),
            (107, BuiltinOp::ToJsonArray),
            (108, BuiltinOp::ToJsonObject),
            (109, BuiltinOp::JsonSerialize),
            (110, BuiltinOp::JsonDeserialize),
            (111, BuiltinOp::NdJsonSerialize),
            (112, BuiltinOp::NdJsonDeserialize),
            (113, BuiltinOp::ToCBOR),
            (114, BuiltinOp::FromCBOR),
            (115, BuiltinOp::CBORSerialize),
            (116, BuiltinOp::CBORDeserialize),
            (117, BuiltinOp::IOSerialize),
            (118, BuiltinOp::IODeserialize),
            (119, BuiltinOp::Serialize),
            (120, BuiltinOp::Deserialize),
            (121, BuiltinOp::IOExec),
            (122, BuiltinOp::IOEnvExec),
            (123, BuiltinOp::IOExecTemplate),
            (124, BuiltinOp::IOEnvExecTemplate),
            (125, BuiltinOp::IOEnv),
            (126, BuiltinOp::Atoi),
            (127, BuiltinOp::CSVWrite),
            (128, BuiltinOp::CSVWriteRecord),
            (129, BuiltinOp::CSVRead),
            (130, BuiltinOp::CSVRecords),
            (131, BuiltinOp::SVGElemToString),
            (132, BuiltinOp::NodeOfRingNetwork),
            (133, BuiltinOp::NodesOfDirectedMultiGraph),
            (134, BuiltinOp::PointOnLine),
            (135, BuiltinOp::DotDiGraph),
            (136, BuiltinOp::ChiSquare),
        ];
        for &(tag, op) in &builtins {
            assert_eq!(builtin_op_to_u8(op), tag);
            assert_eq!(u8_to_builtin_op(tag), op);
        }
        assert_eq!(builtin_op_to_u8(BuiltinOp::Cardinality), 0);
        assert_eq!(builtin_op_to_u8(BuiltinOp::RTnow), 47);
        assert_eq!(
            builtin_op_to_u8(BuiltinOp::UndirectedConnectedComponents),
            95
        );
        let ops: Vec<OpDef> = builtins
            .into_iter()
            .enumerate()
            .map(|(i, (_, op))| OpDef {
                id: OpId(u16::try_from(i).unwrap()),
                name: format!("M222_{i}"),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Constant,
                span: sp(u32::try_from(i).unwrap()),
                body: OpBody::Expr(HirExpr::Builtin {
                    op,
                    args: vec![HirExpr::Int(1)],
                    span: sp(1),
                }),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            })
            .collect();
        let spec = CompiledSpec {
            root_module: "M222Codec".to_owned(),
            module_names: vec!["M222Codec".to_owned()],
            module_std_mods: vec![Vec::new()],
            module_visible_user_mods: vec![vec![0]],
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops,
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let bytes = spec.to_bytes();
        let decoded = CompiledSpec::from_bytes(&bytes);
        assert_eq!(decoded, spec);
    }

    #[test]
    fn nested_tuple_binder_pattern_roundtrip() {
        let pat = BinderPattern::NestedTuple(vec![
            BinderPattern::Single(LocalId(0)),
            BinderPattern::NestedTuple(vec![
                BinderPattern::Single(LocalId(1)),
                BinderPattern::Tuple(vec![LocalId(2), LocalId(3)]),
            ]),
        ]);
        let bytes = pat.to_bytes();
        let decoded = BinderPattern::from_bytes(&bytes);
        assert_eq!(decoded, pat);
        assert!(crate::hir::pattern_binds_local(&decoded, LocalId(2)));
        assert!(!crate::hir::pattern_binds_local(&decoded, LocalId(99)));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17e_semantic_bytes_alpha_normalizes_bound_locals() {
        let sp_a = Span {
            module: ModuleId(0),
            start_line: 3,
            start_col: 1,
            end_line: 3,
            end_col: 20,
        };
        let sp_b = Span {
            module: ModuleId(0),
            start_line: 99,
            start_col: 5,
            end_line: 99,
            end_col: 25,
        };
        // Bound Locals: \A p \in 1..5 : LET v == p IN p + v  vs  \A q \in 1..5 : LET w == q IN q + w
        let mk_bound = |outer: LocalId, inner: LocalId, name: &str, span: Span| HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(outer),
                set: Box::new(HirExpr::BinOp {
                    op: BinOp::Range,
                    lhs: Box::new(HirExpr::Int(1)),
                    rhs: Box::new(HirExpr::Int(5)),
                    span,
                }),
                span,
            }],
            body: Box::new(HirExpr::Let {
                defs: vec![LocalOpDef {
                    local: inner,
                    name: name.to_owned(),
                    params: vec![],
                    body: HirExpr::LocalVar { local: outer, span },
                    span,
                }],
                body: Box::new(HirExpr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(HirExpr::LocalVar { local: outer, span }),
                    rhs: Box::new(HirExpr::LocalVar { local: inner, span }),
                    span,
                }),
                inst_seqs: vec![],
                span,
            }),
            span,
        };
        let e1 = mk_bound(LocalId(0), LocalId(1), "v", sp_a);
        let e2 = mk_bound(LocalId(4), LocalId(9), "w", sp_b);
        assert_eq!(e1.to_semantic_bytes(), e2.to_semantic_bytes());
        assert_ne!(e1.to_bytes(), e2.to_bytes());

        // Non-commutative free Locals: k - m vs m - k must remain distinct.
        let free_km = HirExpr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp_a,
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp_a,
            }),
            span: sp_a,
        };
        let free_mk = HirExpr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(HirExpr::LocalVar {
                local: LocalId(1),
                span: sp_a,
            }),
            rhs: Box::new(HirExpr::LocalVar {
                local: LocalId(0),
                span: sp_a,
            }),
            span: sp_a,
        };
        assert_ne!(free_km.to_semantic_bytes(), free_mk.to_semantic_bytes());

        // LocalOpDef ignores op/param names and alpha-renumbers param IDs.
        let op1 = LocalOpDef {
            local: LocalId(2),
            name: "L".to_owned(),
            params: vec![OpParam {
                local: LocalId(3),
                name: "a".to_owned(),
                arity: 0,
            }],
            body: HirExpr::LocalVar {
                local: LocalId(3),
                span: sp_a,
            },
            span: sp_a,
        };
        let op2 = LocalOpDef {
            local: LocalId(7),
            name: "M".to_owned(),
            params: vec![OpParam {
                local: LocalId(8),
                name: "b".to_owned(),
                arity: 0,
            }],
            body: HirExpr::LocalVar {
                local: LocalId(8),
                span: sp_b,
            },
            span: sp_b,
        };
        assert_eq!(op1.to_semantic_bytes(), op2.to_semantic_bytes());
    }
}
