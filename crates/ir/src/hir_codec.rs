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
        };
        w.buf.extend_from_slice(&MAGIC);
        w.write_str(&self.root_module);
        w.write_slice(&self.module_names, Writer::write_string);
        w.write_slice(&self.strings, Writer::write_string);
        w.write_slice(&self.vars, Writer::write_var_decl);
        w.write_slice(&self.constants, Writer::write_const_decl);
        w.write_slice(&self.declared_atoms, Writer::write_string);
        w.write_slice(&self.ops, Writer::write_op_def);
        w.write_slice(&self.assumes, Writer::write_assume_def);
        w.write_slice(&self.extern_modules, Writer::write_extern_module);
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
        let strings = r.read_vec(Reader::read_string);
        let vars = r.read_vec(Reader::read_var_decl);
        let constants = r.read_vec(Reader::read_const_decl);
        let declared_atoms = r.read_vec(Reader::read_string);
        let ops = r.read_vec(Reader::read_op_def);
        let assumes = r.read_vec(Reader::read_assume_def);
        let extern_modules = r.read_vec(Reader::read_extern_module);
        let default_init = r.read_opt_op();
        let default_next = r.read_opt_op();
        let default_spec = r.read_opt_op();
        assert_eq!(r.pos, bytes.len(), "trailing bytes in CompiledSpec binary");
        Self {
            root_module,
            module_names,
            strings,
            vars,
            constants,
            declared_atoms,
            ops,
            assumes,
            extern_modules,
            default_init,
            default_next,
            default_spec,
        }
    }
}

struct Writer {
    buf: Vec<u8>,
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
            | (level_to_u8(op.level) << 2);
        self.write_u8(flags);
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
        self.write_u16(u.at_local.0);
        self.write_expr(&u.value);
        self.write_span(u.span);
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
                self.write_u16(local.0);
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
                self.write_u16(local.0);
                self.write_slice(args, Self::write_expr);
                self.write_span(*span);
            }
            HirExpr::Lambda { params, body, span } => {
                self.write_u8(10);
                self.write_slice(params, |w, p| w.write_u16(p.0));
                self.write_expr(body);
                self.write_span(*span);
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
            HirExpr::Let { defs, body, span } => {
                self.write_u8(18);
                self.write_slice(defs, Self::write_local_op_def);
                self.write_expr(body);
                self.write_span(*span);
            }
            HirExpr::Forall {
                binders,
                body,
                span,
            } => {
                self.write_u8(19);
                self.write_slice(binders, Self::write_binder);
                self.write_expr(body);
                self.write_span(*span);
            }
            HirExpr::Exists {
                binders,
                body,
                span,
            } => {
                self.write_u8(20);
                self.write_slice(binders, Self::write_binder);
                self.write_expr(body);
                self.write_span(*span);
            }
            HirExpr::Choose { binder, body, span } => {
                self.write_u8(21);
                self.write_binder(binder);
                self.write_expr(body);
                self.write_span(*span);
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
                self.write_binder(binder);
                self.write_expr(pred);
                self.write_span(*span);
            }
            HirExpr::SetMap {
                expr,
                binders,
                span,
            } => {
                self.write_u8(26);
                self.write_expr(expr);
                self.write_slice(binders, Self::write_binder);
                self.write_span(*span);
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
                self.write_slice(binders, Self::write_binder);
                self.write_expr(body);
                self.write_span(*span);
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
        let level = u8_to_level(flags >> 2);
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
        }
    }

    fn read_binder_pattern(&mut self) -> BinderPattern {
        match self.read_u8() {
            0 => BinderPattern::Single(LocalId(self.read_u16())),
            1 => BinderPattern::Tuple(self.read_vec(|r| LocalId(r.read_u16()))),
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
    }
}

fn u8_to_builtin_set(v: u8) -> BuiltinSet {
    match v {
        0 => BuiltinSet::Nat,
        1 => BuiltinSet::Int,
        2 => BuiltinSet::Str,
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
        other => panic!("invalid BinOp tag {other}"),
    }
}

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
    }
}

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
        other => panic!("invalid BuiltinOp tag {other}"),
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
                binders: vec![b_single],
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
        });

        let spec = CompiledSpec {
            root_module: "CodecRoot".to_owned(),
            module_names: vec!["CodecRoot".to_owned(), "SubMod".to_owned()],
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
}
