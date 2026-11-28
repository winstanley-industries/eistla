//! Typed HIR definitions produced by semantic lowering and consumed by both
//! the interpreter evaluator and the Rust code generator.

use crate::intern::{ConstId, ExternId, LocalId, ModuleId, OpId, Span, StrId, VarId};
use crate::value::BuiltinSet;

/// TLA+ semantic level of an operator or expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpLevel {
    Constant = 0,
    State = 1,
    Action = 2,
    Temporal = 3,
}

/// Declared state variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VarDecl {
    pub id: VarId,
    pub name: String,
    pub span: Span,
}

/// Declared `CONSTANT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstDecl {
    pub id: ConstId,
    pub op_id: OpId,
    pub name: String,
    pub span: Span,
}

/// External module declaration (e.g. `TraceData`, loaded at runtime).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternModuleDecl {
    pub module_name: String,
    pub symbols: Vec<(ExternId, OpId, String)>,
}

/// Parameter of a user-defined or local operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpParam {
    pub local: LocalId,
    pub name: String,
    pub arity: usize,
}

/// Local operator definition inside `LET ... IN`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalOpDef {
    pub local: LocalId,
    pub name: String,
    pub params: Vec<OpParam>,
    pub body: HirExpr,
    pub span: Span,
}

impl LocalOpDef {
    /// Returns the exclusive end index of the mutual/recursive sibling group starting at `start`.
    ///
    /// Expects `!defs[start].params.is_empty()` and expands past any 0-ary `LET` bindings
    /// forward-referenced by definitions already in the group, plus any contiguous parameterized
    /// definitions that follow.
    #[must_use]
    pub fn mutual_group_end(defs: &[Self], start: usize) -> usize {
        let mut end = start + 1;
        while end < defs.len() && !defs[end].params.is_empty() {
            end += 1;
        }
        loop {
            let mut next_end = end;
            for k in start..end {
                for (j, def_j) in defs.iter().enumerate().skip(next_end) {
                    if !defs[k].params.iter().any(|p| p.local == def_j.local)
                        && defs[k].body.uses_local(def_j.local)
                    {
                        next_end = j + 1;
                    }
                }
            }
            while next_end < defs.len() && !defs[next_end].params.is_empty() {
                next_end += 1;
            }
            if next_end == end {
                break;
            }
            end = next_end;
        }
        end
    }
}

/// Top-level `ASSUME` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssumeDef {
    pub name: Option<String>,
    pub expr: HirExpr,
    pub span: Span,
}

/// Body of a module-level operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpBody {
    Expr(HirExpr),
    Constant(ConstId),
    Extern(ExternId),
}

/// Top-level or instantiated operator definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDef {
    pub id: OpId,
    pub name: String,
    pub module: ModuleId,
    pub params: Vec<OpParam>,
    pub is_recursive: bool,
    pub level: OpLevel,
    pub span: Span,
    pub body: OpBody,
    pub overridable: bool,
}

/// Bound variable pattern for quantifiers, comprehensions, and function constructors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinderPattern {
    Single(LocalId),
    Tuple(Vec<LocalId>),
}

/// Set-bounded variable binder (`x \in S` or `<<x, y>> \in S`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binder {
    pub pattern: BinderPattern,
    pub set: Box<HirExpr>,
    pub span: Span,
}

/// Single step in an `EXCEPT` path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExceptStep {
    Field(StrId),
    Index(Vec<HirExpr>),
}

/// Single update arm in `[base EXCEPT ![k] = val]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExceptUpdate {
    pub path: Vec<ExceptStep>,
    pub at_local: LocalId,
    pub value: HirExpr,
    pub span: Span,
}

/// Unary prefix operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
}

/// Binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    IntDiv,
    Mod,
    Pow,
    Range,
    In,
    NotIn,
    Subseteq,
    Union,
    Intersect,
    SetDiff,
    Concat,
    MapTo,
    FuncCombine,
}

/// Standard-library / TLC built-in operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinOp {
    Cardinality,
    IsFiniteSet,
    Len,
    Head,
    Tail,
    Append,
    SubSeq,
    SelectSeq,
    Seq,
    Print,
    PrintT,
    Assert,
    Permutations,
    RandomElement,
    SortSeq,
    ToString,
    Any,
}

/// Lowered TLA+ HIR expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HirExpr {
    Bool(bool),
    Int(i64),
    Str(StrId),
    BuiltinSet(BuiltinSet),
    StateVar {
        var: VarId,
        span: Span,
    },
    LocalVar {
        local: LocalId,
        span: Span,
    },
    Const {
        cid: ConstId,
        op: OpId,
        span: Span,
    },
    OpCall {
        op: OpId,
        args: Vec<HirExpr>,
        span: Span,
    },
    OpRef {
        op: OpId,
        span: Span,
    },
    LocalCall {
        local: LocalId,
        args: Vec<HirExpr>,
        span: Span,
    },
    Lambda {
        params: Vec<LocalId>,
        body: Box<HirExpr>,
        span: Span,
    },
    Not(Box<HirExpr>, Span),
    And(Vec<HirExpr>, Span),
    Or(Vec<HirExpr>, Span),
    Implies(Box<HirExpr>, Box<HirExpr>, Span),
    Iff(Box<HirExpr>, Box<HirExpr>, Span),
    If {
        cond: Box<HirExpr>,
        then_br: Box<HirExpr>,
        else_br: Box<HirExpr>,
        span: Span,
    },
    Case {
        arms: Vec<(HirExpr, HirExpr)>,
        other: Option<Box<HirExpr>>,
        span: Span,
    },
    Let {
        defs: Vec<LocalOpDef>,
        body: Box<HirExpr>,
        span: Span,
    },
    Forall {
        binders: Vec<Binder>,
        body: Box<HirExpr>,
        span: Span,
    },
    Exists {
        binders: Vec<Binder>,
        body: Box<HirExpr>,
        span: Span,
    },
    Choose {
        binder: Binder,
        body: Box<HirExpr>,
        span: Span,
    },
    UnaryOp {
        op: UnaryOp,
        expr: Box<HirExpr>,
        span: Span,
    },
    BinOp {
        op: BinOp,
        lhs: Box<HirExpr>,
        rhs: Box<HirExpr>,
        span: Span,
    },
    SetEnum(Vec<HirExpr>, Span),
    SetFilter {
        binder: Binder,
        pred: Box<HirExpr>,
        span: Span,
    },
    SetMap {
        expr: Box<HirExpr>,
        binders: Vec<Binder>,
        span: Span,
    },
    Subset(Box<HirExpr>, Span),
    BigUnion(Box<HirExpr>, Span),
    Cross(Vec<HirExpr>, Span),
    FuncCtor {
        binders: Vec<Binder>,
        body: Box<HirExpr>,
        span: Span,
    },
    FuncSet {
        domain: Box<HirExpr>,
        codomain: Box<HirExpr>,
        span: Span,
    },
    FuncApp {
        func: Box<HirExpr>,
        args: Vec<HirExpr>,
        span: Span,
    },
    Domain(Box<HirExpr>, Span),
    RecordCtor(Vec<(StrId, HirExpr)>, Span),
    RecordSet(Vec<(StrId, HirExpr)>, Span),
    FieldAccess {
        record: Box<HirExpr>,
        field: StrId,
        span: Span,
    },
    Except {
        base: Box<HirExpr>,
        updates: Vec<ExceptUpdate>,
        span: Span,
    },
    Tuple(Vec<HirExpr>, Span),
    Prime(Box<HirExpr>, Span),
    Unchanged(Box<HirExpr>, Span),
    Enabled(Box<HirExpr>, Span),
    Builtin {
        op: BuiltinOp,
        args: Vec<HirExpr>,
        span: Span,
    },
    Always(Box<HirExpr>, Span),
    Eventually(Box<HirExpr>, Span),
    LeadsTo(Box<HirExpr>, Box<HirExpr>, Span),
    BoxAction {
        action: Box<HirExpr>,
        vars: Box<HirExpr>,
        span: Span,
    },
    WeakFairness {
        vars: Box<HirExpr>,
        action: Box<HirExpr>,
        span: Span,
    },
    StrongFairness {
        vars: Box<HirExpr>,
        action: Box<HirExpr>,
        span: Span,
    },
}

impl HirExpr {
    /// Returns the source span of this HIR node, if it carries one.
    #[must_use]
    pub const fn span(&self) -> Option<Span> {
        match self {
            Self::Bool(_) | Self::Int(_) | Self::Str(_) | Self::BuiltinSet(_) => None,
            Self::StateVar { span, .. }
            | Self::LocalVar { span, .. }
            | Self::Const { span, .. }
            | Self::OpCall { span, .. }
            | Self::OpRef { span, .. }
            | Self::LocalCall { span, .. }
            | Self::Lambda { span, .. }
            | Self::Not(_, span)
            | Self::And(_, span)
            | Self::Or(_, span)
            | Self::Implies(_, _, span)
            | Self::Iff(_, _, span)
            | Self::If { span, .. }
            | Self::Case { span, .. }
            | Self::Let { span, .. }
            | Self::Forall { span, .. }
            | Self::Exists { span, .. }
            | Self::Choose { span, .. }
            | Self::UnaryOp { span, .. }
            | Self::BinOp { span, .. }
            | Self::SetEnum(_, span)
            | Self::SetFilter { span, .. }
            | Self::SetMap { span, .. }
            | Self::Subset(_, span)
            | Self::BigUnion(_, span)
            | Self::Cross(_, span)
            | Self::FuncCtor { span, .. }
            | Self::FuncSet { span, .. }
            | Self::FuncApp { span, .. }
            | Self::Domain(_, span)
            | Self::RecordCtor(_, span)
            | Self::RecordSet(_, span)
            | Self::FieldAccess { span, .. }
            | Self::Except { span, .. }
            | Self::Tuple(_, span)
            | Self::Prime(_, span)
            | Self::Unchanged(_, span)
            | Self::Enabled(_, span)
            | Self::Builtin { span, .. }
            | Self::Always(_, span)
            | Self::Eventually(_, span)
            | Self::LeadsTo(_, _, span)
            | Self::BoxAction { span, .. }
            | Self::WeakFairness { span, .. }
            | Self::StrongFairness { span, .. } => Some(*span),
        }
    }

    /// Invokes `f` on every direct [`HirExpr`] child of `self`.
    #[allow(clippy::too_many_lines)]
    pub fn visit_children<'a, F: FnMut(&'a Self)>(&'a self, f: &mut F) {
        match self {
            Self::Bool(_)
            | Self::Int(_)
            | Self::Str(_)
            | Self::BuiltinSet(_)
            | Self::StateVar { .. }
            | Self::LocalVar { .. }
            | Self::Const { .. }
            | Self::OpRef { .. } => {}
            Self::OpCall { args, .. }
            | Self::LocalCall { args, .. }
            | Self::Builtin { args, .. }
            | Self::And(args, _)
            | Self::Or(args, _)
            | Self::SetEnum(args, _)
            | Self::Cross(args, _)
            | Self::Tuple(args, _) => args.iter().for_each(f),
            Self::Lambda { body, .. }
            | Self::UnaryOp { expr: body, .. }
            | Self::Not(body, _)
            | Self::Subset(body, _)
            | Self::BigUnion(body, _)
            | Self::Domain(body, _)
            | Self::FieldAccess { record: body, .. }
            | Self::Prime(body, _)
            | Self::Unchanged(body, _)
            | Self::Enabled(body, _)
            | Self::Always(body, _)
            | Self::Eventually(body, _) => f(body),
            Self::Implies(a, b, _)
            | Self::Iff(a, b, _)
            | Self::BinOp { lhs: a, rhs: b, .. }
            | Self::FuncSet {
                domain: a,
                codomain: b,
                ..
            }
            | Self::LeadsTo(a, b, _)
            | Self::BoxAction {
                action: a, vars: b, ..
            }
            | Self::WeakFairness {
                vars: a, action: b, ..
            }
            | Self::StrongFairness {
                vars: a, action: b, ..
            } => {
                f(a);
                f(b);
            }
            Self::If {
                cond,
                then_br,
                else_br,
                ..
            } => {
                f(cond);
                f(then_br);
                f(else_br);
            }
            Self::Case { arms, other, .. } => {
                for (c, b) in arms {
                    f(c);
                    f(b);
                }
                if let Some(o) = other {
                    f(o);
                }
            }
            Self::Let { defs, body, .. } => {
                for d in defs {
                    f(&d.body);
                }
                f(body);
            }
            Self::Forall { binders, body, .. }
            | Self::Exists { binders, body, .. }
            | Self::SetMap {
                binders,
                expr: body,
                ..
            }
            | Self::FuncCtor { binders, body, .. } => {
                for b in binders {
                    f(&b.set);
                }
                f(body);
            }
            Self::Choose { binder, body, .. }
            | Self::SetFilter {
                binder, pred: body, ..
            } => {
                f(&binder.set);
                f(body);
            }
            Self::FuncApp { func, args, .. } => {
                f(func);
                args.iter().for_each(f);
            }
            Self::RecordCtor(fields, _) | Self::RecordSet(fields, _) => {
                for (_, e) in fields {
                    f(e);
                }
            }
            Self::Except { base, updates, .. } => {
                f(base);
                for u in updates {
                    f(&u.value);
                    for step in &u.path {
                        if let ExceptStep::Index(es) = step {
                            es.iter().for_each(&mut *f);
                        }
                    }
                }
            }
        }
    }

    /// Returns `true` iff `self` contains a free reference to `target`.
    #[must_use]
    pub fn uses_local(&self, target: LocalId) -> bool {
        match self {
            Self::LocalVar { local, .. } => *local == target,
            Self::LocalCall { local, args, .. } => {
                *local == target || args.iter().any(|a| a.uses_local(target))
            }
            Self::Lambda { params, body, .. } => {
                !params.contains(&target) && body.uses_local(target)
            }
            Self::Let { defs, body, .. } => {
                let mut shadowed = false;
                for d in defs {
                    if !shadowed
                        && !d.params.iter().any(|p| p.local == target)
                        && d.body.uses_local(target)
                    {
                        return true;
                    }
                    if d.local == target {
                        shadowed = true;
                    }
                }
                !shadowed && body.uses_local(target)
            }
            Self::Forall { binders, body, .. }
            | Self::Exists { binders, body, .. }
            | Self::SetMap {
                binders,
                expr: body,
                ..
            }
            | Self::FuncCtor { binders, body, .. } => {
                for b in binders {
                    if b.set.uses_local(target) {
                        return true;
                    }
                    if pattern_binds_local(&b.pattern, target) {
                        return false;
                    }
                }
                body.uses_local(target)
            }
            Self::Choose { binder, body, .. }
            | Self::SetFilter {
                binder, pred: body, ..
            } => {
                if binder.set.uses_local(target) {
                    return true;
                }
                if pattern_binds_local(&binder.pattern, target) {
                    return false;
                }
                body.uses_local(target)
            }
            Self::Except { base, updates, .. } => {
                if base.uses_local(target) {
                    return true;
                }
                for u in updates {
                    for step in &u.path {
                        if let ExceptStep::Index(es) = step
                            && es.iter().any(|e| e.uses_local(target))
                        {
                            return true;
                        }
                    }
                    if u.at_local != target && u.value.uses_local(target) {
                        return true;
                    }
                }
                false
            }
            _ => {
                let mut found = false;
                self.visit_children(&mut |c| {
                    if !found && c.uses_local(target) {
                        found = true;
                    }
                });
                found
            }
        }
    }
}

fn pattern_binds_local(pat: &BinderPattern, target: LocalId) -> bool {
    match pat {
        BinderPattern::Single(id) => *id == target,
        BinderPattern::Tuple(ids) => ids.contains(&target),
    }
}

/// Complete semantically lowered specification for a root TLA+ module graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledSpec {
    pub root_module: String,
    pub module_names: Vec<String>,
    pub strings: Vec<String>,
    pub vars: Vec<VarDecl>,
    pub constants: Vec<ConstDecl>,
    pub declared_atoms: Vec<String>,
    pub ops: Vec<OpDef>,
    pub assumes: Vec<AssumeDef>,
    pub extern_modules: Vec<ExternModuleDecl>,
    pub default_init: Option<OpId>,
    pub default_next: Option<OpId>,
    pub default_spec: Option<OpId>,
}

impl CompiledSpec {
    /// Finds a variable by name.
    #[must_use]
    pub fn find_var(&self, name: &str) -> Option<VarId> {
        self.vars.iter().find(|v| v.name == name).map(|v| v.id)
    }

    /// Finds a declared constant by name.
    #[must_use]
    pub fn find_const(&self, name: &str) -> Option<&ConstDecl> {
        self.constants.iter().find(|c| c.name == name)
    }

    /// Finds a module-level operator by name.
    #[must_use]
    pub fn find_op(&self, name: &str) -> Option<&OpDef> {
        self.ops.iter().find(|o| o.name == name)
    }

    /// Returns an operator definition by [`OpId`].
    #[must_use]
    pub fn op(&self, id: OpId) -> &OpDef {
        &self.ops[usize::from(id.0)]
    }
}
