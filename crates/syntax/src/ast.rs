//! Untyped TLA+ abstract syntax tree produced by [`crate::parser`].

use eistla_ir::Span;

/// Parsed TLA+ module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    pub name: String,
    pub span: Span,
    pub extends: Vec<String>,
    pub items: Vec<ModuleItem>,
}

/// Top-level declaration inside a TLA+ module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModuleItem {
    Constants(Vec<ConstDeclAst>, Span),
    Variables(Vec<VarDeclAst>, Span),
    Recursive(Vec<RecursiveDeclAst>, Span),
    Assume(AssumeAst),
    OpDef(OpDefAst),
    Instance(InstanceDeclAst),
}

/// Declared `CONSTANT` parameter (0-ary or higher-order `Op(_, _)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstDeclAst {
    pub name: String,
    pub arity: usize,
    pub span: Span,
}

/// Declared `VARIABLE` state variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VarDeclAst {
    pub name: String,
    pub span: Span,
}

/// Forward `RECURSIVE Op(_, ...)` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecursiveDeclAst {
    pub name: String,
    pub arity: usize,
    pub span: Span,
}

/// `ASSUME [Name ==] expr` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssumeAst {
    pub name: Option<String>,
    pub expr: Expr,
    pub span: Span,
}

/// Formal parameter of a user-defined or local operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpParamAst {
    pub name: String,
    pub arity: usize,
    pub span: Span,
}

/// Top-level `[LOCAL] Op(...) == expr` definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDefAst {
    pub is_local: bool,
    pub name: String,
    pub params: Vec<OpParamAst>,
    pub body: Expr,
    pub span: Span,
}

/// `[LOCAL] [M ==] INSTANCE Target [WITH k <- v, ...]` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceDeclAst {
    pub is_local: bool,
    pub alias: Option<String>,
    pub params: Vec<OpParamAst>,
    pub target_module: String,
    pub substitutions: Vec<(String, Expr, Span)>,
    pub span: Span,
}

/// Bound variable pattern (`x` or `<<x, y>>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinderPatAst {
    Single(String),
    Tuple(Vec<String>),
}

/// Bounded or unbounded variable binder (`x \in S`, `<<x, y>> \in S`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinderAst {
    pub pattern: BinderPatAst,
    pub set: Option<Box<Expr>>,
    pub span: Span,
}

/// Local definition inside `LET ... IN`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LetDefAst {
    Op(OpDefAst),
    Recursive(Vec<RecursiveDeclAst>, Span),
}

/// Single step in an `EXCEPT` path (`![k]` or `!.field`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExceptStepAst {
    Field(String, Span),
    Index(Vec<Expr>, Span),
}

/// Single update arm in `[base EXCEPT ![k] = val]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExceptUpdateAst {
    pub path: Vec<ExceptStepAst>,
    pub value: Expr,
    pub span: Span,
}

/// Prefix unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOpAst {
    Not,
    Neg,
    Subset,
    Union,
    Domain,
    Enabled,
    Unchanged,
    Always,
    Eventually,
}

/// Infix binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOpAst {
    Implies,
    Iff,
    LeadsTo,
    And,
    Or,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Subseteq,
    Union,
    Intersect,
    SetDiff,
    Concat,
    Range,
    Add,
    Sub,
    Mul,
    IntDiv,
    Mod,
    Pow,
    MapTo,
    FuncCombine,
    UserInfix(&'static str),
}

impl BinOpAst {
    /// Canonical TLA+ operator symbol string matching infix `CONSTANT _ <op> _` / `WITH` names.
    #[must_use]
    pub const fn sym_name(self) -> &'static str {
        match self {
            Self::Implies => "=>",
            Self::Iff => "<=>",
            Self::LeadsTo => "~>",
            Self::And => "/\\",
            Self::Or => "\\/",
            Self::Eq => "=",
            Self::Neq => "/=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::In => "\\in",
            Self::NotIn => "\\notin",
            Self::Subseteq => "\\subseteq",
            Self::Union => "\\cup",
            Self::Intersect => "\\cap",
            Self::SetDiff => "\\",
            Self::Concat => "\\o",
            Self::Range => "..",
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::IntDiv => "\\div",
            Self::Mod => "%",
            Self::Pow => "^",
            Self::MapTo => ":>",
            Self::FuncCombine => "@@",
            Self::UserInfix(op) => op,
        }
    }
}

/// TLA+ expression AST node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    Bool(bool, Span),
    Int(i64, Span),
    Str(String, Span),
    Ident(String, Span),
    At(Span),
    Paren(Box<Expr>, Span),
    Tuple(Vec<Expr>, Span),
    SetEnum(Vec<Expr>, Span),
    SetFilter {
        binder: BinderAst,
        pred: Box<Expr>,
        span: Span,
    },
    SetMap {
        expr: Box<Expr>,
        binders: Vec<BinderAst>,
        span: Span,
    },
    FuncCtor {
        binders: Vec<BinderAst>,
        body: Box<Expr>,
        span: Span,
    },
    FuncSet {
        domain: Box<Expr>,
        codomain: Box<Expr>,
        span: Span,
    },
    RecordCtor(Vec<(String, Expr)>, Span),
    RecordSet(Vec<(String, Expr)>, Span),
    Except {
        base: Box<Expr>,
        updates: Vec<ExceptUpdateAst>,
        span: Span,
    },
    BoxAction {
        action: Box<Expr>,
        vars: Box<Expr>,
        span: Span,
    },
    AngleAction {
        action: Box<Expr>,
        vars: Box<Expr>,
        span: Span,
    },
    WeakFairness {
        vars: Box<Expr>,
        action: Box<Expr>,
        span: Span,
    },
    StrongFairness {
        vars: Box<Expr>,
        action: Box<Expr>,
        span: Span,
    },
    Unary {
        op: UnaryOpAst,
        expr: Box<Expr>,
        span: Span,
    },
    BinOp {
        op: BinOpAst,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Junction {
        is_or: bool,
        items: Vec<Expr>,
        span: Span,
    },
    Cross(Vec<Expr>, Span),
    Prime(Box<Expr>, Span),
    FieldAccess {
        record: Box<Expr>,
        field: String,
        span: Span,
    },
    FuncApp {
        func: Box<Expr>,
        args: Vec<Expr>,
        span: Span,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
        span: Span,
    },
    Qualified {
        module: Box<Expr>,
        name: String,
        span: Span,
    },
    If {
        cond: Box<Expr>,
        then_br: Box<Expr>,
        else_br: Box<Expr>,
        span: Span,
    },
    Case {
        arms: Vec<(Expr, Expr)>,
        other: Option<Box<Expr>>,
        span: Span,
    },
    Let {
        defs: Vec<LetDefAst>,
        body: Box<Expr>,
        span: Span,
    },
    Forall {
        binders: Vec<BinderAst>,
        body: Box<Expr>,
        span: Span,
    },
    Exists {
        binders: Vec<BinderAst>,
        body: Box<Expr>,
        span: Span,
    },
    Choose {
        binder: BinderAst,
        body: Box<Expr>,
        span: Span,
    },
    Lambda {
        params: Vec<String>,
        body: Box<Expr>,
        span: Span,
    },
}

impl Expr {
    /// Returns the source span of this AST expression.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Bool(_, s)
            | Self::Int(_, s)
            | Self::Str(_, s)
            | Self::Ident(_, s)
            | Self::At(s)
            | Self::Paren(_, s)
            | Self::Tuple(_, s)
            | Self::SetEnum(_, s)
            | Self::SetFilter { span: s, .. }
            | Self::SetMap { span: s, .. }
            | Self::FuncCtor { span: s, .. }
            | Self::FuncSet { span: s, .. }
            | Self::RecordCtor(_, s)
            | Self::RecordSet(_, s)
            | Self::Except { span: s, .. }
            | Self::BoxAction { span: s, .. }
            | Self::AngleAction { span: s, .. }
            | Self::WeakFairness { span: s, .. }
            | Self::StrongFairness { span: s, .. }
            | Self::Unary { span: s, .. }
            | Self::BinOp { span: s, .. }
            | Self::Junction { span: s, .. }
            | Self::Cross(_, s)
            | Self::Prime(_, s)
            | Self::FieldAccess { span: s, .. }
            | Self::FuncApp { span: s, .. }
            | Self::Call { span: s, .. }
            | Self::Qualified { span: s, .. }
            | Self::If { span: s, .. }
            | Self::Case { span: s, .. }
            | Self::Let { span: s, .. }
            | Self::Forall { span: s, .. }
            | Self::Exists { span: s, .. }
            | Self::Choose { span: s, .. }
            | Self::Lambda { span: s, .. } => *s,
        }
    }
}
