//! Untyped TLA+ abstract syntax tree produced by [`crate::parser`].

use eistla_ir::Span;

use crate::lexer::ProofStepKind;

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
    Theorem(TheoremAst),
    OpDef(OpDefAst),
    FuncDef(FuncDefAst),
    Instance(InstanceDeclAst),
    Submodule(Box<Module>),
    UseHide(UseHideAst),
}

/// Kind of theorem-family declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TheoremKind {
    Theorem,
    Lemma,
    Corollary,
    Proposition,
    Axiom,
}

/// Level modifier of a `NEW` declaration inside `ASSUME ... PROVE ...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewLevelAst {
    Constant,
    State,
    Action,
    Temporal,
}

/// Assumable item inside an `ASSUME ... PROVE ...` sequent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssumableAst {
    New {
        name: String,
        arity: usize,
        level: NewLevelAst,
        set: Option<Box<Expr>>,
        span: Span,
    },
    Expr {
        label: Option<String>,
        expr: Expr,
        span: Span,
    },
    Sequent(Box<TheoremStmtAst>),
}

/// Statement of a `THEOREM`/`LEMMA`/`COROLLARY`/`PROPOSITION`/`AXIOM` or proof step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TheoremStmtAst {
    Expr(Expr),
    AssumeProve {
        assumes: Vec<AssumableAst>,
        prove: Box<TheoremStmtAst>,
        span: Span,
    },
}

/// Fact cited in a TLAPS `BY`, `USE`, or `HIDE` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofFactAst {
    StepRef {
        kind: ProofStepKind,
        name: Option<String>,
        selectors: Vec<(String, Span)>,
        span: Span,
    },
    Expr(Expr),
}

impl ProofFactAst {
    /// Returns the source span of this proof fact.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::StepRef { span, .. } => *span,
            Self::Expr(e) => e.span(),
        }
    }
}

/// Definition reference cited after `DEF` / `DEFS` in `BY`, `USE`, or `HIDE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofDefRefAst {
    Symbol(String, Span),
    Expr(Expr),
}

impl ProofDefRefAst {
    /// Returns the source span of this definition reference.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Symbol(_, s) => *s,
            Self::Expr(e) => e.span(),
        }
    }
}

/// Top-level or proof-step `USE [ONLY] ...` or `HIDE ...` directive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UseHideAst {
    pub is_use: bool,
    pub only: bool,
    pub facts: Vec<ProofFactAst>,
    pub defs: Vec<ProofDefRefAst>,
    pub span: Span,
}

/// Local operator or function definition inside a proof `DEFINE` step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofDefineItemAst {
    OpDef(OpDefAst),
    FuncDef(FuncDefAst),
}

/// Body of a single TLAPS proof step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofStepBodyAst {
    Qed,
    Suffices(TheoremStmtAst),
    Pick { binders: Vec<BinderAst>, body: Expr },
    Case(Expr),
    Have(Expr),
    Take(Vec<BinderAst>),
    Witness(Vec<Expr>),
    Define(Vec<ProofDefineItemAst>),
    Use(UseHideAst),
    Hide(UseHideAst),
    Stmt(TheoremStmtAst),
}

/// Single step inside a structured TLAPS proof (`<n>label. ...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofStepAst {
    pub kind: ProofStepKind,
    pub name: Option<String>,
    pub body: ProofStepBodyAst,
    pub subproof: Option<Box<ProofAst>>,
    pub span: Span,
}

/// Parsed TLAPS proof block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofAst {
    Obvious(Span),
    Omitted(Span),
    By {
        only: bool,
        facts: Vec<ProofFactAst>,
        defs: Vec<ProofDefRefAst>,
        span: Span,
    },
    Steps {
        steps: Vec<ProofStepAst>,
        span: Span,
    },
}

impl ProofAst {
    /// Returns the source span of this proof block.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Obvious(s)
            | Self::Omitted(s)
            | Self::By { span: s, .. }
            | Self::Steps { span: s, .. } => *s,
        }
    }
}

/// `THEOREM` / `LEMMA` / `COROLLARY` / `PROPOSITION` / `AXIOM` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TheoremAst {
    pub kind: TheoremKind,
    pub name: Option<String>,
    pub stmt: TheoremStmtAst,
    pub proof: Option<ProofAst>,
    pub span: Span,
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

/// Bound variable pattern (`x`, `<<x, y>>`, or nested `<<x, <<y, z>>>>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinderPatAst {
    Single(String),
    Tuple(Vec<BinderPatAst>),
}

/// Bounded or unbounded variable binder (`x \in S`, `<<x, y>> \in S`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinderAst {
    pub pattern: BinderPatAst,
    pub set: Option<Box<Expr>>,
    pub span: Span,
}

/// Top-level or `LET` `[LOCAL] f[x \in S, ...] == expr` function definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuncDefAst {
    pub is_local: bool,
    pub name: String,
    pub binders: Vec<BinderAst>,
    pub body: Expr,
    pub span: Span,
}

/// Local definition inside `LET ... IN`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LetDefAst {
    Op(OpDefAst),
    FuncDef(FuncDefAst),
    Recursive(Vec<RecursiveDeclAst>, Span),
    Instance(InstanceDeclAst),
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
    Real(String, Span),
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
    UserPostfix {
        op: &'static str,
        expr: Box<Expr>,
        span: Span,
    },
    BinOp {
        op: BinOpAst,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    ActionCompose(Box<Expr>, Box<Expr>, Span),
    WhilePlus(Box<Expr>, Box<Expr>, Span),
    TempForall {
        vars: Vec<String>,
        body: Box<Expr>,
        span: Span,
    },
    TempExists {
        vars: Vec<String>,
        body: Box<Expr>,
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
    Labeled {
        label: String,
        params: Vec<String>,
        expr: Box<Expr>,
        span: Span,
    },
    StepRef {
        level: u32,
        name: String,
        selectors: Vec<(String, Span)>,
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
            | Self::Real(_, s)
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
            | Self::UserPostfix { span: s, .. }
            | Self::BinOp { span: s, .. }
            | Self::ActionCompose(_, _, s)
            | Self::WhilePlus(_, _, s)
            | Self::TempForall { span: s, .. }
            | Self::TempExists { span: s, .. }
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
            | Self::Lambda { span: s, .. }
            | Self::Labeled { span: s, .. }
            | Self::StepRef { span: s, .. } => *s,
        }
    }
}
