//! Evaluation errors, runtime context trait, evaluator trait, run configuration,
//! and model-checking outcomes.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::cfg::CfgFile;
use crate::hir::{
    BinOp, BuiltinOp, CompiledSpec, ExceptStep, HirExpr, LocalOpDef, OpBody, OpLevel, UnaryOp,
    unwrap_inst_wrapper_target,
};
use crate::intern::{ConstId, ExternId, InternTable, LocalId, OpId, Span};
use crate::value::{BuiltinSet, Perm, State, Value};

/// Specific cause of a TLA+ evaluation failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalErrorKind {
    AssertFailed { message: String },
    TypeError { message: String },
    EvalFailure { message: String },
    UnsupportedTemporal { message: String },
    UnboundVar { var: String },
    UnderspecifiedInit { var: String },
    InfiniteSet { message: String },
    DivisionByZero,
    ConfigError { message: String },
    IndexOutOfBounds { index: i64, len: usize },
}

/// Boxed payload of [`EvalError`] so `Result<T, EvalError>` remains pointer-sized on hot paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalErrorData {
    pub kind: EvalErrorKind,
    pub span: Span,
    pub frames: Vec<(String, Span)>,
    pub next_is_spec_eval_err: bool,
    pub liveness_is_runtime_err: bool,
}

/// Evaluation error with source span and call stack frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError(Box<EvalErrorData>);

const _: () = assert!(size_of::<EvalError>() == size_of::<usize>());

impl std::ops::Deref for EvalError {
    type Target = EvalErrorData;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for EvalError {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl EvalError {
    /// Creates an evaluation error at `span`.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn new(kind: EvalErrorKind, span: Span) -> Self {
        Self(Box::new(EvalErrorData {
            kind,
            span,
            frames: Vec::new(),
            next_is_spec_eval_err: false,
            liveness_is_runtime_err: false,
        }))
    }

    /// Marks this error as a spec evaluation error (TLC exit code 75 when raised in `Next`).
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn with_next_spec_eval(mut self) -> Self {
        self.0.next_is_spec_eval_err = true;
        self
    }

    /// Marks this error as a runtime evaluation error during liveness graph atom evaluation
    /// (TLC exit code 255).
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn with_liveness_runtime_err(mut self) -> Self {
        self.0.liveness_is_runtime_err = true;
        self
    }

    /// Attaches a calling operator stack frame to the error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn with_frame(mut self, name: impl Into<String>, span: Span) -> Self {
        self.0.frames.push((name.into(), span));
        self
    }

    /// Formats a human-readable message compatible with TLC error reporting.
    #[must_use]
    pub fn message(&self) -> String {
        match &self.kind {
            EvalErrorKind::AssertFailed { message } => format!(
                "The first argument of Assert evaluated to FALSE; the second argument was:\n{message}"
            ),
            EvalErrorKind::TypeError { message }
            | EvalErrorKind::EvalFailure { message }
            | EvalErrorKind::UnsupportedTemporal { message }
            | EvalErrorKind::InfiniteSet { message }
            | EvalErrorKind::ConfigError { message } => message.clone(),
            EvalErrorKind::UnboundVar { var } => {
                format!("Variable {var} is not assigned a value")
            }
            EvalErrorKind::UnderspecifiedInit { var } => {
                format!(
                    "State is not completely specified by the initial predicate; variable {var} is not assigned a value (current state is not a legal state)."
                )
            }
            EvalErrorKind::DivisionByZero => "Attempted integer division by zero".to_owned(),
            EvalErrorKind::IndexOutOfBounds { index, len } => {
                format!("Sequence index {index} out of bounds for length {len}")
            }
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for EvalError {}

/// Result type for TLA+ evaluation.
pub type EvalResult<T> = Result<T, EvalError>;

/// A single successor state produced by `Next` alongside an optional action span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub action_name: Option<String>,
    pub span: Option<Span>,
    pub state: State,
}

/// One state in a reconstructed counterexample trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceState {
    pub action_label: String,
    pub state: State,
}

/// Execution mode requested by CLI flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    Check,
    Simulate { traces: usize, depth: usize },
}

/// Multi-node distributed BFS cluster configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterConfig {
    pub nodes: Vec<String>,
    pub node_id: usize,
    pub batch_size: usize,
}

/// Dump output configuration for `-dump`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct DumpConfig {
    pub path: PathBuf,
    pub is_dot: bool,
    pub action_labels: bool,
    pub colorize: bool,
    pub snapshot: bool,
}

/// Configuration for `-generateSpecTE [nomonolith]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecTeConfig {
    pub nomonolith: bool,
}

/// One action/operator row in `-coverage` statistics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverageEntry {
    pub name: String,
    pub location: Option<String>,
    pub generated: u64,
    pub distinct: u64,
}

/// Collected coverage statistics for `-coverage`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoverageStats {
    pub entries: Vec<CoverageEntry>,
}

/// Parsed checker run configuration.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct RunConfig {
    pub mode: RunMode,
    pub workers: usize,
    pub seed: u64,
    pub fp_index: usize,
    pub check_deadlock: bool,
    pub tool_mode: bool,
    pub lncheck: String,
    pub cluster: Option<ClusterConfig>,
    pub work_dir: PathBuf,
    pub config_path: PathBuf,
    pub root_module: String,
    pub continue_on_error: bool,
    pub difftrace: bool,
    pub use_view: bool,
    pub terse: bool,
    pub debug: bool,
    pub nowarning: bool,
    pub coverage_mins: Option<usize>,
    pub dump: Option<DumpConfig>,
    pub checkpoint_mins: Option<usize>,
    pub recover_dir: Option<PathBuf>,
    pub metadir: Option<PathBuf>,
    pub cleanup: bool,
    pub dfid_max: Option<usize>,
    pub fpmem: Option<f64>,
    pub fpbits: u8,
    pub max_set_size: usize,
    pub user_file: Option<PathBuf>,
    pub generate_spec_te: Option<SpecTeConfig>,
    pub aril: i64,
    pub simulate_file: Option<PathBuf>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: true,
            tool_mode: false,
            lncheck: "default".to_owned(),
            cluster: None,
            work_dir: PathBuf::from("."),
            config_path: PathBuf::from("Spec.cfg"),
            root_module: "Spec".to_owned(),
            continue_on_error: false,
            difftrace: false,
            use_view: false,
            terse: false,
            debug: false,
            nowarning: false,
            coverage_mins: None,
            dump: None,
            checkpoint_mins: None,
            recover_dir: None,
            metadir: None,
            cleanup: false,
            dfid_max: None,
            fpmem: None,
            fpbits: 1,
            max_set_size: 1_000_000,
            user_file: None,
            generate_spec_te: None,
            aril: 0,
            simulate_file: None,
        }
    }
}

/// Model-checking statistics printed on completion or violation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckStats {
    pub states_generated: u64,
    pub distinct_states: u64,
    pub queue_left: usize,
    pub max_depth: usize,
    pub states_checked: u64,
    pub duration_ms: u64,
    pub dfid_mode: bool,
    pub recovered: Option<(u64, usize)>,
    pub coverage: Option<CoverageStats>,
}

/// Specific violation discovered while checking a specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Violation {
    AssumptionFalse {
        span: Span,
    },
    AssumptionEvalError {
        span: Span,
        message: String,
    },
    Deadlock {
        trace: Vec<TraceState>,
    },
    Invariant {
        name: String,
        in_init: bool,
        trace: Vec<TraceState>,
    },
    ActionProperty {
        label: String,
        span: Option<Span>,
        in_init: bool,
        trace: Vec<TraceState>,
    },
    Temporal {
        names: Vec<String>,
        trace: Vec<TraceState>,
        loop_start: Option<usize>,
        loop_action_label: Option<String>,
    },
    AssertFailure {
        exit_code: i32,
        message: String,
        trace: Vec<TraceState>,
        in_init: bool,
    },
    EvalFailure {
        exit_code: i32,
        message: String,
        trace: Vec<TraceState>,
    },
}

/// Overall checker run result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckOutcome {
    Success(CheckStats),
    CompletedWithViolations(Vec<Violation>, CheckStats),
    Violated(Violation, CheckStats),
    ViolatedWithPrior(Vec<Violation>, Violation, CheckStats),
    ConfigError(String),
    ParseError(String),
}

/// Built-in or standard-library operator that can participate in `.cfg` `<-` overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CfgBuiltinOp {
    BinOp(BinOp),
    UnaryOp(UnaryOp),
    Builtin(BuiltinOp),
    BuiltinSet(BuiltinSet),
    BooleanSet,
}

impl CfgBuiltinOp {
    /// Returns the expected parameter arity of this built-in operator.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn arity(self) -> usize {
        match self {
            Self::BinOp(_) => 2,
            Self::UnaryOp(_) => 1,
            Self::BuiltinSet(_) | Self::BooleanSet => 0,
            Self::Builtin(op) => match op {
                BuiltinOp::Any
                | BuiltinOp::JavaTime
                | BuiltinOp::Infinity
                | BuiltinOp::ToolboxTETrace
                | BuiltinOp::ToolboxTEPosition
                | BuiltinOp::EmptyBag
                | BuiltinOp::Trace
                | BuiltinOp::CounterExample
                | BuiltinOp::IOEnv => 0,
                BuiltinOp::Cardinality
                | BuiltinOp::IsFiniteSet
                | BuiltinOp::Len
                | BuiltinOp::Head
                | BuiltinOp::Tail
                | BuiltinOp::Seq
                | BuiltinOp::PrintT
                | BuiltinOp::Permutations
                | BuiltinOp::RandomElement
                | BuiltinOp::ToString
                | BuiltinOp::TLCGet
                | BuiltinOp::TLCEval
                | BuiltinOp::TLCFP
                | BuiltinOp::TLCDefer
                | BuiltinOp::IsABag
                | BuiltinOp::BagToSet
                | BuiltinOp::SetToBag
                | BuiltinOp::BagUnion
                | BuiltinOp::SubBag
                | BuiltinOp::BagCardinality
                | BuiltinOp::Warshall
                | BuiltinOp::RTnow
                | BuiltinOp::IsInjective
                | BuiltinOp::AntiFunction
                | BuiltinOp::SetToSeq
                | BuiltinOp::SetToSeqs
                | BuiltinOp::LongestCommonPrefix
                | BuiltinOp::Suffixes
                | BuiltinOp::AllSubSeqs
                | BuiltinOp::BitwiseNot
                | BuiltinOp::DyadicReduce
                | BuiltinOp::GraphsSimplePath
                | BuiltinOp::GraphsIsStronglyConnected
                | BuiltinOp::UndirectedSimplePath
                | BuiltinOp::UndirectedConnectedComponents
                | BuiltinOp::TLCNoOp
                | BuiltinOp::TLCModelValue
                | BuiltinOp::ToTrace
                | BuiltinOp::PickSuccessor
                | BuiltinOp::ToJson
                | BuiltinOp::ToJsonArray
                | BuiltinOp::ToJsonObject
                | BuiltinOp::JsonDeserialize
                | BuiltinOp::NdJsonDeserialize
                | BuiltinOp::ToCBOR
                | BuiltinOp::FromCBOR
                | BuiltinOp::CBORDeserialize
                | BuiltinOp::IOExec
                | BuiltinOp::Atoi
                | BuiltinOp::CSVRecords
                | BuiltinOp::SVGElemToString => 1,
                BuiltinOp::Append
                | BuiltinOp::SelectSeq
                | BuiltinOp::Print
                | BuiltinOp::Assert
                | BuiltinOp::SortSeq
                | BuiltinOp::TLCSet
                | BuiltinOp::BagIn
                | BuiltinOp::BagAdd
                | BuiltinOp::BagSub
                | BuiltinOp::BagLeq
                | BuiltinOp::BagOfAll
                | BuiltinOp::CopiesIn
                | BuiltinOp::RandomSubset
                | BuiltinOp::Cons
                | BuiltinOp::SelectInSeq
                | BuiltinOp::Quantify
                | BuiltinOp::KSubset
                | BuiltinOp::ChooseUnique
                | BuiltinOp::Contains
                | BuiltinOp::SelectLastInSeq
                | BuiltinOp::RemoveFirst
                | BuiltinOp::RemoveFirstMatch
                | BuiltinOp::IsPrefix
                | BuiltinOp::IsStrictPrefix
                | BuiltinOp::IsSuffix
                | BuiltinOp::IsStrictSuffix
                | BuiltinOp::RelationTransitiveClosure
                | BuiltinOp::BitwiseAnd
                | BuiltinOp::BitwiseOr
                | BuiltinOp::BitwiseXor
                | BuiltinOp::BitwiseShiftR
                | BuiltinOp::CombinatoricsChoose
                | BuiltinOp::AssertEq
                | BuiltinOp::AssertError
                | BuiltinOp::TLCGetOrDefault
                | BuiltinOp::TLCCache
                | BuiltinOp::JsonSerialize
                | BuiltinOp::NdJsonSerialize
                | BuiltinOp::CBORSerialize
                | BuiltinOp::IODeserialize
                | BuiltinOp::Deserialize
                | BuiltinOp::IOEnvExec
                | BuiltinOp::IOExecTemplate => 2,
                BuiltinOp::SubSeq
                | BuiltinOp::RandomSetOfSubsets
                | BuiltinOp::TestRandomSetOfSubsets
                | BuiltinOp::InsertAt
                | BuiltinOp::FoldSet
                | BuiltinOp::FoldBag
                | BuiltinOp::FoldFunction
                | BuiltinOp::FoldSeq
                | BuiltinOp::FoldLeft
                | BuiltinOp::FoldRight
                | BuiltinOp::FoldLeftDomain
                | BuiltinOp::FoldRightDomain
                | BuiltinOp::ReplaceFirstSubSeq
                | BuiltinOp::ReplaceAllSubSeqs
                | BuiltinOp::GraphsAreConnectedIn
                | BuiltinOp::UndirectedAreConnectedIn
                | BuiltinOp::IOSerialize
                | BuiltinOp::Serialize
                | BuiltinOp::IOEnvExecTemplate
                | BuiltinOp::CSVWrite
                | BuiltinOp::CSVRead
                | BuiltinOp::NodesOfDirectedMultiGraph
                | BuiltinOp::PointOnLine
                | BuiltinOp::DotDiGraph
                | BuiltinOp::ChiSquare => 3,
                BuiltinOp::RTBound
                | BuiltinOp::FoldFunctionOnSet
                | BuiltinOp::SelectInSubSeq
                | BuiltinOp::SelectLastInSubSeq
                | BuiltinOp::CausalOrder
                | BuiltinOp::CSVWriteRecord => 4,
                BuiltinOp::MapThenFoldSet
                | BuiltinOp::MapThenFoldBag
                | BuiltinOp::NodeOfRingNetwork => 5,
            },
        }
    }
}

/// Resolved target for an overridden built-in/stdlib operator in `.cfg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgBuiltinTarget {
    Op(OpId),
    Builtin(CfgBuiltinOp),
}

/// Runtime evaluation context providing interned strings/atoms, `.cfg` constant
/// bindings, operator overrides, constant caching, and deterministic RNG.
pub trait EvalContext: Send + Sync {
    /// Returns the shared interning table.
    fn intern(&self) -> &InternTable;

    /// Returns the loaded configuration file.
    fn cfg(&self) -> &CfgFile;

    /// Resolves any `.cfg` `lhs <- rhs` override for `op`, returning `op` itself
    /// when not overridden.
    fn resolve_op(&self, op: OpId) -> OpId;

    /// Returns the number of leading implicit `INSTANCE` arguments to skip when
    /// invoking an overridden parameterized-instance operator.
    fn override_skip_args(&self, _op: OpId) -> usize {
        0
    }

    /// Returns `true` if `op` is a public `INSTANCE` wrapper whose inner call must
    /// bypass `.cfg` overrides on its `$impl` target (unqualified `Substitute` parity).
    fn bypass_wrapper_override(&self, _op: OpId) -> bool {
        false
    }

    /// Returns `true` if `op` unconditionally bypasses `.cfg` overrides on its `$impl`
    /// target regardless of `Init`/`Next` vs `Tool.eval` context.
    fn static_bypass_wrapper_override(&self, op: OpId) -> bool {
        self.bypass_wrapper_override(op)
    }

    /// Returns `Some(seq)` if `op` is a zero-ary `$let_inst{seq}` boundary wrapper
    /// whose `.cfg` override bypass depends on whether `seq` is solver-active.
    fn dynamic_let_bypass_seq(&self, _op: OpId) -> Option<u32> {
        None
    }

    /// Returns `true` if any built-in/stdlib operator or non-`CONSTANT` `=` override is active.
    fn has_builtin_overrides(&self) -> bool {
        false
    }

    /// Resolves a `.cfg` `lhs <- rhs` override for a binary operator, if any.
    fn resolve_binop(&self, _op: BinOp) -> Option<CfgBuiltinTarget> {
        None
    }

    /// Resolves a `.cfg` `lhs <- rhs` override for a unary operator, if any.
    fn resolve_unary(&self, _op: UnaryOp) -> Option<CfgBuiltinTarget> {
        None
    }

    /// Resolves a `.cfg` `lhs <- rhs` override for a standard-library built-in operator, if any.
    fn resolve_builtin(&self, _op: BuiltinOp) -> Option<CfgBuiltinTarget> {
        None
    }

    /// Resolves a `.cfg` `lhs <- rhs` override for a built-in set (`Nat`, `Int`, `STRING`), if any.
    fn resolve_builtin_set(&self, _bs: BuiltinSet) -> Option<CfgBuiltinTarget> {
        None
    }

    /// Returns the built-in target if `op` was overridden via `op <- <builtin>`.
    fn resolve_op_builtin(&self, _op: OpId) -> Option<CfgBuiltinOp> {
        None
    }

    /// Returns a `.cfg` `=` override value for a defined 0-ary operator (`DefOp = Val`).
    fn const_op_override(&self, _op: OpId) -> Option<&Value> {
        None
    }

    /// Returns the bound value of `CONSTANT` `cid`, if assigned via `C = V`.
    fn const_value(&self, cid: ConstId) -> Option<&Value>;

    /// Returns the bound value of a parameterized `CONSTANT` `cid` for `args`,
    /// if assigned via `F(args...) = val`.
    fn const_param_value(&self, _cid: ConstId, _args: &[Value]) -> Option<&Value> {
        None
    }

    /// Returns `true` if `cid` has at least one parameterized assignment `F(args...) = val`.
    fn has_const_param_values(&self, _cid: ConstId) -> bool {
        false
    }

    /// Returns all parameterized `(args, val)` entries for `cid`.
    fn const_param_entries(&self, _cid: ConstId) -> Option<&[(Vec<Value>, Value)]> {
        None
    }

    /// Returns a `.cfg` parameterized `Op(args...) = val` override for a defined operator.
    fn op_param_override(&self, _op: OpId, _args: &[Value]) -> Option<&Value> {
        None
    }

    /// Returns all parameterized `(args, val)` override entries for `op`.
    fn op_param_entries(&self, _op: OpId) -> Option<&[(Vec<Value>, Value)]> {
        None
    }

    /// Returns the bound value of an external symbol `eid` (e.g. from `TraceData`).
    fn extern_value(&self, eid: ExternId) -> Option<&Value>;

    /// Returns a cached zero-ary constant-level operator value if precomputed.
    fn cached_const_op(&self, op: OpId) -> Option<&Value>;

    /// Caches a lazily evaluated zero-ary constant-level operator value.
    fn cache_const_op(&self, _op: OpId, _val: Value) {}

    /// Returns `true` if `op` may be lazily cached via [`Self::cache_const_op`].
    fn can_cache_const_op(&self, _op: OpId) -> bool {
        false
    }

    /// Returns `true` if `op` is effectively a zero-arg constant operator after `.cfg` overrides.
    fn is_eff_const_op(&self, _op: OpId) -> bool {
        false
    }

    /// Returns the active symmetry permutations (already closed under subgroup
    /// composition), empty if no `SYMMETRY` directive is active.
    fn symmetry_perms(&self) -> &[Perm];

    /// Computes the canonical 128-bit fingerprint of `state` under active `SYMMETRY`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if fingerprinting fails.
    fn canonical_fp128(&self, state: &State) -> EvalResult<u128>;

    /// Draws an element deterministically/pseudo-randomly from `items` for
    /// `RandomElement(S)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] if `items` is empty.
    fn random_element(&self, items: &[Value], span: Span) -> EvalResult<Value>;

    /// Reads a TLC register initialized by `TLCSet(reg, val)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `reg` is negative or uninitialized.
    fn tlc_get(&self, _reg: i64, span: Span) -> EvalResult<Value> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: "TLCGet called on uninitialized register".to_owned(),
            },
            span,
        ))
    }

    /// Writes a TLC register and returns `TRUE`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `reg` is negative.
    fn tlc_set(&self, reg: i64, _val: Value, span: Span) -> EvalResult<Value> {
        if reg < 0 {
            return Err(EvalError::new(
                EvalErrorKind::TypeError {
                    message: "TLCSet register index must be a non-negative integer".to_owned(),
                },
                span,
            ));
        }
        Ok(Value::Bool(true))
    }

    /// Returns a snapshot of all `(register, value)` pairs currently stored in TLC registers.
    fn tlc_registers_snapshot(&self) -> Vec<(i64, Value)> {
        Vec::new()
    }

    /// Merges `(register, value)` pairs into TLC registers (used to sync cluster nodes).
    fn tlc_registers_restore(&self, _regs: &[(i64, Value)]) {}

    /// Reads a string-keyed TLC register (`"level"`, `"diameter"`, `"distinct"`,
    /// `"queue"`, `"duration"`, `"config"`, `"stats"`, `"action"`, `"revision"`,
    /// `"-Dtlc2.tool.impl.Tool.cdot"`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] for unknown keys or when unsupported.
    fn tlc_get_str(&self, key: &str, span: Span) -> EvalResult<Value> {
        Err(EvalError::new(
            EvalErrorKind::EvalFailure {
                message: format!("TLCGet(\"{key}\") is not supported or uninitialized"),
            },
            span,
        ))
    }

    /// Reads a string-keyed TLC register with prime context (used for `TLCGet("action")'`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] for unknown keys or when unsupported.
    fn tlc_get_str_with_prime(&self, key: &str, _in_prime: bool, span: Span) -> EvalResult<Value> {
        self.tlc_get_str(key, span)
    }

    /// Writes a string-keyed TLC setting (`"exit"`, `"pause"`).
    ///
    /// # Errors
    ///
    /// Returns [`EvalErrorKind::EvalFailure`] for unknown keys.
    fn tlc_set_str(&self, key: &str, val: Value, span: Span) -> EvalResult<Value> {
        match key {
            "exit" => {
                if val == Value::Bool(true) {
                    record_thread_tlc_exit_call();
                    self.tlc_request_exit();
                }
                Ok(Value::Bool(true))
            }
            "pause" => Ok(Value::Bool(true)),
            _ => Err(EvalError::new(
                EvalErrorKind::EvalFailure {
                    message: format!("TLCSet(\"{key}\", ...) is unknown or unsupported"),
                },
                span,
            )),
        }
    }

    /// Requests graceful early termination (triggered by `TLCSet("exit", TRUE)`).
    fn tlc_request_exit(&self) {}

    /// Returns `true` if `TLCSet("exit", TRUE)` has been executed.
    fn tlc_exit_requested(&self) -> bool {
        false
    }

    /// Returns current epoch milliseconds masked to 31 bits (`0..=2147483647`).
    #[allow(clippy::cast_possible_truncation)]
    fn java_time(&self) -> i64 {
        let ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        ((ms as u64) & 0x7FFF_FFFF).cast_signed()
    }

    /// Computes canonical 64-bit fingerprint for `TLCFP(v)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if `v` cannot be fingerprinted (e.g. infinite set).
    fn tlc_fp(&self, val: &Value, span: Span) -> EvalResult<i64> {
        crate::value::tlc_fp64(val, self.intern(), current_tlc_fp_index(), span)
    }

    /// Looks up a memoized `TLCExt!TLCCache(expr, closure)` value.
    fn tlc_cache_get(&self, _site: u64, _closure: &Value) -> Option<Value> {
        None
    }

    /// Stores a memoized `TLCExt!TLCCache(expr, closure)` value.
    fn tlc_cache_insert(&self, _site: u64, _closure: Value, _val: Value) {}

    /// Draws the next deterministic/pseudo-random 64-bit word for `RandomElement` /
    /// `Randomization`.
    #[allow(clippy::cast_possible_truncation)]
    fn next_rng_u64(&self) -> u64 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9e37_79b9_7f4a_7c15_u64, |d| d.as_nanos() as u64);
        now ^ 0xbf58_476d_1ce4_e5b9
    }

    /// Returns the base deterministic PRNG seed configured for this context.
    fn rng_seed(&self) -> u64 {
        0x9e37_79b9_7f4a_7c15
    }

    /// Returns a shared `'static` handle to this context if available, avoiding
    /// per-capture context cloning when constructing lazy function values.
    fn shared_context(&self) -> Option<std::sync::Arc<dyn EvalContext>> {
        None
    }

    /// Returns the underlying unpermuted context if `self` is a `SYMMETRY`-permuted wrapper.
    fn unpermuted_base(&self) -> Option<&std::sync::Arc<dyn EvalContext>> {
        None
    }

    /// Returns the active model-value permutation if `self` is a `SYMMETRY`-permuted wrapper.
    fn active_atom_perm(&self) -> Option<&crate::value::Perm> {
        None
    }

    /// Optional runtime type erasure for fast-path downcasting (e.g. `RuntimeContext`).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Returns `true` if operator `op` (after applying `.cfg` overrides transitively)
    /// evaluates strictly at constant level (`== OpLevel::Constant`).
    fn op_is_const(&self, spec: &CompiledSpec, op: OpId) -> bool {
        expr_level(
            spec,
            &|id| self.resolve_op(id),
            &HirExpr::OpCall {
                op,
                args: Vec::new(),
                span: Span::default(),
            },
        ) == OpLevel::Constant
    }

    /// Returns `true` if operator `op` (after applying `.cfg` overrides transitively)
    /// evaluates at constant or state level (`<= OpLevel::State`).
    fn op_is_state_or_const(&self, spec: &CompiledSpec, op: OpId) -> bool {
        expr_level(
            spec,
            &|id| self.resolve_op(id),
            &HirExpr::OpCall {
                op,
                args: Vec::new(),
                span: Span::default(),
            },
        ) <= OpLevel::State
    }
}

/// Decomposed `SPECIFICATION` formula (`Init /\ [][Next]_vars /\ WF/SF...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecDecomposition {
    pub has_init: bool,
    pub init: HirExpr,
    pub has_next: bool,
    pub next: HirExpr,
    pub vars: HirExpr,
    pub fairness: Vec<(bool, HirExpr, HirExpr)>,
    pub quantified_fairness: Vec<HirExpr>,
    pub temporal_assumptions: Vec<HirExpr>,
}

/// Per-thread TLC runtime metrics and per-state PRNG state for `TLCGet` and `Random*`.
#[derive(Clone, Copy, Default)]
pub struct TlcScopeState {
    pub level: i64,
    pub diameter: i64,
    pub distinct: i64,
    pub queue: i64,
    pub rng_state: Option<u64>,
}

thread_local! {
    static TLC_SCOPE: RefCell<TlcScopeState> = const { RefCell::new(TlcScopeState {
        level: 0,
        diameter: 0,
        distinct: 0,
        queue: 0,
        rng_state: None,
    }) };
    static TLC_WORKER_REGS: RefCell<Option<HashMap<i64, Value>>> = const { RefCell::new(None) };
    static TLC_LOCAL_EXIT_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TLC_RUN_META: RefCell<Option<TlcRunMeta>> = const { RefCell::new(None) };
    static TLC_TRACE_PROVIDER: Cell<Option<*const (dyn TlcTraceProvider + 'static)>> =
        const { Cell::new(None) };
    static TLC_SOLVER_ACTION: RefCell<Option<TlcActionInfo>> = const { RefCell::new(None) };
    static TLC_INIT_STATE_PROVIDER: Cell<Option<*const (dyn TlcInitStateProvider + 'static)>> =
        const { Cell::new(None) };
}

/// Action metadata returned by `TLCGet("action")` and `TLCGet("action")'`.
#[derive(Clone, Debug, Default)]
pub struct TlcActionInfo {
    pub name: String,
    pub span: Option<Span>,
    pub context: Option<Value>,
}

/// Read-only per-run configuration metadata for `TLCGet("config")`, `TLCGet("stats")`, and `TLCFP`.
#[derive(Clone, Debug)]
pub struct TlcRunMeta {
    pub mode: String,
    pub worker: i64,
    pub depth: i64,
    pub deadlock: bool,
    pub traces: i64,
    pub install: String,
    pub fp_index: usize,
    pub completed_traces: Arc<AtomicI64>,
    pub terse: bool,
    pub max_set_size: usize,
    pub user_file: Option<Arc<Mutex<BufWriter<File>>>>,
    pub action_counts: Arc<Mutex<BTreeMap<String, i64>>>,
    pub states_generated: Arc<AtomicU64>,
    pub start_instant: Instant,
}

impl TlcRunMeta {
    /// Builds [`TlcRunMeta`] from a [`RunConfig`] and effective deadlock setting.
    #[must_use]
    pub fn from_run_config(cfg: &RunConfig, effective_deadlock: bool) -> Self {
        let (mode, depth, traces) = match cfg.mode {
            RunMode::Check => ("bfs".to_owned(), -1, 0),
            RunMode::Simulate { traces, depth } => (
                "simulate".to_owned(),
                i64::try_from(depth).unwrap_or(i64::MAX),
                i64::try_from(traces).unwrap_or(i64::MAX),
            ),
        };
        let install = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let user_file = cfg.user_file.as_ref().and_then(|p| {
            let resolved = if p.is_relative() {
                cfg.work_dir.join(p)
            } else {
                p.clone()
            };
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(resolved)
                .ok()
                .map(|f| Arc::new(Mutex::new(BufWriter::new(f))))
        });
        Self {
            mode,
            worker: i64::try_from(cfg.workers.max(1)).unwrap_or(i64::MAX),
            depth,
            deadlock: effective_deadlock,
            traces,
            install,
            fp_index: cfg.fp_index,
            completed_traces: Arc::new(AtomicI64::new(0)),
            terse: cfg.terse,
            max_set_size: cfg.max_set_size.max(1),
            user_file,
            action_counts: Arc::new(Mutex::new(BTreeMap::new())),
            states_generated: Arc::new(AtomicU64::new(0)),
            start_instant: Instant::now(),
        }
    }

    pub fn inc_completed_traces(&self) {
        let _ = self.completed_traces.fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn completed_traces_count(&self) -> i64 {
        self.completed_traces.load(Ordering::Relaxed)
    }

    /// Merges per-action firing counts into the run-wide action table.
    pub fn record_actions(&self, counts: &HashMap<String, i64>) {
        if counts.is_empty() {
            return;
        }
        if let Ok(mut map) = self.action_counts.lock() {
            for (k, v) in counts {
                *map.entry(k.clone()).or_insert(0) += *v;
            }
        }
    }

    /// Increments a single action count in the run-wide action table.
    pub fn record_action_name(&self, name: &str) {
        if name.is_empty() {
            return;
        }
        if let Ok(mut map) = self.action_counts.lock() {
            *map.entry(name.to_owned()).or_insert(0) += 1;
        }
    }

    /// Snapshots accumulated per-action firing counts for `TLCGet("stats").behavior.actions`.
    #[must_use]
    pub fn snapshot_actions(&self) -> Option<Vec<(String, i64)>> {
        let map = self.action_counts.lock().ok()?;
        if map.is_empty() {
            None
        } else {
            Some(map.iter().map(|(k, v)| (k.clone(), *v)).collect())
        }
    }
}

/// Returns whether `-terse` mode is active on the current thread.
#[must_use]
pub fn current_tlc_terse() -> bool {
    TLC_RUN_META.with(|c| c.borrow().as_ref().is_some_and(|m| m.terse))
}

/// Returns the active `-maxSetSize` bound on the current thread (defaults to `1_000_000`).
#[must_use]
pub fn current_max_set_size() -> usize {
    TLC_RUN_META.with(|c| c.borrow().as_ref().map_or(1_000_000, |m| m.max_set_size))
}

/// Validates that `len` does not exceed the active `-maxSetSize` bound.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] when `len > current_max_set_size()`.
#[inline]
pub fn check_max_set_size(len: usize, span: Span) -> EvalResult<()> {
    let limit = current_max_set_size();
    if len > limit {
        return Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: format!("Attempted to construct a set with too many elements (>{limit})."),
            },
            span,
        ));
    }
    Ok(())
}

/// Validates that `len` does not exceed TLC's dynamic set materialization bound
/// `max(10, -maxSetSize)`.
///
/// # Errors
///
/// Returns [`EvalErrorKind::InfiniteSet`] when `len > current_max_set_size().max(10)`.
#[inline]
pub fn check_max_set_size_tlc(len: usize, span: Span) -> EvalResult<()> {
    let limit = current_max_set_size();
    if len > limit.max(10) {
        return Err(EvalError::new(
            EvalErrorKind::InfiniteSet {
                message: format!("Attempted to construct a set with too many elements (>{limit})."),
            },
            span,
        ));
    }
    Ok(())
}

thread_local! {
    static TLC_USER_OUTPUT_SUPPRESS_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SOLVER_LET_SEQS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// Returns `true` if `$let_inst{seq}` is currently active on the `ActionSolver` or
/// `Liveness` spine on this thread (meaning `.cfg` overrides apply rather than bypass).
#[must_use]
pub fn is_solver_let_seq_active(seq: u32) -> bool {
    SOLVER_LET_SEQS.with(|c| c.borrow().contains(&seq))
}

/// Captures the active solver `LET ... INSTANCE` sequence IDs on the current thread.
#[must_use]
pub fn current_solver_let_seqs() -> Vec<u32> {
    SOLVER_LET_SEQS.with(|c| c.borrow().clone())
}

/// RAII guard pushing or replacing the active solver `LET ... INSTANCE` sequence IDs
/// on the current thread, restoring the previous list unconditionally on drop.
pub struct SolverLetSeqsGuard {
    prev: Vec<u32>,
}

impl SolverLetSeqsGuard {
    /// Appends `seqs` to the active solver `LET ... INSTANCE` sequence set.
    #[must_use]
    pub fn push(seqs: &[u32]) -> Self {
        let prev = SOLVER_LET_SEQS.with(|c| {
            let mut cur = c.borrow_mut();
            let old = cur.clone();
            cur.extend_from_slice(seqs);
            old
        });
        Self { prev }
    }

    /// Replaces the active solver `LET ... INSTANCE` sequence set with `next`.
    #[must_use]
    pub fn set(next: Vec<u32>) -> Self {
        let prev = SOLVER_LET_SEQS.with(|c| std::mem::replace(&mut *c.borrow_mut(), next));
        Self { prev }
    }
}

impl Drop for SolverLetSeqsGuard {
    fn drop(&mut self) {
        let prev = std::mem::take(&mut self.prev);
        SOLVER_LET_SEQS.with(|c| {
            *c.borrow_mut() = prev;
        });
    }
}

/// RAII guard suppressing `Print`/`PrintT` emissions on the current thread (e.g. during
/// counterexample trace reconstruction replay).
pub struct TlcPrintSuppressGuard;

impl TlcPrintSuppressGuard {
    #[must_use]
    pub fn push() -> Self {
        TLC_USER_OUTPUT_SUPPRESS_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for TlcPrintSuppressGuard {
    fn drop(&mut self) {
        TLC_USER_OUTPUT_SUPPRESS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Writes a line of `Print`/`PrintT` user output to `-userFile` (if configured) or stdout.
pub fn write_tlc_user_output(line: &str) {
    if TLC_USER_OUTPUT_SUPPRESS_DEPTH.with(std::cell::Cell::get) > 0 {
        return;
    }
    let sink = TLC_RUN_META.with(|c| c.borrow().as_ref().and_then(|m| m.user_file.clone()));
    if let Some(file_mutex) = sink
        && let Ok(mut w) = file_mutex.lock()
    {
        let _ = writeln!(w, "{line}");
        let _ = w.flush();
        return;
    }
    println!("{line}");
    let _ = std::io::stdout().flush();
}

/// RAII guard pushing [`TlcRunMeta`] onto the current thread.
pub struct TlcRunMetaGuard {
    prev: Option<TlcRunMeta>,
}

impl TlcRunMetaGuard {
    #[must_use]
    pub fn push(meta: TlcRunMeta) -> Self {
        let prev = TLC_RUN_META.with(|cell| cell.borrow_mut().replace(meta));
        Self { prev }
    }
}

impl Drop for TlcRunMetaGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        TLC_RUN_META.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Returns the current thread's [`TlcRunMeta`], if installed.
#[must_use]
pub fn current_tlc_run_meta() -> Option<TlcRunMeta> {
    TLC_RUN_META.with(|c| c.borrow().clone())
}

/// Returns the active polynomial index for `TLCFP` (defaults to `1`).
#[must_use]
pub fn current_tlc_fp_index() -> usize {
    TLC_RUN_META.with(|c| c.borrow().as_ref().map_or(1, |m| m.fp_index))
}

/// Scoped lazy provider for `TLCExt!Trace`, `TLCExt!CounterExample`,
/// `TLCGet("action")`, and `TLCGet("stats")` behavior action counts.
pub trait TlcTraceProvider {
    /// Returns the trace from the initial state up to the current state.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if trace reconstruction fails.
    fn current_trace(&self) -> EvalResult<Vec<TraceState>>;

    /// Returns the action entering the current state (`primed == false`) or leaving
    /// it (`primed == true`), if available.
    fn current_action(&self, _primed: bool) -> Option<TlcActionInfo> {
        None
    }

    /// Returns per-action firing counts along the current behavior for `TLCGet("stats")`.
    fn behavior_actions(&self) -> Option<Vec<(String, i64)>> {
        None
    }
}

/// RAII guard pushing a borrowed [`TlcTraceProvider`] onto the current thread.
pub struct TlcTraceGuard<'a> {
    prev: Option<*const (dyn TlcTraceProvider + 'static)>,
    _marker: std::marker::PhantomData<&'a dyn TlcTraceProvider>,
}

impl<'a> TlcTraceGuard<'a> {
    #[must_use]
    pub fn push(provider: &'a dyn TlcTraceProvider) -> Self {
        let raw: *const dyn TlcTraceProvider = provider;
        // SAFETY: `PhantomData<&'a ...>` ties the guard lifetime to `'a`, and `Drop`
        // restores `prev` unconditionally before `'a` ends.
        #[allow(clippy::missing_transmute_annotations, clippy::transmute_ptr_to_ptr)]
        let static_raw: *const (dyn TlcTraceProvider + 'static) =
            unsafe { std::mem::transmute(raw) };
        let prev = TLC_TRACE_PROVIDER.with(|c| c.replace(Some(static_raw)));
        Self {
            prev,
            _marker: std::marker::PhantomData,
        }
    }
}

impl TlcTraceGuard<'static> {
    /// Temporarily clears the active [`TlcTraceProvider`] (`current_tlc_trace()` returns
    /// `Ok(None)`), restoring the previous provider on drop.
    #[must_use]
    pub fn clear() -> Self {
        let prev = TLC_TRACE_PROVIDER.with(|c| c.replace(None));
        Self {
            prev,
            _marker: std::marker::PhantomData,
        }
    }
}

impl Drop for TlcTraceGuard<'_> {
    fn drop(&mut self) {
        let prev = self.prev;
        TLC_TRACE_PROVIDER.with(|c| c.set(prev));
    }
}

/// Reads the current trace from the active [`TlcTraceProvider`], if any.
///
/// # Errors
///
/// Returns [`EvalError`] if the active provider fails to reconstruct the trace.
pub fn current_tlc_trace() -> EvalResult<Option<Vec<TraceState>>> {
    let ptr = TLC_TRACE_PROVIDER.with(Cell::get);
    let Some(p) = ptr else {
        return Ok(None);
    };
    // SAFETY: `TlcTraceGuard` guarantees `p` remains valid for the active scope.
    let provider = unsafe { &*p };
    provider.current_trace().map(Some)
}

/// Reads the current action metadata (`primed == true` for `TLCGet("action")'`).
#[must_use]
pub fn current_tlc_action(primed: bool) -> Option<TlcActionInfo> {
    if let Some(ptr) = TLC_TRACE_PROVIDER.with(Cell::get) {
        // SAFETY: `TlcTraceGuard` guarantees `ptr` remains valid for the active scope.
        let provider = unsafe { &*ptr };
        if let Some(info) = provider.current_action(primed) {
            return Some(info);
        }
    }
    if primed {
        return TLC_SOLVER_ACTION.with(|c| c.borrow().clone());
    }
    None
}

/// RAII guard pushing a solver action onto `TLC_SOLVER_ACTION` for `TLCGet("action")'`
/// inside `Next` evaluation, restoring the previous value on drop/unwind.
pub struct TlcSolverActionGuard {
    prev: Option<TlcActionInfo>,
}

impl TlcSolverActionGuard {
    #[must_use]
    pub fn push(action: Option<TlcActionInfo>) -> Self {
        let prev = TLC_SOLVER_ACTION.with(|c| std::mem::replace(&mut *c.borrow_mut(), action));
        Self { prev }
    }
}

impl Drop for TlcSolverActionGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        TLC_SOLVER_ACTION.with(|c| {
            *c.borrow_mut() = prev;
        });
    }
}

/// Updates the current thread's active solver action for `TLCGet("action")'` inside `Next`.
pub fn set_tlc_solver_action(action: Option<TlcActionInfo>) {
    TLC_SOLVER_ACTION.with(|c| {
        *c.borrow_mut() = action;
    });
}

/// Scoped provider exposing bound initial-state variables during `Init` evaluation
/// so `TLCExt!Trace` returns `<<partial_init_record>>` (`Len(Trace) = 1`).
pub trait TlcInitStateProvider {
    /// Returns currently bound `(var_index, value)` pairs in the partial `Init` state.
    fn partial_init_state(&self) -> Vec<(usize, Value)>;
}

/// RAII guard pushing a borrowed [`TlcInitStateProvider`] onto the current thread.
pub struct TlcInitStateGuard<'a> {
    prev: Option<*const (dyn TlcInitStateProvider + 'static)>,
    _marker: std::marker::PhantomData<&'a dyn TlcInitStateProvider>,
}

impl<'a> TlcInitStateGuard<'a> {
    #[must_use]
    pub fn push(provider: &'a dyn TlcInitStateProvider) -> Self {
        let raw: *const dyn TlcInitStateProvider = provider;
        // SAFETY: `PhantomData<&'a ...>` ties the guard lifetime to `'a`, and `Drop`
        // restores `prev` unconditionally before `'a` ends.
        #[allow(clippy::missing_transmute_annotations, clippy::transmute_ptr_to_ptr)]
        let static_raw: *const (dyn TlcInitStateProvider + 'static) =
            unsafe { std::mem::transmute(raw) };
        let prev = TLC_INIT_STATE_PROVIDER.with(|c| c.replace(Some(static_raw)));
        Self {
            prev,
            _marker: std::marker::PhantomData,
        }
    }
}

impl Drop for TlcInitStateGuard<'_> {
    fn drop(&mut self) {
        let prev = self.prev;
        TLC_INIT_STATE_PROVIDER.with(|c| c.set(prev));
    }
}

/// Reads the bound `(var_index, value)` pairs from the active [`TlcInitStateProvider`], if any.
#[must_use]
pub fn current_tlc_init_state() -> Option<Vec<(usize, Value)>> {
    let ptr = TLC_INIT_STATE_PROVIDER.with(Cell::get)?;
    // SAFETY: `TlcInitStateGuard` guarantees `ptr` remains valid for the active scope.
    let provider = unsafe { &*ptr };
    Some(provider.partial_init_state())
}

/// Reads per-action counts for `TLCGet("stats").behavior.actions`.
#[must_use]
pub fn current_tlc_behavior_actions() -> Option<Vec<(String, i64)>> {
    let ptr = TLC_TRACE_PROVIDER.with(Cell::get)?;
    // SAFETY: `TlcTraceGuard` guarantees `ptr` remains valid for the active scope.
    let provider = unsafe { &*ptr };
    provider.behavior_actions()
}

/// Returns the current thread's monotonic counter of `TLCSet("exit", TRUE)` calls.
#[must_use]
pub fn current_thread_tlc_exit_epoch() -> u64 {
    TLC_LOCAL_EXIT_EPOCH.with(std::cell::Cell::get)
}

/// Records that the current thread invoked `TLCSet("exit", TRUE)`.
pub fn record_thread_tlc_exit_call() {
    TLC_LOCAL_EXIT_EPOCH.with(|c| c.set(c.get().wrapping_add(1)));
}

/// RAII guard pushing a [`TlcScopeState`] onto the current thread's TLC scope stack.
pub struct TlcScopeGuard {
    prev: TlcScopeState,
}

impl TlcScopeGuard {
    #[must_use]
    pub fn push(next: TlcScopeState) -> Self {
        let prev = TLC_SCOPE.with(|cell| {
            let mut cur = cell.borrow_mut();
            let old = *cur;
            *cur = next;
            old
        });
        Self { prev }
    }
}

impl Drop for TlcScopeGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        TLC_SCOPE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Reads the current thread-local TLC scope metrics snapshot.
#[must_use]
pub fn current_tlc_scope() -> TlcScopeState {
    TLC_SCOPE.with(|c| *c.borrow())
}

/// Reads the current thread-local TLC BFS level (`TLCGet("level")`).
#[must_use]
pub fn current_tlc_level() -> i64 {
    TLC_SCOPE.with(|c| c.borrow().level)
}

/// Advances the thread-local per-state PRNG if active, returning `None` otherwise.
#[must_use]
pub fn next_tlc_scope_rng_u64() -> Option<u64> {
    TLC_SCOPE.with(|cell| {
        let mut s = cell.borrow_mut();
        s.rng_state.as_mut().map(splitmix64_next)
    })
}

/// Advances a `SplitMix64` PRNG state word and returns the mixed output.
#[inline]
pub const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Mixes a base seed, 128-bit state fingerprint, and salt into a per-state PRNG seed.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn mix_state_rng_seed(base_seed: u64, state_fp: u128, salt: u64) -> u64 {
    let lo = state_fp as u64;
    let hi = (state_fp >> 64) as u64;
    let mut s = base_seed ^ lo ^ hi.rotate_left(17) ^ salt;
    splitmix64_next(&mut s)
}

/// RAII guard installing a worker-local `TLCSet`/`TLCGet` register overlay on the current thread.
pub struct TlcWorkerRegGuard {
    prev: Option<HashMap<i64, Value>>,
    finished: bool,
}

impl TlcWorkerRegGuard {
    #[must_use]
    pub fn enter(regs: HashMap<i64, Value>) -> Self {
        let prev = TLC_WORKER_REGS.with(|cell| cell.borrow_mut().replace(regs));
        Self {
            prev,
            finished: false,
        }
    }

    #[must_use]
    pub fn finish(mut self) -> HashMap<i64, Value> {
        self.finished = true;
        let prev = self.prev.take();
        TLC_WORKER_REGS.with(|cell| {
            let mut slot = cell.borrow_mut();
            let cur = slot.take().unwrap_or_default();
            *slot = prev;
            cur
        })
    }
}

impl Drop for TlcWorkerRegGuard {
    fn drop(&mut self) {
        if !self.finished {
            let prev = self.prev.take();
            TLC_WORKER_REGS.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
}

/// Reads register `reg` from the current worker-local overlay, if present.
#[must_use]
pub fn tlc_worker_reg_get(reg: i64) -> Option<Value> {
    TLC_WORKER_REGS.with(|cell| cell.borrow().as_ref().and_then(|m| m.get(&reg).cloned()))
}

/// Writes `(reg, val)` into the current worker-local overlay if active, returning `Err(val)` otherwise.
///
/// # Errors
///
/// Returns `Err(val)` when no worker-local register overlay is active on the current thread.
pub fn tlc_worker_reg_set(reg: i64, val: Value) -> Result<(), Value> {
    TLC_WORKER_REGS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if let Some(map) = guard.as_mut() {
            map.insert(reg, val);
            Ok(())
        } else {
            Err(val)
        }
    })
}

/// Drains and returns all pending writes from the current thread's worker-local
/// register overlay while keeping the guard active.
#[must_use]
pub fn tlc_worker_regs_drain() -> HashMap<i64, Value> {
    TLC_WORKER_REGS.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.as_mut().map_or_else(HashMap::new, std::mem::take)
    })
}

/// Action property `[][A]_v` extracted from a `.cfg` `PROPERTY` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionPropCheck {
    pub prop_name: String,
    pub display_label: String,
    pub span: Option<Span>,
    pub action: HirExpr,
    pub vars: HirExpr,
    /// Optional compiled `(owner_op_id, index_within_owner_op)` identifying a compiled box helper.
    pub compiled_target: Option<(OpId, u16)>,
}

/// Classified safety, action, and temporal properties from a `.cfg` file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PropertyChecks {
    pub invalid_invariants: Vec<String>,
    pub const_invariants: Vec<(String, OpId)>,
    pub const_properties: Vec<(String, OpId)>,
    pub invariants: Vec<(String, OpId)>,
    pub box_invariants: Vec<(String, HirExpr, Span)>,
    pub box_invariant_targets: Vec<Option<(OpId, u16)>>,
    pub init_checks: Vec<(String, HirExpr, Span)>,
    pub action_props: Vec<ActionPropCheck>,
    pub liveness: Vec<(String, OpId)>,
    pub liveness_exprs: Vec<(String, HirExpr)>,
}

/// Collects all top-level (conjunctive) `BoxAction` and `Always` AST nodes within a single
/// operator body in deterministic left-to-right traversal order.
pub fn collect_op_box_nodes<'a>(
    body: &'a HirExpr,
    out_actions: &mut Vec<&'a HirExpr>,
    out_box_invs: &mut Vec<&'a HirExpr>,
) {
    match body {
        HirExpr::And(items, _) => {
            for item in items {
                collect_op_box_nodes(item, out_actions, out_box_invs);
            }
        }
        HirExpr::BoxAction { .. } => out_actions.push(body),
        HirExpr::Always(..) => out_box_invs.push(body),
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum LevelCtx<'a> {
    Fn(&'a dyn Fn(OpId) -> OpId),
    Ctx(&'a dyn EvalContext),
}

impl LevelCtx<'_> {
    fn resolve_op(self, id: OpId) -> OpId {
        match self {
            Self::Fn(f) => f(id),
            Self::Ctx(c) => c.resolve_op(id),
        }
    }

    fn is_overridden_to_const_or_builtin(self, id: OpId) -> bool {
        match self {
            Self::Fn(_) => false,
            Self::Ctx(c) => c.const_op_override(id).is_some() || c.resolve_op_builtin(id).is_some(),
        }
    }

    fn bypass_wrapper_override(self, id: OpId) -> bool {
        match self {
            Self::Fn(_) => false,
            Self::Ctx(c) => c.bypass_wrapper_override(id),
        }
    }

    fn override_skip_args(self, id: OpId) -> usize {
        match self {
            Self::Fn(_) => 0,
            Self::Ctx(c) => c.override_skip_args(id),
        }
    }

    fn resolve_op_builtin(self, id: OpId) -> Option<CfgBuiltinOp> {
        match self {
            Self::Fn(_) => None,
            Self::Ctx(c) => c.resolve_op_builtin(id),
        }
    }

    fn const_op_override_present(self, id: OpId) -> bool {
        match self {
            Self::Fn(_) => false,
            Self::Ctx(c) => c.const_op_override(id).is_some(),
        }
    }

    fn resolve_target_op(self, target: CfgBuiltinTarget) -> Option<OpId> {
        match target {
            CfgBuiltinTarget::Op(id) => Some(self.resolve_op(id)),
            CfgBuiltinTarget::Builtin(_) => None,
        }
    }

    fn resolve_binop_op(self, op: BinOp) -> Option<OpId> {
        match self {
            Self::Ctx(c) => c.resolve_binop(op).and_then(|t| self.resolve_target_op(t)),
            Self::Fn(_) => None,
        }
    }

    fn resolve_unary_op(self, op: UnaryOp) -> Option<OpId> {
        match self {
            Self::Ctx(c) => c.resolve_unary(op).and_then(|t| self.resolve_target_op(t)),
            Self::Fn(_) => None,
        }
    }

    fn resolve_builtin_op(self, op: BuiltinOp) -> Option<OpId> {
        match self {
            Self::Ctx(c) => c
                .resolve_builtin(op)
                .and_then(|t| self.resolve_target_op(t)),
            Self::Fn(_) => None,
        }
    }

    fn resolve_builtin_set_op(self, bs: BuiltinSet) -> Option<OpId> {
        match self {
            Self::Ctx(c) => c
                .resolve_builtin_set(bs)
                .and_then(|t| self.resolve_target_op(t)),
            Self::Fn(_) => None,
        }
    }
}

fn unwrap_zero_ary_op(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    depth: usize,
) -> HirExpr {
    if depth > 64 {
        return expr.clone();
    }
    if let HirExpr::OpCall { op, args, .. } = expr
        && args.len() == lctx.override_skip_args(*op)
    {
        let resolved = lctx.resolve_op(*op);
        if !lctx.is_overridden_to_const_or_builtin(resolved) {
            if resolved == *op
                && spec.op(resolved).is_inst_wrapper
                && lctx.bypass_wrapper_override(resolved)
                && let inner_op = unwrap_inst_wrapper_target(spec, resolved)
                && inner_op != resolved
                && let OpBody::Expr(inner_body) = &spec.op(inner_op).body
            {
                return unwrap_zero_ary_op(spec, lctx, inner_body, depth + 1);
            }
            if let OpBody::Expr(inner) = &spec.op(resolved).body {
                return unwrap_zero_ary_op(spec, lctx, inner, depth + 1);
            }
        }
    }
    expr.clone()
}

/// Returns the transitive semantic level of `expr` inside `spec`, resolving `.cfg` overrides.
#[must_use]
pub fn expr_level(
    spec: &CompiledSpec,
    resolve_op: &dyn Fn(OpId) -> OpId,
    expr: &HirExpr,
) -> OpLevel {
    let mut visiting = vec![false; spec.ops.len()];
    let mut memo = vec![None; spec.ops.len()];
    expr_level_rec(
        spec,
        LevelCtx::Fn(resolve_op),
        expr,
        false,
        &mut visiting,
        &mut memo,
    )
    .0
}

/// Returns the transitive semantic level of `expr` inside `spec`, resolving both
/// operator and built-in `.cfg` overrides via `ctx`.
#[must_use]
pub fn expr_level_with_ctx(spec: &CompiledSpec, ctx: &dyn EvalContext, expr: &HirExpr) -> OpLevel {
    let mut visiting = vec![false; spec.ops.len()];
    let mut memo = vec![None; spec.ops.len()];
    expr_level_rec(
        spec,
        LevelCtx::Ctx(ctx),
        expr,
        false,
        &mut visiting,
        &mut memo,
    )
    .0
}

enum LevelTask<'a> {
    Eval {
        expr: &'a HirExpr,
        bypass_builtins: bool,
        locals: std::rc::Rc<[(LocalId, OpLevel)]>,
    },
    EnterOp {
        target: OpId,
    },
    ExitOp {
        tidx: usize,
        cache_memo: bool,
    },
    CallWithArgs {
        tidx: usize,
        n_args: usize,
    },
    Combine {
        count: usize,
        base_lvl: OpLevel,
        base_cyc: bool,
    },
}

fn expr_level_rec(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    bypass_builtins: bool,
    visiting: &mut [bool],
    memo: &mut [Option<OpLevel>],
) -> (OpLevel, bool) {
    let empty_locals: std::rc::Rc<[(LocalId, OpLevel)]> = std::rc::Rc::from([]);
    run_level_worklist(
        spec,
        lctx,
        LevelTask::Eval {
            expr,
            bypass_builtins,
            locals: empty_locals,
        },
        visiting,
        memo,
    )
}

#[allow(clippy::too_many_lines)]
fn run_level_worklist<'a>(
    spec: &'a CompiledSpec,
    lctx: LevelCtx<'_>,
    initial: LevelTask<'a>,
    visiting: &mut [bool],
    memo: &mut [Option<OpLevel>],
) -> (OpLevel, bool) {
    let empty_locals: std::rc::Rc<[(LocalId, OpLevel)]> = std::rc::Rc::from([]);
    let mut work: Vec<LevelTask<'a>> = vec![initial];
    let mut val_stack: Vec<(OpLevel, bool)> = Vec::new();

    while let Some(task) = work.pop() {
        match task {
            LevelTask::Combine {
                count,
                base_lvl,
                base_cyc,
            } => {
                let mut best = base_lvl;
                let mut cyc = base_cyc;
                let start = val_stack.len() - count;
                for (lvl, c) in val_stack.drain(start..) {
                    best = best.max(lvl);
                    cyc |= c;
                }
                val_stack.push((best, cyc));
            }
            LevelTask::ExitOp { tidx, cache_memo } => {
                visiting[tidx] = false;
                let (lvl, cyc) = *val_stack.last().expect("ExitOp expects result");
                if cache_memo && !cyc {
                    memo[tidx] = Some(lvl);
                }
            }
            LevelTask::EnterOp { target } => {
                if lctx.is_overridden_to_const_or_builtin(target) {
                    val_stack.push((OpLevel::Constant, false));
                    continue;
                }
                let tidx = usize::from(target.0);
                if tidx >= visiting.len() {
                    val_stack.push((spec.op(target).level, false));
                    continue;
                }
                if spec.ops[tidx].is_inst_wrapper && lctx.bypass_wrapper_override(target) {
                    let inner_op = unwrap_inst_wrapper_target(spec, target);
                    let iidx = usize::from(inner_op.0);
                    if inner_op != target && iidx < visiting.len() {
                        match &spec.ops[iidx].body {
                            OpBody::Constant(_) | OpBody::Extern(_) => {
                                val_stack.push((OpLevel::Constant, false));
                            }
                            OpBody::Expr(body) => {
                                if visiting[iidx] {
                                    val_stack.push((OpLevel::Constant, true));
                                } else {
                                    visiting[iidx] = true;
                                    work.push(LevelTask::ExitOp {
                                        tidx: iidx,
                                        cache_memo: false,
                                    });
                                    work.push(LevelTask::Eval {
                                        expr: body,
                                        bypass_builtins: spec.ops[iidx].std_inst_isolated,
                                        locals: std::rc::Rc::clone(&empty_locals),
                                    });
                                }
                            }
                        }
                        continue;
                    }
                }
                match &spec.ops[tidx].body {
                    OpBody::Constant(_) | OpBody::Extern(_) => {
                        val_stack.push((OpLevel::Constant, false));
                    }
                    OpBody::Expr(body) => {
                        if let Some(cached) = memo[tidx] {
                            val_stack.push((cached, false));
                        } else if visiting[tidx] {
                            val_stack.push((OpLevel::Constant, true));
                        } else {
                            visiting[tidx] = true;
                            work.push(LevelTask::ExitOp {
                                tidx,
                                cache_memo: true,
                            });
                            work.push(LevelTask::Eval {
                                expr: body,
                                bypass_builtins: spec.ops[tidx].std_inst_isolated,
                                locals: std::rc::Rc::clone(&empty_locals),
                            });
                        }
                    }
                }
            }
            LevelTask::CallWithArgs { tidx, n_args } => {
                let start = val_stack.len() - n_args;
                let OpBody::Expr(body) = &spec.ops[tidx].body else {
                    unreachable!("CallWithArgs only scheduled for OpBody::Expr");
                };
                let mut child_locals_vec = Vec::with_capacity(n_args);
                let mut unused_max = OpLevel::Constant;
                let mut acyc = false;
                for (param, (alvl, c)) in spec.ops[tidx].params.iter().zip(val_stack.drain(start..))
                {
                    acyc |= c;
                    if body.uses_local(param.local) {
                        child_locals_vec.push((param.local, alvl));
                    } else {
                        unused_max = unused_max.max(alvl);
                    }
                }
                if visiting[tidx] {
                    val_stack.push((unused_max, true));
                } else {
                    visiting[tidx] = true;
                    work.push(LevelTask::Combine {
                        count: 1,
                        base_lvl: unused_max,
                        base_cyc: acyc,
                    });
                    work.push(LevelTask::ExitOp {
                        tidx,
                        cache_memo: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins: spec.ops[tidx].std_inst_isolated,
                        locals: std::rc::Rc::from(child_locals_vec),
                    });
                }
            }
            LevelTask::Eval {
                expr,
                bypass_builtins,
                locals,
            } => match expr {
                HirExpr::Bool(_)
                | HirExpr::Int(_)
                | HirExpr::Real(_, _)
                | HirExpr::Str(_)
                | HirExpr::Unbounded(_) => val_stack.push((OpLevel::Constant, false)),
                HirExpr::LocalVar { local, .. } => {
                    let lvl = locals
                        .iter()
                        .rev()
                        .find(|(l, _)| *l == *local)
                        .map_or(OpLevel::Constant, |(_, lvl)| *lvl);
                    val_stack.push((lvl, false));
                }
                HirExpr::BuiltinSet(bs) => {
                    if !bypass_builtins && let Some(target) = lctx.resolve_builtin_set_op(*bs) {
                        work.push(LevelTask::EnterOp { target });
                    } else {
                        val_stack.push((OpLevel::Constant, false));
                    }
                }
                HirExpr::Const { op, .. } | HirExpr::OpRef { op, .. } => {
                    let target = lctx.resolve_op(*op);
                    work.push(LevelTask::EnterOp { target });
                }
                HirExpr::StateVar { .. } | HirExpr::Enabled(_, _) => {
                    val_stack.push((OpLevel::State, false));
                }
                HirExpr::Prime(_, _)
                | HirExpr::Unchanged(_, _)
                | HirExpr::ActionCompose(_, _, _) => val_stack.push((OpLevel::Action, false)),
                HirExpr::Always(_, _)
                | HirExpr::Eventually(_, _)
                | HirExpr::LeadsTo(_, _, _)
                | HirExpr::WhilePlus(_, _, _)
                | HirExpr::TempForall { .. }
                | HirExpr::TempExists { .. }
                | HirExpr::BoxAction { .. }
                | HirExpr::AngleAction { .. }
                | HirExpr::WeakFairness { .. }
                | HirExpr::StrongFairness { .. } => val_stack.push((OpLevel::Temporal, false)),
                HirExpr::OpCall { op, args, .. } => {
                    let target = lctx.resolve_op(*op);
                    if args.is_empty() {
                        work.push(LevelTask::EnterOp { target });
                        continue;
                    }
                    let skip = match lctx {
                        LevelCtx::Ctx(c) => c.override_skip_args(*op),
                        LevelCtx::Fn(_) => 0,
                    };
                    let eff_target = if target == *op
                        && spec.op(target).is_inst_wrapper
                        && lctx.bypass_wrapper_override(target)
                    {
                        unwrap_inst_wrapper_target(spec, target)
                    } else {
                        target
                    };
                    let tidx = usize::from(eff_target.0);
                    if !lctx.is_overridden_to_const_or_builtin(eff_target)
                        && skip == 0
                        && tidx < visiting.len()
                        && !visiting[tidx]
                        && matches!(&spec.ops[tidx].body, OpBody::Expr(_))
                        && spec.ops[tidx].params.len() == args.len()
                    {
                        work.push(LevelTask::CallWithArgs {
                            tidx,
                            n_args: args.len(),
                        });
                        for arg in args.iter().rev() {
                            work.push(LevelTask::Eval {
                                expr: arg,
                                bypass_builtins,
                                locals: std::rc::Rc::clone(&locals),
                            });
                        }
                    } else {
                        work.push(LevelTask::Combine {
                            count: 1 + args.len(),
                            base_lvl: OpLevel::Constant,
                            base_cyc: false,
                        });
                        for arg in args.iter().rev() {
                            work.push(LevelTask::Eval {
                                expr: arg,
                                bypass_builtins,
                                locals: std::rc::Rc::clone(&locals),
                            });
                        }
                        work.push(LevelTask::EnterOp { target });
                    }
                }
                HirExpr::Builtin { op, args, .. } => {
                    let builtin_base = match op {
                        BuiltinOp::RTBound | BuiltinOp::RTnow => OpLevel::Temporal,
                        _ => OpLevel::Constant,
                    };
                    let override_op = if bypass_builtins {
                        None
                    } else {
                        lctx.resolve_builtin_op(*op)
                    };
                    work.push(LevelTask::Combine {
                        count: args.len() + usize::from(override_op.is_some()),
                        base_lvl: builtin_base,
                        base_cyc: false,
                    });
                    for arg in args.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: arg,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    if let Some(target) = override_op {
                        work.push(LevelTask::EnterOp { target });
                    }
                }
                HirExpr::LocalCall { local, args, .. } => {
                    let local_lvl = locals
                        .iter()
                        .rev()
                        .find(|(l, _)| *l == *local)
                        .map_or(OpLevel::Constant, |(_, lvl)| *lvl);
                    work.push(LevelTask::Combine {
                        count: args.len(),
                        base_lvl: local_lvl,
                        base_cyc: false,
                    });
                    for arg in args.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: arg,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                }
                HirExpr::And(args, _)
                | HirExpr::Or(args, _)
                | HirExpr::SetEnum(args, _)
                | HirExpr::Cross(args, _)
                | HirExpr::Tuple(args, _) => {
                    work.push(LevelTask::Combine {
                        count: args.len(),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for arg in args.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: arg,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                }
                HirExpr::UnaryOp { op, expr: body, .. } => {
                    let override_op = if bypass_builtins {
                        None
                    } else {
                        lctx.resolve_unary_op(*op)
                    };
                    work.push(LevelTask::Combine {
                        count: 1 + usize::from(override_op.is_some()),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins,
                        locals,
                    });
                    if let Some(target) = override_op {
                        work.push(LevelTask::EnterOp { target });
                    }
                }
                HirExpr::Lambda { body, .. }
                | HirExpr::EnabledScope { body, .. }
                | HirExpr::EnabledVar { unprimed: body, .. }
                | HirExpr::Not(body, _)
                | HirExpr::Subset(body, _)
                | HirExpr::BigUnion(body, _)
                | HirExpr::Domain(body, _)
                | HirExpr::FieldAccess { record: body, .. } => {
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::BinOp {
                    op, lhs: a, rhs: b, ..
                } => {
                    let override_op = if bypass_builtins {
                        None
                    } else {
                        lctx.resolve_binop_op(*op)
                    };
                    work.push(LevelTask::Combine {
                        count: 2 + usize::from(override_op.is_some()),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: b,
                        bypass_builtins,
                        locals: std::rc::Rc::clone(&locals),
                    });
                    work.push(LevelTask::Eval {
                        expr: a,
                        bypass_builtins,
                        locals,
                    });
                    if let Some(target) = override_op {
                        work.push(LevelTask::EnterOp { target });
                    }
                }
                HirExpr::Implies(a, b, _)
                | HirExpr::Iff(a, b, _)
                | HirExpr::FuncSet {
                    domain: a,
                    codomain: b,
                    ..
                } => {
                    work.push(LevelTask::Combine {
                        count: 2,
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: b,
                        bypass_builtins,
                        locals: std::rc::Rc::clone(&locals),
                    });
                    work.push(LevelTask::Eval {
                        expr: a,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::If {
                    cond,
                    then_br,
                    else_br,
                    ..
                } => {
                    work.push(LevelTask::Combine {
                        count: 3,
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: else_br,
                        bypass_builtins,
                        locals: std::rc::Rc::clone(&locals),
                    });
                    work.push(LevelTask::Eval {
                        expr: then_br,
                        bypass_builtins,
                        locals: std::rc::Rc::clone(&locals),
                    });
                    work.push(LevelTask::Eval {
                        expr: cond,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::Case { arms, other, .. } => {
                    let count = arms.len() * 2 + usize::from(other.is_some());
                    work.push(LevelTask::Combine {
                        count,
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    if let Some(o) = other {
                        work.push(LevelTask::Eval {
                            expr: o,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    for (c, b) in arms.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: b,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                        work.push(LevelTask::Eval {
                            expr: c,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                }
                HirExpr::Let { defs, body, .. } => {
                    work.push(LevelTask::Combine {
                        count: 1 + defs.len(),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for d in defs.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: &d.body,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::Forall { binders, body, .. }
                | HirExpr::Exists { binders, body, .. }
                | HirExpr::SetMap {
                    binders,
                    expr: body,
                    ..
                }
                | HirExpr::FuncCtor { binders, body, .. }
                | HirExpr::RecFunc { binders, body, .. } => {
                    work.push(LevelTask::Combine {
                        count: 1 + binders.len(),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for b in binders.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: &b.set,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::Choose { binder, body, .. }
                | HirExpr::SetFilter {
                    binder, pred: body, ..
                } => {
                    work.push(LevelTask::Combine {
                        count: 2,
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    work.push(LevelTask::Eval {
                        expr: body,
                        bypass_builtins,
                        locals: std::rc::Rc::clone(&locals),
                    });
                    work.push(LevelTask::Eval {
                        expr: &binder.set,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::FuncApp { func, args, .. } => {
                    work.push(LevelTask::Combine {
                        count: 1 + args.len(),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for arg in args.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: arg,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    work.push(LevelTask::Eval {
                        expr: func,
                        bypass_builtins,
                        locals,
                    });
                }
                HirExpr::RecordCtor(fields, _) | HirExpr::RecordSet(fields, _) => {
                    work.push(LevelTask::Combine {
                        count: fields.len(),
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for (_, e) in fields.iter().rev() {
                        work.push(LevelTask::Eval {
                            expr: e,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                }
                HirExpr::Except { base, updates, .. } => {
                    let mut count = 1 + updates.len();
                    for u in updates {
                        for step in &u.path {
                            if let ExceptStep::Index(es) = step {
                                count += es.len();
                            }
                        }
                    }
                    work.push(LevelTask::Combine {
                        count,
                        base_lvl: OpLevel::Constant,
                        base_cyc: false,
                    });
                    for u in updates.iter().rev() {
                        for step in u.path.iter().rev() {
                            if let ExceptStep::Index(es) = step {
                                for e in es.iter().rev() {
                                    work.push(LevelTask::Eval {
                                        expr: e,
                                        bypass_builtins,
                                        locals: std::rc::Rc::clone(&locals),
                                    });
                                }
                            }
                        }
                        work.push(LevelTask::Eval {
                            expr: &u.value,
                            bypass_builtins,
                            locals: std::rc::Rc::clone(&locals),
                        });
                    }
                    work.push(LevelTask::Eval {
                        expr: base,
                        bypass_builtins,
                        locals,
                    });
                }
            },
        }
    }

    val_stack
        .pop()
        .expect("run_level_worklist must produce final level")
}

const fn builtin_uses_tlc_register_or_io(op: BuiltinOp) -> bool {
    matches!(
        op,
        BuiltinOp::TLCGet
            | BuiltinOp::TLCSet
            | BuiltinOp::JavaTime
            | BuiltinOp::RandomElement
            | BuiltinOp::RandomSubset
            | BuiltinOp::RandomSetOfSubsets
            | BuiltinOp::TestRandomSetOfSubsets
            | BuiltinOp::ToolboxTEPosition
            | BuiltinOp::AssertEq
            | BuiltinOp::AssertError
            | BuiltinOp::TLCModelValue
            | BuiltinOp::TLCGetOrDefault
            | BuiltinOp::Trace
            | BuiltinOp::CounterExample
            | BuiltinOp::PickSuccessor
            | BuiltinOp::TLCCache
            | BuiltinOp::JsonSerialize
            | BuiltinOp::JsonDeserialize
            | BuiltinOp::NdJsonSerialize
            | BuiltinOp::NdJsonDeserialize
            | BuiltinOp::CBORSerialize
            | BuiltinOp::CBORDeserialize
            | BuiltinOp::IOSerialize
            | BuiltinOp::IODeserialize
            | BuiltinOp::Serialize
            | BuiltinOp::Deserialize
            | BuiltinOp::IOExec
            | BuiltinOp::IOEnvExec
            | BuiltinOp::IOExecTemplate
            | BuiltinOp::IOEnvExecTemplate
            | BuiltinOp::IOEnv
            | BuiltinOp::CSVWrite
            | BuiltinOp::CSVWriteRecord
            | BuiltinOp::CSVRead
            | BuiltinOp::CSVRecords
    )
}

enum TlcRegTask<'a> {
    Expr(&'a HirExpr, bool),
    Op(OpId),
    ExitOp(usize, bool),
}

#[allow(clippy::too_many_lines)]
fn expr_uses_tlc_register(spec: &CompiledSpec, lctx: LevelCtx<'_>, expr: &HirExpr) -> bool {
    let mut visiting = vec![false; spec.ops.len()];
    let mut memo: Vec<Option<bool>> = vec![None; spec.ops.len()];
    let mut work = vec![TlcRegTask::Expr(expr, false)];

    let mut children: Vec<&HirExpr> = Vec::new();
    while let Some(task) = work.pop() {
        match task {
            TlcRegTask::ExitOp(tidx, cache_memo) => {
                visiting[tidx] = false;
                if cache_memo {
                    memo[tidx] = Some(false);
                }
            }
            TlcRegTask::Op(target) => {
                if lctx.const_op_override_present(target) {
                    continue;
                }
                if let Some(CfgBuiltinOp::Builtin(op)) = lctx.resolve_op_builtin(target) {
                    if builtin_uses_tlc_register_or_io(op) {
                        return true;
                    }
                    continue;
                }
                let tidx = usize::from(target.0);
                if tidx >= visiting.len() {
                    continue;
                }
                if spec.ops[tidx].is_inst_wrapper && lctx.bypass_wrapper_override(target) {
                    let inner_op = unwrap_inst_wrapper_target(spec, target);
                    let iidx = usize::from(inner_op.0);
                    if inner_op != target && iidx < visiting.len() {
                        if let OpBody::Expr(body) = &spec.ops[iidx].body
                            && !visiting[iidx]
                        {
                            visiting[iidx] = true;
                            work.push(TlcRegTask::ExitOp(iidx, false));
                            work.push(TlcRegTask::Expr(body, spec.ops[iidx].std_inst_isolated));
                        }
                        continue;
                    }
                }
                if let Some(cached) = memo[tidx] {
                    if cached {
                        return true;
                    }
                    continue;
                }
                if visiting[tidx] {
                    continue;
                }
                if let OpBody::Expr(body) = &spec.ops[tidx].body {
                    visiting[tidx] = true;
                    work.push(TlcRegTask::ExitOp(tidx, true));
                    work.push(TlcRegTask::Expr(body, spec.ops[tidx].std_inst_isolated));
                } else {
                    memo[tidx] = Some(false);
                }
            }
            TlcRegTask::Expr(e, bypass_builtins) => {
                match e {
                    HirExpr::Builtin { op, .. } => {
                        if !bypass_builtins
                            && let LevelCtx::Ctx(c) = lctx
                            && let Some(target) = c.resolve_builtin(*op)
                        {
                            match target {
                                CfgBuiltinTarget::Op(id) => {
                                    work.push(TlcRegTask::Op(lctx.resolve_op(id)));
                                }
                                CfgBuiltinTarget::Builtin(CfgBuiltinOp::Builtin(b)) => {
                                    if builtin_uses_tlc_register_or_io(b) {
                                        return true;
                                    }
                                }
                                CfgBuiltinTarget::Builtin(_) => {}
                            }
                        } else if builtin_uses_tlc_register_or_io(*op) {
                            return true;
                        }
                    }
                    HirExpr::BinOp { op, .. } if !bypass_builtins => {
                        if let LevelCtx::Ctx(c) = lctx
                            && let Some(target) = c.resolve_binop(*op)
                        {
                            match target {
                                CfgBuiltinTarget::Op(id) => {
                                    work.push(TlcRegTask::Op(lctx.resolve_op(id)));
                                }
                                CfgBuiltinTarget::Builtin(CfgBuiltinOp::Builtin(b)) => {
                                    if builtin_uses_tlc_register_or_io(b) {
                                        return true;
                                    }
                                }
                                CfgBuiltinTarget::Builtin(_) => {}
                            }
                        }
                    }
                    HirExpr::UnaryOp { op, .. } if !bypass_builtins => {
                        if let LevelCtx::Ctx(c) = lctx
                            && let Some(target) = c.resolve_unary(*op)
                        {
                            match target {
                                CfgBuiltinTarget::Op(id) => {
                                    work.push(TlcRegTask::Op(lctx.resolve_op(id)));
                                }
                                CfgBuiltinTarget::Builtin(CfgBuiltinOp::Builtin(b)) => {
                                    if builtin_uses_tlc_register_or_io(b) {
                                        return true;
                                    }
                                }
                                CfgBuiltinTarget::Builtin(_) => {}
                            }
                        }
                    }
                    HirExpr::BuiltinSet(bs) if !bypass_builtins => {
                        if let LevelCtx::Ctx(c) = lctx
                            && let Some(target) = c.resolve_builtin_set(*bs)
                        {
                            match target {
                                CfgBuiltinTarget::Op(id) => {
                                    work.push(TlcRegTask::Op(lctx.resolve_op(id)));
                                }
                                CfgBuiltinTarget::Builtin(CfgBuiltinOp::Builtin(b)) => {
                                    if builtin_uses_tlc_register_or_io(b) {
                                        return true;
                                    }
                                }
                                CfgBuiltinTarget::Builtin(_) => {}
                            }
                        }
                    }
                    HirExpr::Const { op, .. }
                    | HirExpr::OpRef { op, .. }
                    | HirExpr::OpCall { op, .. } => {
                        work.push(TlcRegTask::Op(lctx.resolve_op(*op)));
                    }
                    _ => {}
                }
                children.clear();
                e.visit_children(&mut |child| children.push(child));
                for child in children.drain(..).rev() {
                    work.push(TlcRegTask::Expr(child, bypass_builtins));
                }
            }
        }
    }
    false
}

fn is_fairness_formula(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    let_defs: &[&[LocalOpDef]],
    depth: usize,
) -> bool {
    if depth > 64 {
        return false;
    }
    match expr {
        HirExpr::EnabledScope { body, .. } => {
            is_fairness_formula(spec, lctx, body, let_defs, depth + 1)
        }
        HirExpr::WeakFairness { .. } | HirExpr::StrongFairness { .. } => true,
        HirExpr::And(items, _) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|it| is_fairness_formula(spec, lctx, it, let_defs, depth + 1))
        }
        HirExpr::Forall { body, .. } => is_fairness_formula(spec, lctx, body, let_defs, depth + 1),
        HirExpr::Let { defs, body, .. } => {
            let mut next_defs = let_defs.to_vec();
            next_defs.push(defs.as_slice());
            is_fairness_formula(spec, lctx, body, &next_defs, depth + 1)
        }
        HirExpr::OpCall { op, .. } => {
            let resolved = lctx.resolve_op(*op);
            if lctx.is_overridden_to_const_or_builtin(resolved) {
                return false;
            }
            if resolved == *op
                && spec.op(resolved).is_inst_wrapper
                && lctx.bypass_wrapper_override(resolved)
            {
                let inner_op = unwrap_inst_wrapper_target(spec, resolved);
                return match &spec.op(inner_op).body {
                    OpBody::Expr(inner) => is_fairness_formula(spec, lctx, inner, &[], depth + 1),
                    _ => false,
                };
            }
            match &spec.op(resolved).body {
                OpBody::Expr(inner) => is_fairness_formula(spec, lctx, inner, &[], depth + 1),
                _ => false,
            }
        }
        HirExpr::LocalVar { local, .. } | HirExpr::LocalCall { local, .. } => {
            for (idx, frame) in let_defs.iter().enumerate().rev() {
                if let Some(def) = frame.iter().find(|d| d.local == *local) {
                    return is_fairness_formula(
                        spec,
                        lctx,
                        &def.body,
                        &let_defs[..=idx],
                        depth + 1,
                    );
                }
            }
            false
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_spec_parts(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    init_parts: &mut Vec<HirExpr>,
    next_box: &mut Option<(HirExpr, HirExpr)>,
    fairness: &mut Vec<(bool, HirExpr, HirExpr)>,
    quantified_fairness: &mut Vec<HirExpr>,
    temporal_assumptions: &mut Vec<HirExpr>,
) -> Result<(), String> {
    let unwrapped = unwrap_zero_ary_op(spec, lctx, expr, 0);
    match &unwrapped {
        HirExpr::And(items, _) => {
            for item in items {
                collect_spec_parts(
                    spec,
                    lctx,
                    item,
                    init_parts,
                    next_box,
                    fairness,
                    quantified_fairness,
                    temporal_assumptions,
                )?;
            }
        }
        HirExpr::BoxAction { action, vars, .. } => {
            if next_box.is_some() {
                return Err("SPECIFICATION contains multiple [][Next]_v actions".to_owned());
            }
            *next_box = Some((*action.clone(), *vars.clone()));
        }
        HirExpr::WeakFairness { vars, action, .. } => {
            fairness.push((false, *vars.clone(), *action.clone()));
        }
        HirExpr::StrongFairness { vars, action, .. } => {
            fairness.push((true, *vars.clone(), *action.clone()));
        }
        HirExpr::Forall { .. }
        | HirExpr::Let { .. }
        | HirExpr::OpCall { .. }
        | HirExpr::EnabledScope { .. }
            if is_fairness_formula(spec, lctx, &unwrapped, &[], 0) =>
        {
            quantified_fairness.push(unwrapped);
        }
        HirExpr::TempExists { .. }
        | HirExpr::TempForall { .. }
        | HirExpr::Builtin {
            op: BuiltinOp::RTBound | BuiltinOp::RTnow,
            ..
        } => {
            // RealTime temporal bounds (RTBound / RTnow) are not state initializers.
        }
        _ => {
            let mut visiting = vec![false; spec.ops.len()];
            let mut memo = vec![None; spec.ops.len()];
            let (lvl, _) = expr_level_rec(spec, lctx, &unwrapped, false, &mut visiting, &mut memo);
            if lvl == OpLevel::Temporal {
                temporal_assumptions.push(unwrapped);
            } else {
                init_parts.push(expr.clone());
            }
        }
    }
    Ok(())
}

/// Decomposes a `SPECIFICATION` formula into `Init`, `Next`, stutter vars, and fairness.
///
/// # Errors
///
/// Returns a descriptive config error string if the formula contains multiple `[][Next]_v` actions.
pub fn classify_spec_formula(
    spec: &CompiledSpec,
    spec_op: OpId,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<SpecDecomposition, String> {
    classify_spec_formula_inner(spec, spec_op, LevelCtx::Fn(resolve_op))
}

/// Decomposes a `SPECIFICATION` formula using full [`EvalContext`] override resolution.
///
/// # Errors
///
/// Returns a descriptive config error string if the formula contains multiple `[][Next]_v` actions.
pub fn classify_spec_formula_with_ctx(
    spec: &CompiledSpec,
    spec_op: OpId,
    ctx: &dyn EvalContext,
) -> Result<SpecDecomposition, String> {
    classify_spec_formula_inner(spec, spec_op, LevelCtx::Ctx(ctx))
}

/// Collects top-level constant-level 0-ary `OpCall` conjuncts of `spec_op`
/// (preserving display name and expression) for runtime evaluation.
#[must_use]
pub fn collect_const_zero_ary_spec_conjuncts(
    spec: &CompiledSpec,
    spec_op: OpId,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Vec<(String, HirExpr)> {
    let mut out = Vec::new();
    let root = HirExpr::OpCall {
        op: spec_op,
        args: Vec::new(),
        span: spec.op(spec_op).span,
    };
    collect_const_zero_ary_spec_conjuncts_rec(
        spec,
        LevelCtx::Fn(resolve_op),
        &root,
        true,
        0,
        &mut out,
    );
    out
}

/// Collects top-level constant-level 0-ary `OpCall` conjuncts of `spec_op`
/// using full [`EvalContext`] override resolution.
#[must_use]
pub fn collect_const_zero_ary_spec_conjuncts_with_ctx(
    spec: &CompiledSpec,
    spec_op: OpId,
    ctx: &dyn EvalContext,
) -> Vec<(String, HirExpr)> {
    let mut out = Vec::new();
    let root = HirExpr::OpCall {
        op: spec_op,
        args: Vec::new(),
        span: spec.op(spec_op).span,
    };
    collect_const_zero_ary_spec_conjuncts_rec(spec, LevelCtx::Ctx(ctx), &root, true, 0, &mut out);
    out
}

fn collect_const_zero_ary_spec_conjuncts_rec(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    is_root_spec: bool,
    depth: usize,
    out: &mut Vec<(String, HirExpr)>,
) {
    if depth > 64 {
        return;
    }
    let candidate = if is_root_spec {
        unwrap_zero_ary_op(spec, lctx, expr, 0)
    } else {
        expr.clone()
    };
    match &candidate {
        HirExpr::And(items, _) => {
            for item in items {
                collect_const_zero_ary_spec_conjuncts_rec(spec, lctx, item, false, depth + 1, out);
            }
        }
        HirExpr::OpCall { op, args, .. } if args.is_empty() && !is_root_spec => {
            let resolved = lctx.resolve_op(*op);
            let eff_lvl = match lctx {
                LevelCtx::Fn(f) => expr_level(spec, f, &candidate).max(spec.op(resolved).level),
                LevelCtx::Ctx(c) => {
                    let mut l = expr_level_with_ctx(spec, c, &candidate);
                    if c.const_op_override(resolved).is_none()
                        && c.resolve_op_builtin(resolved).is_none()
                    {
                        l = l.max(spec.op(resolved).level);
                    }
                    l
                }
            };
            if eff_lvl == OpLevel::Constant && !expr_uses_tlc_register(spec, lctx, &candidate) {
                out.push((spec.op(resolved).name.clone(), candidate));
            }
        }
        _ => {}
    }
}

fn find_trivially_false_spec_conjunct(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    is_root_spec: bool,
    depth: usize,
) -> Option<String> {
    if depth > 64 {
        return None;
    }
    let candidate = if is_root_spec {
        unwrap_zero_ary_op(spec, lctx, expr, 0)
    } else {
        expr.clone()
    };
    match &candidate {
        HirExpr::Bool(false) => Some(if is_root_spec {
            spec.op(match expr {
                HirExpr::OpCall { op, .. } => lctx.resolve_op(*op),
                _ => return Some("FALSE".to_owned()),
            })
            .name
            .clone()
        } else {
            "FALSE".to_owned()
        }),
        HirExpr::And(items, _) => items.iter().find_map(|item| {
            find_trivially_false_spec_conjunct(spec, lctx, item, false, depth + 1)
        }),
        HirExpr::OpCall { op, args, .. } if args.is_empty() && !is_root_spec => {
            let resolved = lctx.resolve_op(*op);
            let unwrapped = unwrap_zero_ary_op(spec, lctx, &candidate, 0);
            if matches!(unwrapped, HirExpr::Bool(false)) {
                Some(spec.op(resolved).name.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn classify_spec_formula_inner(
    spec: &CompiledSpec,
    spec_op: OpId,
    lctx: LevelCtx<'_>,
) -> Result<SpecDecomposition, String> {
    let mut init_parts = Vec::new();
    let mut next_box: Option<(HirExpr, HirExpr)> = None;
    let mut fairness = Vec::new();
    let mut quantified_fairness = Vec::new();
    let mut temporal_assumptions = Vec::new();

    let root = HirExpr::OpCall {
        op: spec_op,
        args: Vec::new(),
        span: spec.op(spec_op).span,
    };
    if let Some(false_name) = find_trivially_false_spec_conjunct(spec, lctx, &root, true, 0) {
        return Err(format!(
            "The spec is trivially false because {false_name} is false."
        ));
    }
    collect_spec_parts(
        spec,
        lctx,
        &root,
        &mut init_parts,
        &mut next_box,
        &mut fairness,
        &mut quantified_fairness,
        &mut temporal_assumptions,
    )?;
    let (has_next, next, vars) = match next_box {
        Some((n, v)) => (true, n, v),
        None => (false, HirExpr::Bool(false), HirExpr::Bool(false)),
    };
    let has_init = !init_parts.is_empty();
    let init = match init_parts.len() {
        0 => HirExpr::Bool(true),
        1 => init_parts.remove(0),
        _ => HirExpr::And(init_parts, spec.op(spec_op).span),
    };
    Ok(SpecDecomposition {
        has_init,
        init,
        has_next,
        next,
        vars,
        fairness,
        quantified_fairness,
        temporal_assumptions,
    })
}

/// Classifies all `.cfg` `INVARIANTS` and `PROPERTIES` into state invariants,
/// box invariants, initial checks, action properties, and liveness formulas.
///
/// # Errors
///
/// Returns an error message if a named invariant or property is missing or has non-zero arity.
pub fn classify_cfg_checks(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    resolve_op: &dyn Fn(OpId) -> OpId,
) -> Result<PropertyChecks, String> {
    classify_cfg_checks_inner(spec, cfg, LevelCtx::Fn(resolve_op))
}

/// Classifies all `.cfg` `INVARIANTS` and `PROPERTIES` using full [`EvalContext`]
/// override resolution (including built-in operator overrides).
///
/// # Errors
///
/// Returns an error message if a named invariant or property is missing or has non-zero arity.
pub fn classify_cfg_checks_with_ctx(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    ctx: &dyn EvalContext,
) -> Result<PropertyChecks, String> {
    classify_cfg_checks_inner(spec, cfg, LevelCtx::Ctx(ctx))
}

#[allow(clippy::too_many_lines)]
fn classify_cfg_checks_inner(
    spec: &CompiledSpec,
    cfg: &CfgFile,
    lctx: LevelCtx<'_>,
) -> Result<PropertyChecks, String> {
    let mut checks = PropertyChecks::default();
    for inv_name in &cfg.invariants {
        let Some(op_def) = spec.find_op(inv_name) else {
            return Err(format!("Invariant {inv_name} not found in specification"));
        };
        if !op_def.params.is_empty() {
            return Err(format!("Invariant {inv_name} must take zero arguments"));
        }
        let op_id = lctx.resolve_op(op_def.id);
        let root = HirExpr::OpCall {
            op: op_id,
            args: Vec::new(),
            span: op_def.span,
        };
        let eff_lvl = match lctx {
            LevelCtx::Fn(f) => expr_level(spec, f, &root).max(spec.op(op_id).level),
            LevelCtx::Ctx(c) => {
                let mut l = expr_level_with_ctx(spec, c, &root);
                if c.const_op_override(op_id).is_none() && c.resolve_op_builtin(op_id).is_none() {
                    l = l.max(spec.op(op_id).level);
                }
                l
            }
        };
        if eff_lvl > OpLevel::State {
            checks.invalid_invariants.push(inv_name.clone());
        } else if eff_lvl == OpLevel::Constant && !expr_uses_tlc_register(spec, lctx, &root) {
            checks.const_invariants.push((inv_name.clone(), op_id));
        } else {
            checks.invariants.push((inv_name.clone(), op_id));
        }
    }

    if let Some(type_name) = &cfg.type_name {
        let Some(op_def) = spec.find_op(type_name) else {
            return Err(format!("TYPE {type_name} not found in specification"));
        };
        if !op_def.params.is_empty() {
            return Err(format!("TYPE {type_name} must take zero arguments"));
        }
        let op_id = lctx.resolve_op(op_def.id);
        let root = HirExpr::OpCall {
            op: op_id,
            args: Vec::new(),
            span: op_def.span,
        };
        let eff_lvl = match lctx {
            LevelCtx::Fn(f) => expr_level(spec, f, &root).max(spec.op(op_id).level),
            LevelCtx::Ctx(c) => {
                let mut l = expr_level_with_ctx(spec, c, &root);
                if c.const_op_override(op_id).is_none() && c.resolve_op_builtin(op_id).is_none() {
                    l = l.max(spec.op(op_id).level);
                }
                l
            }
        };
        if eff_lvl > OpLevel::State {
            checks.invalid_invariants.push(type_name.clone());
        } else if eff_lvl == OpLevel::Constant && !expr_uses_tlc_register(spec, lctx, &root) {
            checks.const_invariants.push((type_name.clone(), op_id));
        } else {
            checks.invariants.push((type_name.clone(), op_id));
        }
    }

    if checks.invalid_invariants.is_empty() {
        for prop_name in &cfg.properties {
            let Some(op_def) = spec.find_op(prop_name) else {
                return Err(format!("Property {prop_name} not found in specification"));
            };
            if !op_def.params.is_empty() {
                return Err(format!("Property {prop_name} must take zero arguments"));
            }
            let op_id = lctx.resolve_op(op_def.id);
            let root = HirExpr::OpCall {
                op: op_id,
                args: Vec::new(),
                span: op_def.span,
            };
            let eff_lvl = match lctx {
                LevelCtx::Fn(f) => expr_level(spec, f, &root).max(spec.op(op_id).level),
                LevelCtx::Ctx(c) => {
                    let mut l = expr_level_with_ctx(spec, c, &root);
                    if c.const_op_override(op_id).is_none() && c.resolve_op_builtin(op_id).is_none()
                    {
                        l = l.max(spec.op(op_id).level);
                    }
                    l
                }
            };
            if eff_lvl == OpLevel::Constant && !expr_uses_tlc_register(spec, lctx, &root) {
                checks.const_properties.push((prop_name.clone(), op_id));
                continue;
            }
            let mut act_cnt = 0usize;
            let mut inv_cnt = 0usize;
            classify_property_expr(
                spec,
                lctx,
                prop_name,
                op_id,
                op_id,
                &mut act_cnt,
                &mut inv_cnt,
                &root,
                true,
                &mut checks,
            )?;
        }
    }

    Ok(checks)
}

fn unwrap_property_expr(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    expr: &HirExpr,
    mut owner_op: OpId,
) -> (HirExpr, OpId, usize) {
    let mut unwrapped = expr.clone();
    let mut depth = 0usize;
    while depth <= 64 {
        if let HirExpr::OpCall { op, args, .. } = &unwrapped
            && args.len() == lctx.override_skip_args(*op)
        {
            let resolved = lctx.resolve_op(*op);
            if !lctx.is_overridden_to_const_or_builtin(resolved) {
                if resolved == *op
                    && spec.op(resolved).is_inst_wrapper
                    && lctx.bypass_wrapper_override(resolved)
                    && let inner_op = unwrap_inst_wrapper_target(spec, resolved)
                    && inner_op != resolved
                    && let OpBody::Expr(inner_body) = &spec.op(inner_op).body
                {
                    owner_op = inner_op;
                    unwrapped = inner_body.clone();
                    depth += 1;
                    continue;
                }
                if let OpBody::Expr(inner) = &spec.op(resolved).body {
                    owner_op = resolved;
                    unwrapped = inner.clone();
                    depth += 1;
                    continue;
                }
            }
        }
        break;
    }
    (unwrapped, owner_op, depth)
}

fn expr_has_temporal_let_inst(spec: &CompiledSpec, expr: &HirExpr) -> bool {
    match expr {
        HirExpr::OpCall { op, args, .. } => {
            let op_def = spec.op(*op);
            if op_def.name.starts_with("$let_inst")
                && (op_def.level == OpLevel::Temporal
                    || spec.op(unwrap_inst_wrapper_target(spec, *op)).level == OpLevel::Temporal)
            {
                return true;
            }
            args.iter().any(|a| expr_has_temporal_let_inst(spec, a))
        }
        HirExpr::OpRef { op, .. } | HirExpr::Const { op, .. } => {
            let op_def = spec.op(*op);
            op_def.name.starts_with("$let_inst")
                && (op_def.level == OpLevel::Temporal
                    || spec.op(unwrap_inst_wrapper_target(spec, *op)).level == OpLevel::Temporal)
        }
        _ => {
            let mut found = false;
            expr.visit_children(&mut |child| {
                if !found && expr_has_temporal_let_inst(spec, child) {
                    found = true;
                }
            });
            found
        }
    }
}

fn expr_is_param_inst_theorem(spec: &CompiledSpec, lctx: LevelCtx<'_>, expr: &HirExpr) -> bool {
    if spec.theorem_ops.is_empty() {
        return false;
    }
    let HirExpr::OpCall { op, .. } = expr else {
        return false;
    };
    let mut cur = lctx.resolve_op(*op);
    for _ in 0..=64 {
        if spec.theorem_ops.contains(&cur) {
            return true;
        }
        if !spec.op(cur).is_inst_wrapper {
            break;
        }
        let next = unwrap_inst_wrapper_target(spec, cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn classify_property_expr(
    spec: &CompiledSpec,
    lctx: LevelCtx<'_>,
    prop_name: &str,
    root_op: OpId,
    owner_op: OpId,
    act_cnt: &mut usize,
    inv_cnt: &mut usize,
    expr: &HirExpr,
    is_top_level: bool,
    checks: &mut PropertyChecks,
) -> Result<(), String> {
    let (unwrapped, owner_op, depth) = unwrap_property_expr(spec, lctx, expr, owner_op);
    let mut local_act = 0usize;
    let mut local_inv = 0usize;
    let (cur_act, cur_inv) = if depth > 0 {
        (&mut local_act, &mut local_inv)
    } else {
        (act_cnt, inv_cnt)
    };

    let eval_lvl = |e: &HirExpr| -> OpLevel {
        match lctx {
            LevelCtx::Fn(f) => expr_level(spec, f, e),
            LevelCtx::Ctx(c) => expr_level_with_ctx(spec, c, e),
        }
    };

    match &unwrapped {
        HirExpr::Always(inner, span) => {
            let sub_idx = u16::try_from(*cur_inv).ok();
            *cur_inv += 1;
            if eval_lvl(inner) <= OpLevel::State || expr_is_param_inst_theorem(spec, lctx, inner) {
                if is_top_level {
                    checks
                        .box_invariants
                        .push((prop_name.to_owned(), *inner.clone(), *span));
                } else {
                    checks.box_invariants.push((
                        span.format_tlc(&spec.module_names),
                        *inner.clone(),
                        *span,
                    ));
                }
                checks
                    .box_invariant_targets
                    .push(sub_idx.map(|idx| (owner_op, idx)));
            } else {
                if !checks.liveness.iter().any(|(_, id)| *id == root_op) {
                    checks.liveness.push((prop_name.to_owned(), root_op));
                }
                checks
                    .liveness_exprs
                    .push((prop_name.to_owned(), unwrapped));
            }
        }
        HirExpr::BoxAction { action, vars, span } => {
            let sub_idx = u16::try_from(*cur_act).ok();
            *cur_act += 1;
            let display_label = if is_top_level {
                prop_name.to_owned()
            } else {
                span.format_tlc(&spec.module_names)
            };
            checks.action_props.push(ActionPropCheck {
                prop_name: prop_name.to_owned(),
                display_label,
                span: Some(*span),
                action: *action.clone(),
                vars: *vars.clone(),
                compiled_target: sub_idx.map(|idx| (owner_op, idx)),
            });
        }
        HirExpr::And(items, _) => {
            for item in items {
                classify_property_expr(
                    spec, lctx, prop_name, root_op, owner_op, cur_act, cur_inv, item, false, checks,
                )?;
            }
        }
        _ => {
            let lvl = eval_lvl(&unwrapped);
            let let_has_temporal_inst = lvl <= OpLevel::State
                && matches!(&unwrapped, HirExpr::Let { .. })
                && expr_has_temporal_let_inst(spec, &unwrapped);
            if (lvl <= OpLevel::State && !let_has_temporal_inst)
                || expr_is_param_inst_theorem(spec, lctx, &unwrapped)
            {
                let sp = unwrapped.span().unwrap_or_else(|| spec.op(root_op).span);
                checks
                    .init_checks
                    .push((prop_name.to_owned(), unwrapped, sp));
            } else if lvl == OpLevel::Action {
                let label = if is_top_level {
                    prop_name.to_owned()
                } else {
                    unwrapped.span().map_or_else(
                        || prop_name.to_owned(),
                        |sp| sp.format_tlc(&spec.module_names),
                    )
                };
                return Err(format!("The property {label} is not correctly defined."));
            } else {
                if !checks.liveness.iter().any(|(_, id)| *id == root_op) {
                    checks.liveness.push((prop_name.to_owned(), root_op));
                }
                checks
                    .liveness_exprs
                    .push((prop_name.to_owned(), unwrapped));
            }
        }
    }
    Ok(())
}

/// Evaluates `[][A]_v` on a `(state, next_state)` transition pair: `A \/ (v' = v)`.
///
/// # Errors
///
/// Returns [`EvalError`] if evaluating `A` or `v` fails.
pub fn eval_box_action_check(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    check: &ActionPropCheck,
    state: &State,
    next_state: &State,
) -> EvalResult<bool> {
    if eval.eval_action_bool(ctx, &check.action, state, next_state)? {
        return Ok(true);
    }
    let next_partial: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
    let v_cur = eval.eval_hir(ctx, &check.vars, &state.0, Some(&next_partial), false)?;
    let v_nxt = eval.eval_hir(ctx, &check.vars, &state.0, Some(&next_partial), true)?;
    v_cur.tla_expr_eq(&v_nxt, check.vars.span().unwrap_or_default())
}

/// Evaluates constant-level `INVARIANTS` and `PROPERTIES` prior to initial-state
/// generation, matching TLC's exit `151` (`The invariant/property of <Name> is equal to FALSE`)
/// and `75` runtime error semantics.
#[must_use]
pub fn eval_constant_checks(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    checks: &PropertyChecks,
    duration_ms: u64,
) -> Option<CheckOutcome> {
    let _scope = TlcScopeGuard::push(TlcScopeState {
        level: 0,
        diameter: 1,
        distinct: 0,
        queue: 0,
        rng_state: None,
    });
    let stats = CheckStats {
        duration_ms,
        ..CheckStats::default()
    };
    if let Some(name) = checks.invalid_invariants.first() {
        return Some(CheckOutcome::Violated(
            Violation::EvalFailure {
                exit_code: 76,
                message: format!(
                    "The invariant {name} is not a state predicate (one with no primes or temporal operators)."
                ),
                trace: Vec::new(),
            },
            stats,
        ));
    }
    let eval_group = |items: &[(String, OpId)], kind: &str| -> Option<CheckOutcome> {
        for (name, op) in items {
            match eval.eval_op(ctx, *op, &[], None, false, &[]) {
                Ok(Value::Bool(true)) => {}
                Ok(Value::Bool(false)) => {
                    return Some(CheckOutcome::ConfigError(format!(
                        "The {kind} of {name} is equal to FALSE"
                    )));
                }
                Ok(_) => {
                    return Some(CheckOutcome::Violated(
                        Violation::EvalFailure {
                            exit_code: 75,
                            message: format!(
                                "TLC expected a boolean value, but did not find one while evaluating {kind} {name}"
                            ),
                            trace: Vec::new(),
                        },
                        stats.clone(),
                    ));
                }
                Err(err) => {
                    if matches!(err.kind, EvalErrorKind::ConfigError { .. }) {
                        return Some(CheckOutcome::ConfigError(err.message()));
                    }
                    let violation = if matches!(err.kind, EvalErrorKind::AssertFailed { .. }) {
                        Violation::AssertFailure {
                            exit_code: 75,
                            message: err.message(),
                            trace: Vec::new(),
                            in_init: true,
                        }
                    } else {
                        Violation::EvalFailure {
                            exit_code: 75,
                            message: err.message(),
                            trace: Vec::new(),
                        }
                    };
                    return Some(CheckOutcome::Violated(violation, stats.clone()));
                }
            }
        }
        None
    };

    eval_group(&checks.const_invariants, "invariant")
        .or_else(|| eval_group(&checks.const_properties, "property"))
}

/// Formats a counterexample trace in TLC's state-by-state output format.
#[must_use]
pub fn format_trace(
    trace: &[TraceState],
    vars: &[crate::hir::VarDecl],
    intern: &InternTable,
) -> String {
    let terse = current_tlc_terse();
    let mut out = String::new();
    for (idx, step) in trace.iter().enumerate() {
        let num = idx + 1;
        let _ = writeln!(out, "State {num}: <{}>", step.action_label);
        if vars.len() == 1 {
            let _ = writeln!(
                out,
                "{} = {}",
                vars[0].name,
                step.state.0[0].format_tla_with_terse(intern, terse)
            );
        } else {
            for (v_idx, var) in vars.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "/\\ {} = {}",
                    var.name,
                    step.state.0[v_idx].format_tla_with_terse(intern, terse)
                );
            }
        }
        out.push('\n');
    }
    out
}

/// Specification evaluator implemented by both the HIR interpreter and the
/// generated native Rust checker per root module graph.
pub trait SpecEvaluator: Send + Sync {
    /// Returns the compiled specification metadata and HIR.
    fn spec(&self) -> &CompiledSpec;

    /// Evaluates operator `op` with `args` against `state` and optional `next_state`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    fn eval_op(
        &self,
        ctx: &dyn EvalContext,
        op: OpId,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
        args: &[Value],
    ) -> EvalResult<Value>;

    /// Evaluates an arbitrary HIR expression with empty local bindings.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluation fails or hits an `Assert`.
    fn eval_hir(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &[Value],
        next_state: Option<&[Option<Value>]>,
        in_prime: bool,
    ) -> EvalResult<Value>;

    /// Evaluates an `ASSUME` at index `idx` in `spec().assumes`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating the assumption fails.
    fn eval_assume(&self, ctx: &dyn EvalContext, idx: usize) -> EvalResult<bool>;

    /// Generates all initial states satisfying the `Init` operator `init_op`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if computing initial states fails.
    fn generate_init(&self, ctx: &dyn EvalContext, init_op: OpId) -> EvalResult<Vec<State>>;

    /// Generates all initial states satisfying an arbitrary `Init` HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `expr` fails or requires an HIR-capable evaluator.
    fn generate_init_expr(&self, ctx: &dyn EvalContext, expr: &HirExpr) -> EvalResult<Vec<State>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_init(ctx, ctx.resolve_op(*op));
        }
        Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: "Evaluator does not support inline Init expressions".to_owned(),
            },
            Span::default(),
        ))
    }

    /// Generates all successor transitions from `state` under `Next` operator `next_op`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if computing successors fails or hits an `Assert`.
    fn generate_next(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
    ) -> EvalResult<Vec<Transition>>;

    /// Generates all successor transitions from `state` for an arbitrary `Next` HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `expr` fails or requires an HIR-capable evaluator.
    fn generate_next_expr(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<Vec<Transition>> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_next(ctx, ctx.resolve_op(*op), state);
        }
        Err(EvalError::new(
            EvalErrorKind::ConfigError {
                message: "Evaluator does not support inline Next expressions".to_owned(),
            },
            Span::default(),
        ))
    }

    /// Streams successor transitions from `state` under `Next` operator `next_op`.
    ///
    /// Stops early if `sink` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if computing successors fails or `sink` errors.
    fn generate_next_with(
        &self,
        ctx: &dyn EvalContext,
        next_op: OpId,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> EvalResult<()> {
        for tr in self.generate_next(ctx, next_op, state)? {
            if !sink(tr)? {
                break;
            }
        }
        Ok(())
    }

    /// Streams successor transitions from `state` for an arbitrary `Next` HIR expression.
    ///
    /// Stops early if `sink` returns `Ok(false)`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `expr` fails or `sink` errors.
    fn generate_next_expr_with(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        sink: &mut dyn FnMut(Transition) -> EvalResult<bool>,
    ) -> EvalResult<()> {
        if let HirExpr::OpCall { op, args, .. } = expr
            && args.is_empty()
        {
            return self.generate_next_with(ctx, ctx.resolve_op(*op), state, sink);
        }
        for tr in self.generate_next_expr(ctx, expr, state)? {
            if !sink(tr)? {
                break;
            }
        }
        Ok(())
    }

    /// Checks `ENABLED action` in `state` for an operator `action_op` or HIR expression.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating `ENABLED` fails.
    fn check_enabled(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
    ) -> EvalResult<bool>;

    /// Evaluates an action expression (such as `[][A]_v` body `A`) on a `(state, next_state)` pair.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError`] if evaluating the action expression fails.
    fn eval_action_bool(
        &self,
        ctx: &dyn EvalContext,
        expr: &HirExpr,
        state: &State,
        next_state: &State,
    ) -> EvalResult<bool>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::{OpDef, VarDecl};
    use crate::intern::{ModuleId, VarId};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn expr_level_resolves_const_opref_overrides_and_cycles() {
        let span = Span::default();
        let spec = CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span,
            }],
            constants: vec![crate::hir::ConstDecl {
                id: ConstId(0),
                op_id: OpId(0),
                name: "C".to_owned(),
                span,
            }],
            declared_atoms: Vec::new(),
            ops: vec![
                OpDef {
                    id: OpId(0),
                    name: "C".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::Constant,
                    span,
                    body: OpBody::Constant(ConstId(0)),
                    overridable: true,
                    inst_extra_params: 0,
                    is_inst_wrapper: false,
                    inst_isolated: false,
                    std_inst_isolated: false,
                    is_plain_literal: false,
                },
                OpDef {
                    id: OpId(1),
                    name: "StateOp".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::State,
                    span,
                    body: OpBody::Expr(HirExpr::StateVar {
                        var: VarId(0),
                        span,
                    }),
                    overridable: false,
                    inst_extra_params: 0,
                    is_inst_wrapper: false,
                    inst_isolated: false,
                    std_inst_isolated: false,
                    is_plain_literal: false,
                },
                OpDef {
                    id: OpId(2),
                    name: "ActionOp".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: false,
                    level: OpLevel::Action,
                    span,
                    body: OpBody::Expr(HirExpr::Prime(
                        Box::new(HirExpr::StateVar {
                            var: VarId(0),
                            span,
                        }),
                        span,
                    )),
                    overridable: false,
                    inst_extra_params: 0,
                    is_inst_wrapper: false,
                    inst_isolated: false,
                    std_inst_isolated: false,
                    is_plain_literal: false,
                },
                OpDef {
                    id: OpId(3),
                    name: "RecState".to_owned(),
                    module: ModuleId(0),
                    params: Vec::new(),
                    is_recursive: true,
                    level: OpLevel::State,
                    span,
                    body: OpBody::Expr(HirExpr::If {
                        cond: Box::new(HirExpr::Const {
                            op: OpId(0),
                            cid: ConstId(0),
                            span,
                        }),
                        then_br: Box::new(HirExpr::OpCall {
                            op: OpId(3),
                            args: Vec::new(),
                            span,
                        }),
                        else_br: Box::new(HirExpr::OpRef { op: OpId(1), span }),
                        span,
                    }),
                    overridable: false,
                    inst_extra_params: 0,
                    is_inst_wrapper: false,
                    inst_isolated: false,
                    std_inst_isolated: false,
                    is_plain_literal: false,
                },
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };

        let no_override = |id: OpId| id;
        let const_expr = HirExpr::Const {
            op: OpId(0),
            cid: ConstId(0),
            span,
        };
        let opref_const = HirExpr::OpRef { op: OpId(0), span };
        let opref_state = HirExpr::OpRef { op: OpId(1), span };
        let opref_action = HirExpr::OpRef { op: OpId(2), span };
        let rec_call = HirExpr::OpCall {
            op: OpId(3),
            args: Vec::new(),
            span,
        };

        // Without override: Const stays Constant while OpRef resolves referenced definition level.
        assert_eq!(
            expr_level(&spec, &no_override, &const_expr),
            OpLevel::Constant
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_const),
            OpLevel::Constant
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_state),
            OpLevel::State
        );
        assert_eq!(
            expr_level(&spec, &no_override, &opref_action),
            OpLevel::Action
        );
        assert_eq!(expr_level(&spec, &no_override, &rec_call), OpLevel::State);

        // With `.cfg` override C <- StateOp: both Const and OpRef inherit StateOp's State level,
        // and overriding C <- ActionOp promotes them to Action (mutating resolve_op breaks this).
        let override_to_state = |id: OpId| if id == OpId(0) { OpId(1) } else { id };
        assert_eq!(
            expr_level(&spec, &override_to_state, &const_expr),
            OpLevel::State
        );
        assert_eq!(
            expr_level(&spec, &override_to_state, &opref_const),
            OpLevel::State
        );

        let override_to_action = |id: OpId| if id == OpId(0) { OpId(2) } else { id };
        assert_eq!(
            expr_level(&spec, &override_to_action, &const_expr),
            OpLevel::Action
        );
        assert_eq!(
            expr_level(&spec, &override_to_action, &rec_call),
            OpLevel::Action
        );
    }

    #[test]
    fn classify_spec_separates_quantified_fairness_from_init() {
        use crate::{BinOp, Binder, BinderPattern, LocalId};
        let span = Span::default();
        let x_var = HirExpr::StateVar {
            var: VarId(0),
            span,
        };
        let state_forall = HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(0)),
                set: Box::new(HirExpr::SetEnum(vec![HirExpr::Int(1)], span)),
                span,
            }],
            body: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(x_var.clone()),
                rhs: Box::new(HirExpr::LocalVar {
                    local: LocalId(0),
                    span,
                }),
                span,
            }),
            span,
        };
        let fair_forall = HirExpr::Forall {
            binders: vec![Binder {
                pattern: BinderPattern::Single(LocalId(1)),
                set: Box::new(HirExpr::SetEnum(
                    vec![HirExpr::Int(1), HirExpr::Int(2)],
                    span,
                )),
                span,
            }],
            body: Box::new(HirExpr::WeakFairness {
                vars: Box::new(x_var.clone()),
                action: Box::new(HirExpr::Prime(Box::new(x_var.clone()), span)),
                span,
            }),
            span,
        };
        let spec_body = HirExpr::And(
            vec![
                state_forall.clone(),
                HirExpr::BoxAction {
                    action: Box::new(HirExpr::Bool(true)),
                    vars: Box::new(x_var),
                    span,
                },
                fair_forall,
            ],
            span,
        );
        let spec = CompiledSpec {
            root_module: "QuantFair".to_owned(),
            module_names: vec!["QuantFair".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: Vec::new(),
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![OpDef {
                id: OpId(0),
                name: "Spec".to_owned(),
                module: ModuleId(0),
                params: Vec::new(),
                is_recursive: false,
                level: OpLevel::Temporal,
                span,
                body: OpBody::Expr(spec_body),
                overridable: false,
                inst_extra_params: 0,
                is_inst_wrapper: false,
                inst_isolated: false,
                std_inst_isolated: false,
                is_plain_literal: false,
            }],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let decomp = classify_spec_formula(&spec, OpId(0), &|id| id).expect("classify Spec");
        assert_eq!(decomp.quantified_fairness.len(), 1);
        assert_eq!(decomp.init, state_forall);
    }

    struct StubEval {
        spec: CompiledSpec,
        act_result: bool,
    }

    impl SpecEvaluator for StubEval {
        fn spec(&self) -> &CompiledSpec {
            &self.spec
        }
        fn eval_op(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
            _: &[Value],
        ) -> EvalResult<Value> {
            Ok(Value::Bool(true))
        }
        fn eval_hir(
            &self,
            _: &dyn EvalContext,
            expr: &HirExpr,
            state: &[Value],
            next_state: Option<&[Option<Value>]>,
            in_prime: bool,
        ) -> EvalResult<Value> {
            let HirExpr::StateVar { var, .. } = expr else {
                return Ok(Value::Int(0));
            };
            let idx = usize::from(var.0);
            if in_prime {
                Ok(next_state.unwrap()[idx].clone().unwrap())
            } else {
                Ok(state[idx].clone())
            }
        }
        fn eval_assume(&self, _: &dyn EvalContext, _: usize) -> EvalResult<bool> {
            Ok(true)
        }
        fn generate_init(&self, _: &dyn EvalContext, _: OpId) -> EvalResult<Vec<State>> {
            Ok(Vec::new())
        }
        fn generate_next(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &State,
        ) -> EvalResult<Vec<Transition>> {
            Ok(Vec::new())
        }
        fn check_enabled(&self, _: &dyn EvalContext, _: &HirExpr, _: &State) -> EvalResult<bool> {
            Ok(false)
        }
        fn eval_action_bool(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &State,
            _: &State,
        ) -> EvalResult<bool> {
            Ok(self.act_result)
        }
    }

    struct StubCtx {
        intern: InternTable,
        cfg: CfgFile,
    }

    impl EvalContext for StubCtx {
        fn intern(&self) -> &InternTable {
            &self.intern
        }
        fn cfg(&self) -> &CfgFile {
            &self.cfg
        }
        fn resolve_op(&self, op: OpId) -> OpId {
            op
        }
        fn const_value(&self, _: ConstId) -> Option<&Value> {
            None
        }
        fn extern_value(&self, _: ExternId) -> Option<&Value> {
            None
        }
        fn cached_const_op(&self, _: OpId) -> Option<&Value> {
            None
        }
        fn symmetry_perms(&self) -> &[Perm] {
            &[]
        }
        fn canonical_fp128(&self, state: &State) -> EvalResult<u128> {
            crate::value::fingerprint128_values(&state.0)
        }
        fn random_element(&self, values: &[Value], _: Span) -> EvalResult<Value> {
            Ok(values[0].clone())
        }
    }

    fn stub_spec_for_checks(sp: Span) -> CompiledSpec {
        use crate::intern::{ModuleId, VarId};

        let x = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let make_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp,
            body: OpBody::Expr(body),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        };
        CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                make_op(0, "ConstFalse", OpLevel::Constant, HirExpr::Bool(false)),
                make_op(
                    1,
                    "BoxState",
                    OpLevel::Temporal,
                    HirExpr::Always(Box::new(x.clone()), sp),
                ),
                make_op(
                    2,
                    "BoxFalse",
                    OpLevel::Temporal,
                    HirExpr::Always(Box::new(HirExpr::Bool(false)), sp),
                ),
                make_op(3, "StateInv", OpLevel::State, x),
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        }
    }

    #[test]
    fn classify_cfg_checks_box_and_const() {
        let sp = Span::default();
        let spec = stub_spec_for_checks(sp);
        let cfg = CfgFile {
            invariants: vec!["ConstFalse".to_owned(), "StateInv".to_owned()],
            properties: vec![
                "ConstFalse".to_owned(),
                "BoxState".to_owned(),
                "BoxFalse".to_owned(),
            ],
            ..CfgFile::default()
        };
        let checks = classify_cfg_checks(&spec, &cfg, &|id| id).unwrap();
        assert_eq!(
            checks.const_invariants,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.invariants, vec![("StateInv".to_owned(), OpId(3))]);
        assert_eq!(
            checks.const_properties,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.box_invariants.len(), 2);
        assert_eq!(checks.box_invariants[0].0, "BoxState");
        assert_eq!(checks.box_invariants[1].0, "BoxFalse");
    }

    #[test]
    fn eval_box_action_check_stuttering() {
        use crate::intern::VarId;

        let sp = Span::default();
        let x = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let spec = stub_spec_for_checks(sp);
        let ctx = StubCtx {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        };
        let eval_false = StubEval {
            spec,
            act_result: false,
        };
        let prop_chk = ActionPropCheck {
            prop_name: "P".to_owned(),
            display_label: "P".to_owned(),
            span: Some(sp),
            action: HirExpr::Bool(false),
            vars: x,
            compiled_target: None,
        };
        let s0 = State(Box::new([Value::Int(1)]));
        let s0_stutter = State(Box::new([Value::Int(1)]));
        let s1 = State(Box::new([Value::Int(2)]));
        // Kills R2-M4: action=false + v' = v (stuttering) must succeed, v' /= v must fail.
        assert!(eval_box_action_check(&eval_false, &ctx, &prop_chk, &s0, &s0_stutter).unwrap());
        assert!(!eval_box_action_check(&eval_false, &ctx, &prop_chk, &s0, &s1).unwrap());
    }

    struct ConstValEval {
        spec: CompiledSpec,
        outcomes: std::collections::BTreeMap<OpId, EvalResult<Value>>,
    }

    impl SpecEvaluator for ConstValEval {
        fn spec(&self) -> &CompiledSpec {
            &self.spec
        }
        fn eval_op(
            &self,
            _: &dyn EvalContext,
            op: OpId,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
            _: &[Value],
        ) -> EvalResult<Value> {
            self.outcomes
                .get(&op)
                .cloned()
                .unwrap_or(Ok(Value::Bool(true)))
        }
        fn eval_hir(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &[Value],
            _: Option<&[Option<Value>]>,
            _: bool,
        ) -> EvalResult<Value> {
            Ok(Value::Bool(true))
        }
        fn eval_assume(&self, _: &dyn EvalContext, _: usize) -> EvalResult<bool> {
            Ok(true)
        }
        fn generate_init(&self, _: &dyn EvalContext, _: OpId) -> EvalResult<Vec<State>> {
            Ok(Vec::new())
        }
        fn generate_next(
            &self,
            _: &dyn EvalContext,
            _: OpId,
            _: &State,
        ) -> EvalResult<Vec<Transition>> {
            Ok(Vec::new())
        }
        fn check_enabled(&self, _: &dyn EvalContext, _: &HirExpr, _: &State) -> EvalResult<bool> {
            Ok(false)
        }
        fn eval_action_bool(
            &self,
            _: &dyn EvalContext,
            _: &HirExpr,
            _: &State,
            _: &State,
        ) -> EvalResult<bool> {
            Ok(true)
        }
    }

    #[test]
    fn round14_eval_constant_checks_errors_and_m21() {
        let sp = Span::default();
        let spec = stub_spec_for_checks(sp);
        let ctx = StubCtx {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        };
        let mut outcomes = std::collections::BTreeMap::new();
        outcomes.insert(OpId(0), Ok(Value::Int(42)));
        outcomes.insert(
            OpId(1),
            Err(EvalError::new(
                EvalErrorKind::AssertFailed {
                    message: "boom".to_owned(),
                },
                sp,
            )),
        );
        outcomes.insert(OpId(2), Ok(Value::Bool(false)));
        let eval = ConstValEval { spec, outcomes };
        let checks = PropertyChecks {
            const_invariants: vec![("BadTypeInv".to_owned(), OpId(0))],
            const_properties: Vec::new(),
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks, 1),
            Some(CheckOutcome::Violated(
                Violation::EvalFailure { exit_code: 75, .. },
                _
            ))
        ));
        let checks_assert = PropertyChecks {
            const_invariants: Vec::new(),
            const_properties: vec![("AssertProp".to_owned(), OpId(1))],
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks_assert, 1),
            Some(CheckOutcome::Violated(
                Violation::AssertFailure {
                    exit_code: 75,
                    in_init: true,
                    ..
                },
                _
            ))
        ));
        let checks_false = PropertyChecks {
            const_invariants: Vec::new(),
            const_properties: vec![("FalseProp".to_owned(), OpId(2))],
            ..PropertyChecks::default()
        };
        assert!(matches!(
            eval_constant_checks(&eval, &ctx, &checks_false, 1),
            Some(CheckOutcome::ConfigError(msg)) if msg.contains("The property of FalseProp is equal to FALSE")
        ));
    }

    #[test]
    fn m1_3_iter2_tlc_register_invariants_and_properties_not_hoisted_as_const() {
        let sp = Span::default();
        let mut spec = stub_spec_for_checks(sp);
        let tlc_get_eq = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Builtin {
                op: BuiltinOp::TLCGet,
                args: vec![HirExpr::Int(1)],
                span: sp,
            }),
            rhs: Box::new(HirExpr::Int(42)),
            span: sp,
        };
        let tlc_set_call = HirExpr::Builtin {
            op: BuiltinOp::TLCSet,
            args: vec![HirExpr::Int(1), HirExpr::Int(42)],
            span: sp,
        };
        spec.ops.push(OpDef {
            id: OpId(4),
            name: "TlcGetInv".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp,
            body: OpBody::Expr(tlc_get_eq),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        spec.ops.push(OpDef {
            id: OpId(5),
            name: "TlcSetProp".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp,
            body: OpBody::Expr(HirExpr::OpCall {
                op: OpId(6),
                args: Vec::new(),
                span: sp,
            }),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        spec.ops.push(OpDef {
            id: OpId(6),
            name: "TlcSetHelper".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Constant,
            span: sp,
            body: OpBody::Expr(tlc_set_call),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        let cfg = CfgFile {
            invariants: vec!["ConstFalse".to_owned(), "TlcGetInv".to_owned()],
            properties: vec!["ConstFalse".to_owned(), "TlcSetProp".to_owned()],
            ..CfgFile::default()
        };
        let checks = classify_cfg_checks(&spec, &cfg, &|id| id).unwrap();
        assert_eq!(
            checks.const_invariants,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.invariants, vec![("TlcGetInv".to_owned(), OpId(4))]);
        assert_eq!(
            checks.const_properties,
            vec![("ConstFalse".to_owned(), OpId(0))]
        );
        assert_eq!(checks.init_checks.len(), 1);
        assert_eq!(checks.init_checks[0].0, "TlcSetProp");
    }

    #[test]
    fn m2_1_iter3_rtnow_level_and_invalid_invariant_check() {
        let sp = Span::default();
        let mut spec = stub_spec_for_checks(sp);
        let rtnow_call = HirExpr::Builtin {
            op: BuiltinOp::RTnow,
            args: vec![HirExpr::Tuple(vec![HirExpr::Int(0)], sp)],
            span: sp,
        };
        assert_eq!(expr_level(&spec, &|id| id, &rtnow_call), OpLevel::Temporal);

        spec.ops.push(OpDef {
            id: OpId(4),
            name: "RtNowInv".to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level: OpLevel::Temporal,
            span: sp,
            body: OpBody::Expr(rtnow_call),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        });
        let cfg = CfgFile {
            invariants: vec!["RtNowInv".to_owned()],
            ..CfgFile::default()
        };
        let checks = classify_cfg_checks(&spec, &cfg, &|id| id).unwrap();
        assert_eq!(checks.invalid_invariants, vec!["RtNowInv".to_owned()]);
        assert_eq!(checks.invariants.as_slice(), []);

        let ctx = StubCtx {
            intern: InternTable::new(),
            cfg: CfgFile::default(),
        };
        let eval = StubEval {
            spec,
            act_result: true,
        };
        let outcome = eval_constant_checks(&eval, &ctx, &checks, 1);
        assert!(matches!(
            outcome,
            Some(CheckOutcome::Violated(
                Violation::EvalFailure { exit_code: 76, ref message, .. },
                _
            )) if message.contains("not a state predicate")
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_2_r3_spec_trivially_false_conjunct_matches_tlc() {
        let sp = Span::default();
        let vx = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let vxp = HirExpr::Prime(Box::new(vx.clone()), sp);
        let init_x0 = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx.clone()),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp,
        };
        let box_next = HirExpr::BoxAction {
            action: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vxp),
                rhs: Box::new(vx.clone()),
                span: sp,
            }),
            vars: Box::new(vx),
            span: sp,
        };
        let mk = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp,
            body: OpBody::Expr(body),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        };
        let spec = CompiledSpec {
            root_module: "SpecFalse".to_owned(),
            module_names: vec!["SpecFalse".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                mk(0, "Init", OpLevel::State, init_x0.clone()),
                mk(1, "HelperFalse", OpLevel::Constant, HirExpr::Bool(false)),
                mk(
                    2,
                    "InitConjFalse",
                    OpLevel::State,
                    HirExpr::And(vec![init_x0.clone(), HirExpr::Bool(false)], sp),
                ),
                mk(
                    3,
                    "SpecLitFalse",
                    OpLevel::Temporal,
                    HirExpr::And(
                        vec![
                            HirExpr::OpCall {
                                op: OpId(0),
                                args: Vec::new(),
                                span: sp,
                            },
                            box_next.clone(),
                            HirExpr::Bool(false),
                        ],
                        sp,
                    ),
                ),
                mk(
                    4,
                    "SpecHelperFalse",
                    OpLevel::Temporal,
                    HirExpr::And(
                        vec![
                            HirExpr::OpCall {
                                op: OpId(0),
                                args: Vec::new(),
                                span: sp,
                            },
                            box_next.clone(),
                            HirExpr::OpCall {
                                op: OpId(1),
                                args: Vec::new(),
                                span: sp,
                            },
                        ],
                        sp,
                    ),
                ),
                mk(
                    5,
                    "SpecInitConjFalse",
                    OpLevel::Temporal,
                    HirExpr::And(
                        vec![
                            HirExpr::OpCall {
                                op: OpId(2),
                                args: Vec::new(),
                                span: sp,
                            },
                            box_next.clone(),
                        ],
                        sp,
                    ),
                ),
                mk(
                    6,
                    "SpecEqFalse",
                    OpLevel::Temporal,
                    HirExpr::And(
                        vec![
                            init_x0,
                            box_next,
                            HirExpr::BinOp {
                                op: BinOp::Eq,
                                lhs: Box::new(HirExpr::Int(1)),
                                rhs: Box::new(HirExpr::Int(2)),
                                span: sp,
                            },
                        ],
                        sp,
                    ),
                ),
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        assert_eq!(
            classify_spec_formula(&spec, OpId(3), &|id| id).unwrap_err(),
            "The spec is trivially false because FALSE is false."
        );
        assert_eq!(
            classify_spec_formula(&spec, OpId(4), &|id| id).unwrap_err(),
            "The spec is trivially false because HelperFalse is false."
        );
        assert!(classify_spec_formula(&spec, OpId(5), &|id| id).is_ok());
        assert!(classify_spec_formula(&spec, OpId(6), &|id| id).is_ok());
    }

    #[test]
    fn m3_2_r4_collect_const_zero_ary_spec_conjuncts() {
        let sp = Span::default();
        let vx = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let vxp = HirExpr::Prime(Box::new(vx.clone()), sp);
        let box_next = HirExpr::BoxAction {
            action: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(vxp),
                rhs: Box::new(vx.clone()),
                span: sp,
            }),
            vars: Box::new(vx.clone()),
            span: sp,
        };
        let init_x0 = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx),
            rhs: Box::new(HirExpr::Int(0)),
            span: sp,
        };
        let eq_1_2 = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(HirExpr::Int(1)),
            rhs: Box::new(HirExpr::Int(2)),
            span: sp,
        };
        let mk_op = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp,
            body: OpBody::Expr(body),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        };
        let call = |id: u16| HirExpr::OpCall {
            op: OpId(id),
            args: Vec::new(),
            span: sp,
        };
        let spec = CompiledSpec {
            root_module: "M".to_owned(),
            module_names: vec!["M".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: Vec::new(),
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
            constants: Vec::new(),
            declared_atoms: Vec::new(),
            ops: vec![
                mk_op(0, "Init", OpLevel::State, init_x0.clone()),
                mk_op(1, "HelperEq", OpLevel::Constant, eq_1_2.clone()),
                mk_op(
                    2,
                    "HelperState",
                    OpLevel::State,
                    HirExpr::And(vec![init_x0, HirExpr::Bool(false)], sp),
                ),
                mk_op(
                    3,
                    "SpecWithHelper",
                    OpLevel::Temporal,
                    HirExpr::And(vec![call(0), box_next.clone(), call(1)], sp),
                ),
                mk_op(
                    4,
                    "SpecInlineAndState",
                    OpLevel::Temporal,
                    HirExpr::And(vec![call(0), box_next, eq_1_2, call(2)], sp),
                ),
            ],
            assumes: Vec::new(),
            extern_modules: Vec::new(),
            theorem_ops: Vec::new(),
            default_init: None,
            default_next: None,
            default_spec: None,
        };
        let found = collect_const_zero_ary_spec_conjuncts(&spec, OpId(3), &|id| id);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, "HelperEq");
        let empty = collect_const_zero_ary_spec_conjuncts(&spec, OpId(4), &|id| id);
        assert!(
            empty.is_empty(),
            "inline/state conjuncts must not be collected: {empty:?}"
        );
    }

    #[test]
    fn f6_iter2_deep_3000_op_chain_level_no_stack_overflow() {
        let sp = Span::default();
        let mk = |id: u16, name: &str, level: OpLevel, body: HirExpr| OpDef {
            id: OpId(id),
            name: name.to_owned(),
            module: ModuleId(0),
            params: Vec::new(),
            is_recursive: false,
            level,
            span: sp,
            body: OpBody::Expr(body),
            overridable: false,
            inst_extra_params: 0,
            is_inst_wrapper: false,
            inst_isolated: false,
            std_inst_isolated: false,
            is_plain_literal: false,
        };
        let mut ops = Vec::with_capacity(3002);
        ops.push(mk(0, "Op0", OpLevel::Constant, HirExpr::Int(1)));
        for i in 1..=3000u16 {
            ops.push(mk(
                i,
                &format!("Op{i}"),
                OpLevel::Constant,
                HirExpr::OpCall {
                    op: OpId(i - 1),
                    args: Vec::new(),
                    span: sp,
                },
            ));
        }
        let vx = HirExpr::StateVar {
            var: VarId(0),
            span: sp,
        };
        let box_next = HirExpr::BoxAction {
            action: Box::new(HirExpr::BinOp {
                op: BinOp::Eq,
                lhs: Box::new(HirExpr::Prime(Box::new(vx.clone()), sp)),
                rhs: Box::new(HirExpr::OpCall {
                    op: OpId(3000),
                    args: Vec::new(),
                    span: sp,
                }),
                span: sp,
            }),
            vars: Box::new(vx.clone()),
            span: sp,
        };
        let init_eq = HirExpr::BinOp {
            op: BinOp::Eq,
            lhs: Box::new(vx),
            rhs: Box::new(HirExpr::OpCall {
                op: OpId(3000),
                args: Vec::new(),
                span: sp,
            }),
            span: sp,
        };
        ops.push(mk(
            3001,
            "Spec",
            OpLevel::Temporal,
            HirExpr::And(vec![init_eq, box_next], sp),
        ));
        let spec = CompiledSpec {
            root_module: "Deep3000".to_owned(),
            module_names: vec!["Deep3000".to_owned()],
            module_std_mods: Vec::new(),
            module_visible_user_mods: Vec::new(),
            strings: vec!["x".to_owned()],
            vars: vec![VarDecl {
                id: VarId(0),
                name: "x".to_owned(),
                span: sp,
            }],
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

        let root_call = HirExpr::OpCall {
            op: OpId(3000),
            args: Vec::new(),
            span: sp,
        };
        assert_eq!(expr_level(&spec, &|id| id, &root_call), OpLevel::Constant);
        assert!(!expr_uses_tlc_register(
            &spec,
            LevelCtx::Fn(&|id| id),
            &root_call
        ));
        assert!(classify_spec_formula(&spec, OpId(3001), &|id| id).is_ok());
    }
}
