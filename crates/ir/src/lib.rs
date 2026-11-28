//! Shared intermediate representation, canonical TLA+ values, 128-bit
//! fingerprinting, configuration types, and evaluation interfaces for the
//! native TLA+-to-Rust engine.

pub mod aval;
pub mod cfg;
pub mod eval;
pub mod hir;
pub mod hir_codec;
pub mod intern;
pub mod value;

pub use aval::{
    AVal, Bump, BumpVec, DenseIntFunc, ExceptStepVal, FrozenArena, ShapeId, ShapeTable,
    collect_atoms_mask_aval, collect_atoms_mask_until, fingerprint128_aval,
    fingerprint128_aval_id_fast, fingerprint128_aval_nosym, fingerprint128_aval_slice,
    fingerprint128_aval_sym_fast, fingerprint128_dense_atom_func_multi_perm,
    fingerprint128_state_from_vars, plain_var_contrib,
};

pub use cfg::{CfgFile, CfgValue, ConstBinding};
pub use eval::{
    ActionPropCheck, CheckOutcome, CheckStats, ClusterConfig, EvalContext, EvalError,
    EvalErrorData, EvalErrorKind, EvalResult, PropertyChecks, RunConfig, RunMode,
    SpecDecomposition, SpecEvaluator, TraceState, Transition, Violation, classify_cfg_checks,
    classify_spec_formula, collect_op_box_nodes, eval_box_action_check, eval_constant_checks,
    expr_level, format_trace,
};
pub use hir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, CompiledSpec, ConstDecl, ExceptStep,
    ExceptUpdate, ExternModuleDecl, HirExpr, LocalOpDef, OpBody, OpDef, OpLevel, OpParam, UnaryOp,
    VarDecl,
};
pub use intern::{
    AtomId, ConstId, ExternId, InternTable, LocalId, ModuleId, OpId, Span, StrId, VarId,
};
pub use value::{BuiltinSet, LazySet, PartialState, Perm, State, Value, fingerprint128_values};
