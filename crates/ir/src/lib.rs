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
    AVal, Bump, BumpCheckpoint, BumpVec, DenseIntFunc, ExceptStepVal, FrozenArena,
    STUTTER_REQ_BOOL, STUTTER_REQ_INT, STUTTER_REQ_STR, ShapeId, ShapeTable,
    collect_atoms_mask_aval, collect_atoms_mask_until, fingerprint128_aval,
    fingerprint128_aval_id_fast, fingerprint128_aval_nosym, fingerprint128_aval_slice,
    fingerprint128_aval_sym_fast, fingerprint128_dense_atom_func_multi_perm,
    fingerprint128_state_from_vars, plain_var_contrib,
};

pub use cfg::{CfgFile, CfgValue, ConstBinding};
pub use eval::{
    ActionPropCheck, CfgBuiltinOp, CfgBuiltinTarget, CheckOutcome, CheckStats, ClusterConfig,
    CoverageEntry, CoverageStats, DumpConfig, EvalContext, EvalError, EvalErrorData, EvalErrorKind,
    EvalResult, PropertyChecks, RunConfig, RunMode, SolverLetSeqsGuard, SpecDecomposition,
    SpecEvaluator, SpecTeConfig, TlcActionInfo, TlcInitStateGuard, TlcInitStateProvider,
    TlcPrintSuppressGuard, TlcRunMeta, TlcRunMetaGuard, TlcScopeGuard, TlcScopeState,
    TlcSolverActionGuard, TlcTraceGuard, TlcTraceProvider, TlcWorkerRegGuard, TraceState,
    Transition, Violation, check_max_set_size, check_max_set_size_tlc, classify_cfg_checks,
    classify_cfg_checks_with_ctx, classify_spec_formula, classify_spec_formula_with_ctx,
    collect_const_zero_ary_spec_conjuncts, collect_const_zero_ary_spec_conjuncts_with_ctx,
    collect_op_box_nodes, current_max_set_size, current_solver_let_seqs,
    current_thread_tlc_exit_epoch, current_tlc_action, current_tlc_behavior_actions,
    current_tlc_fp_index, current_tlc_init_state, current_tlc_level, current_tlc_run_meta,
    current_tlc_scope, current_tlc_terse, current_tlc_trace, eval_box_action_check,
    eval_constant_checks, expr_level, expr_level_with_ctx, format_trace, is_solver_let_seq_active,
    mix_state_rng_seed, next_tlc_scope_rng_u64, record_thread_tlc_exit_call, set_tlc_solver_action,
    splitmix64_next, tlc_worker_reg_get, tlc_worker_reg_set, tlc_worker_regs_drain,
    write_tlc_user_output,
};
pub use hir::{
    AssumeDef, BinOp, Binder, BinderPattern, BuiltinOp, CompiledSpec, ConstDecl, ExceptStep,
    ExceptUpdate, ExternModuleDecl, HirExpr, LocalOpDef, OpBody, OpDef, OpLevel, OpParam, UnaryOp,
    VarDecl, collect_spec_func_ctors, collect_spec_rec_funcs, collect_spec_set_filters,
    expr_contains_temporal, pattern_binds_local, unwrap_inst_wrapper_target,
};
pub use intern::{
    AtomId, ConstId, ExternId, InternTable, InternTableGuard, LocalId, ModuleId, OpId, Span, StrId,
    VarId, with_active_intern,
};
pub use value::{
    BuiltinSet, LazyFunc, LazyFuncEval, LazyFuncEvalWireRepr, LazyFuncWireRepr, LazySet,
    PartialState, Perm, SetPredEval, SetPredWireBinding, SetPredWireCallable, SetPredWireRepr,
    SetPredWireView, State, Value, alpha_normalize_lazy_func_eval_wire_repr,
    alpha_normalize_set_pred_wire_repr, fingerprint128_values, tlc_fp64,
};
