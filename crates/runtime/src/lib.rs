//! Single-node parallel TLA+ model checker runtime.
//!
//! Provides:
//! - [`fpset::FpSet128`]: lock-free sharded 128-bit fingerprint set.
//! - [`symmetry::SymmetryGroup`]: `SYMMETRY` subgroup closure & fast state canonicalization.
//! - [`eval::RuntimeContext`] and [`eval::HirEvaluator`]: complete `eistla_ir::SpecEvaluator`.
//! - [`bfs`]: level-synchronous parallel BFS model checker.
//! - [`liveness`]: finite-state Tarjan SCC temporal & fairness checker.
//! - [`simulate`]: deterministic random-walk simulator.
//! - [`cli`]: TLC v1.7.4-compatible CLI driver & exit/output formatter.

pub mod bfs;
pub mod checkpoint;
pub mod cli;
pub mod dfid;
pub mod eval;
pub mod fast_bfs;
pub mod fast_ctx;
pub mod fpset;
pub mod liveness;
mod m2_2_1;
mod m2_2_2;
pub mod simulate;
mod spec_te;
pub mod symmetry;

pub use bfs::{
    DumpCollector, ParentEntry, build_coverage_stats, check_constant_checks, check_postcondition,
    eval_action_constraints, eval_all_state_constraints, eval_err_to_violation,
    format_action_label, is_terminal_state, outcome_with_prior, record_violation_dedup, run_bfs,
    truncate_user_file, write_dump_output,
};
pub use checkpoint::{RecoveredCheckpoint, read_checkpoint, write_checkpoint};
pub use cli::{
    CliArgs, ClusterHook, FastClusterHook, TLC_CLI_FLAGS, TlcFlagArity, TlcFlagSpec,
    format_outcome_and_exit_code, is_dump_dot_opt, is_simulate_opt, parse_cli_args,
    print_early_error, print_eval_error, run_checker, run_checker_fast, run_cli_with,
    run_cli_with_fast, tlc_flag_extra_args,
};
pub use eval::{
    HirEvaluator, InitReplayRngGuard, ResolvedSpec, RuntimeContext, SetPredCapture, SetPredThunk,
    build_runtime_lazy_func_from_wire, build_runtime_set_pred_from_wire,
    build_runtime_set_pred_from_wire_with_base, check_assumptions,
    resolve_spec_directives_with_ctx,
};
pub use fast_bfs::run_fast_bfs;
pub use fast_ctx::{
    FastBackedSpecEvaluator, FastEvalCtx, FastEvaluatorBridge, FastSpecEvaluator,
    FastTransitionSink, Memo0Dep, StateCache, StateCacheStorage,
};
pub use fpset::FpSet128;
pub use liveness::{
    StateGraph, check_liveness, check_liveness_exprs_with_assumptions,
    check_liveness_exprs_with_quantified, check_liveness_with_quantified, check_trace_liveness,
    check_trace_liveness_exprs_with_assumptions, check_trace_liveness_exprs_with_quantified,
    check_trace_liveness_with_quantified,
};
pub use simulate::{Xoshiro256StarStar, derive_worker_rngs, run_simulate};
pub use symmetry::{SymParentCache, SymmetryGroup};

#[cfg(test)]
mod tests;
