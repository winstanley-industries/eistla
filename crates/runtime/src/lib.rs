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
pub mod cli;
pub mod eval;
pub mod fast_bfs;
pub mod fast_ctx;
pub mod fpset;
pub mod liveness;
pub mod simulate;
pub mod symmetry;

pub use bfs::{check_constant_checks, run_bfs};
pub use cli::{
    CliArgs, ClusterHook, format_outcome_and_exit_code, parse_cli_args, print_early_error,
    print_eval_error, run_checker, run_checker_fast, run_cli_with, run_cli_with_fast,
};
pub use eval::{HirEvaluator, RuntimeContext};
pub use fast_bfs::run_fast_bfs;
pub use fast_ctx::{
    FastBackedSpecEvaluator, FastEvalCtx, FastSpecEvaluator, FastTransitionSink, Memo0Dep,
    StateCache, StateCacheStorage,
};
pub use fpset::FpSet128;
pub use liveness::{
    StateGraph, check_liveness, check_liveness_exprs_with_quantified,
    check_liveness_with_quantified, check_trace_liveness,
    check_trace_liveness_exprs_with_quantified, check_trace_liveness_with_quantified,
};
pub use simulate::run_simulate;
pub use symmetry::{SymParentCache, SymmetryGroup};

#[cfg(test)]
mod tests;
