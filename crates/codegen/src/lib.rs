//! TLA+-to-Rust ahead-of-time code generator (`eistla_codegen`).
//!
//! Emits clean, fast-compiling standalone Rust code implementing
//! [`eistla_ir::SpecEvaluator`] for a [`eistla_ir::CompiledSpec`], using:
//! - Pre-seeded `STATIC_STRINGS`, `STATIC_ATOMS`, and `EXTERN_MODULES`.
//! - One Rust helper function per [`eistla_ir::OpDef`] (avoiding monolithic functions).
//! - Single-array-lookup `.cfg` override dispatch (`OP_EVAL_TABLE` / `OP_ACT_TABLE`)
//!   with `ctx.cached_const_op(...)` caching for zero-ary constant operators.
//! - Native trail-based backtracking code for `generate_init`, `generate_next`,
//!   `check_enabled`, and `eval_action_bool`, plus `eistla_runtime::HirEvaluator`
//!   fallback for inline `.cfg` temporal/box sub-expressions.

mod emit;
mod fast_emit;
mod hir_serialize;
mod opt;

#[cfg(test)]
mod tests;

pub use emit::{EmitOptions, emit_rust_spec};
