//! Semantic analyzer, module loader, and HIR lowerer for TLA+ specifications.

pub mod loader;
pub mod lower;
mod stdlib_modules;
#[cfg(test)]
mod tests;

use std::fmt;
use std::path::{Path, PathBuf};

use eistla_ir::{CompiledSpec, HirExpr, InternTable, Span};
use eistla_syntax::Module;

pub use loader::load_module_asts;
pub use lower::{
    compile_module_graph, load_extern_module_ast, lower_extern_module, lower_extern_module_file,
    lower_extern_module_file_with_modules, parse_extern_module_ast,
};

/// Semantic analysis or module loading error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemaError {
    pub message: String,
    pub span: Option<Span>,
    pub module: Option<String>,
}

impl SemaError {
    /// Creates a [`SemaError`] with optional source location.
    #[must_use]
    pub fn new(message: impl Into<String>, span: Option<Span>, module: Option<String>) -> Self {
        Self {
            message: message.into(),
            span,
            module,
        }
    }
}

impl fmt::Display for SemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SemaError {}

/// Loads `root_module.tla` and all transitive `EXTENDS`/`INSTANCE` dependencies
/// from `root_dir`, returning a lowered [`CompiledSpec`].
///
/// Modules listed in `extern_modules` are treated as runtime-provided external
/// modules (`OpBody::Extern(ExternId)`).
///
/// # Errors
///
/// Returns [`SemaError`] if a module file is missing (using TLC's exact message
/// `"Cannot find source file for module <M> imported in module <Parent>."`),
/// fails to parse, has cyclic dependencies, or fails semantic resolution.
pub fn load_module_graph(
    root_dir: &Path,
    root_module: &str,
    extern_modules: &[&str],
) -> Result<CompiledSpec, SemaError> {
    let graph = load_module_asts(root_dir, root_module, extern_modules)?;
    compile_module_graph(&graph, extern_modules)
}

/// Parses and lowers an external TLA+ module file (such as `TraceData.tla`)
/// into `(name, HirExpr)` definitions against `root_spec` and `intern`.
///
/// # Errors
///
/// Returns [`SemaError`] if the file cannot be read, parsed, or lowered.
pub fn eval_extern_module(
    path: &Path,
    root_spec: &CompiledSpec,
    intern: &InternTable,
) -> Result<Vec<(String, HirExpr)>, SemaError> {
    lower_extern_module_file(path, root_spec, intern)
}

/// Parses and lowers an external TLA+ module file against `root_spec` and `intern`,
/// resolving any transitive user `EXTENDS` modules via `extra_modules` and `work_dir`.
///
/// # Errors
///
/// Returns [`SemaError`] if the file or any transitive dependency cannot be read, parsed, or lowered.
pub fn eval_extern_module_with_modules(
    path: &Path,
    extra_modules: &[PathBuf],
    work_dir: &Path,
    root_spec: &CompiledSpec,
    intern: &InternTable,
) -> Result<Vec<(String, HirExpr)>, SemaError> {
    lower_extern_module_file_with_modules(path, extra_modules, work_dir, root_spec, intern)
}

/// Parses an external `.tla` module file without lowering.
///
/// # Errors
///
/// Returns [`SemaError`] if the file cannot be read or parsed.
pub fn load_extern_ast(path: &Path) -> Result<Module, SemaError> {
    load_extern_module_ast(path)
}
