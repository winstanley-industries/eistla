//! Shared CLI driver for compiled `tla_spec_binary` checkers
//! and the dynamic `eistla` interpreter.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eistla_ir::{
    CfgFile, CompiledSpec, ConstBinding, EvalErrorKind, InternTable, SpecEvaluator, Value,
};
use eistla_runtime::cli::{
    CliArgs, parse_cli_args, print_early_error, run_cli_with, run_cli_with_fast,
};
use eistla_runtime::{
    FastBackedSpecEvaluator, FastEvalCtx, FastSpecEvaluator, HirEvaluator, RuntimeContext,
};
use eistla_sema::eval_extern_module_with_modules;
use eistla_syntax::{extract_embedded_cfg_for, parse_cfg};

/// Entrypoint called by compiled `tla_spec_binary` executables.
///
/// Parses process CLI arguments, loads `.cfg` and any `extern_modules`, runs
/// single-node or distributed model checking/simulation, prints TLC-compatible
/// output, and returns the TLC exit code.
#[must_use]
pub fn run_compiled_main(spec: &Arc<CompiledSpec>, eval: &dyn SpecEvaluator) -> i32 {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    run_with_args(&raw_args, spec, eval)
}

/// Fast AOT entrypoint called by compiled `tla_spec_binary` executables implementing
/// both [`SpecEvaluator`] and [`FastSpecEvaluator`].
#[must_use]
pub fn run_compiled_main_fast(
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
) -> i32 {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    run_with_args_fast(&raw_args, spec, eval, fast)
}

/// Runs the full CLI pipeline for an explicit argument slice.
#[must_use]
pub fn run_with_args(
    raw_args: &[String],
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
) -> i32 {
    run_with_args_inner(raw_args, spec, eval, None)
}

/// Runs the fast AOT CLI pipeline for an explicit argument slice.
#[must_use]
pub fn run_with_args_fast(
    raw_args: &[String],
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
) -> i32 {
    run_with_args_inner(raw_args, spec, eval, Some(fast))
}

fn run_with_args_inner(
    raw_args: &[String],
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: Option<&dyn FastSpecEvaluator>,
) -> i32 {
    let parsed = match parse_cli_args(raw_args) {
        Ok(p) => p,
        Err((code, msg)) => {
            let tool = raw_args.iter().any(|a| a == "-tool");
            return print_early_error(tool, code == 151, &msg);
        }
    };
    run_with_parsed_inner(parsed, spec, eval, fast, &[])
}

/// Runs the full CLI pipeline from already-parsed [`CliArgs`].
#[must_use]
pub fn run_with_parsed(parsed: CliArgs, spec: &Arc<CompiledSpec>, eval: &dyn SpecEvaluator) -> i32 {
    run_with_parsed_inner(parsed, spec, eval, None, &[])
}

/// Runs the full CLI pipeline from already-parsed [`CliArgs`] with explicit `--module` paths
/// for resolving `--extern-module` sources outside the root spec directory.
#[must_use]
pub fn run_with_parsed_with_modules(
    parsed: CliArgs,
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    module_paths: &[PathBuf],
) -> i32 {
    run_with_parsed_inner(parsed, spec, eval, None, module_paths)
}

/// Runs the fast AOT CLI pipeline from already-parsed [`CliArgs`].
#[must_use]
pub fn run_with_parsed_fast(
    parsed: CliArgs,
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
) -> i32 {
    run_with_parsed_inner(parsed, spec, eval, Some(fast), &[])
}

#[allow(clippy::too_many_lines)]
fn run_with_parsed_inner(
    parsed: CliArgs,
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: Option<&dyn FastSpecEvaluator>,
    extra_modules: &[PathBuf],
) -> i32 {
    if parsed.help {
        println!("Usage: {} [TLC_FLAGS] <Module>", spec.root_module);
        return 0;
    }
    let tool = parsed.tool_mode;
    let run_cfg = parsed.into_run_config();
    if run_cfg.root_module != spec.root_module {
        return print_early_error(
            tool,
            true,
            &format!(
                "Compiled checker for module `{}` cannot check `{}`",
                spec.root_module, run_cfg.root_module
            ),
        );
    }
    if let Err(msg) = eistla_runtime::truncate_user_file(&run_cfg) {
        return print_early_error(tool, true, &msg);
    }

    let raw_cfg_src = match fs::read_to_string(&run_cfg.config_path) {
        Ok(s) => s,
        Err(err) => {
            return print_early_error(
                tool,
                true,
                &format!(
                    "Cannot open config file {}: {err}",
                    run_cfg.config_path.display()
                ),
            );
        }
    };
    let extracted_cfg_src;
    let cfg_src: &str = if run_cfg
        .config_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tla"))
    {
        match extract_embedded_cfg_for(&raw_cfg_src, Some(&run_cfg.root_module)) {
            Ok(Some(extracted)) => {
                extracted_cfg_src = extracted;
                &extracted_cfg_src
            }
            Ok(None) => {
                return print_early_error(
                    tool,
                    true,
                    &format!(
                        "No CONFIG section found in {}",
                        run_cfg.config_path.display()
                    ),
                );
            }
            Err(err) => {
                return print_early_error(tool, true, &format!("Config parse error: {err}"));
            }
        }
    } else {
        &raw_cfg_src
    };
    let cfg = match parse_cfg(cfg_src) {
        Ok(c) => c,
        Err(err) => {
            return print_early_error(tool, true, &format!("Config parse error: {err}"));
        }
    };
    let effective_deadlock = run_cfg.check_deadlock && cfg.check_deadlock.unwrap_or(true);
    let _meta_guard = eistla_ir::TlcRunMetaGuard::push(eistla_ir::TlcRunMeta::from_run_config(
        &run_cfg,
        effective_deadlock,
    ));

    let intern = seed_intern_from_spec(spec);
    let env_modules: Vec<PathBuf>;
    let resolved_modules: &[PathBuf] = if extra_modules.is_empty() {
        env_modules = std::env::var_os("EISTLA_MODULE_PATHS")
            .map_or_else(Vec::new, |v| std::env::split_paths(&v).collect());
        &env_modules
    } else {
        extra_modules
    };
    let extern_by_name = match load_extern_modules(
        spec,
        &cfg,
        &run_cfg.work_dir,
        resolved_modules,
        &intern,
        run_cfg.seed,
    ) {
        Ok(map) => map,
        Err(StartupErr::Parse(msg)) => return print_early_error(tool, false, &msg),
        Err(StartupErr::Config(msg)) => return print_early_error(tool, true, &msg),
        Err(StartupErr::Eval(msg)) => return eistla_runtime::print_eval_error(tool, &msg),
    };

    let ctx = match RuntimeContext::with_extern_and_intern(
        Arc::clone(spec),
        cfg,
        intern,
        &extern_by_name,
        run_cfg.seed,
    ) {
        Ok(c) => c,
        Err(err) => {
            if matches!(err.kind, EvalErrorKind::ConfigError { .. }) {
                return print_early_error(tool, true, &err.message());
            }
            return eistla_runtime::print_eval_error(tool, &err.message());
        }
    };

    match fast {
        Some(f) if !ctx.needs_hir_fallback() => {
            if let Ok(fast_ctx) = FastEvalCtx::new(&ctx, f.static_shapes()) {
                let bridged = FastBackedSpecEvaluator::new(Arc::clone(spec), f, fast_ctx);
                run_cli_with_fast(
                    &bridged,
                    f,
                    &ctx,
                    &run_cfg,
                    Some(eistla_cluster::run_cluster),
                    Some(eistla_cluster::run_fast_cluster),
                )
            } else {
                run_cli_with_fast(
                    eval,
                    f,
                    &ctx,
                    &run_cfg,
                    Some(eistla_cluster::run_cluster),
                    Some(eistla_cluster::run_fast_cluster),
                )
            }
        }
        _ => run_cli_with(eval, &ctx, &run_cfg, Some(eistla_cluster::run_cluster)),
    }
}

fn seed_intern_from_spec(spec: &CompiledSpec) -> InternTable {
    let str_refs: Vec<&str> = spec.strings.iter().map(String::as_str).collect();
    let atom_refs: Vec<&str> = spec.declared_atoms.iter().map(String::as_str).collect();
    InternTable::from_seeded(&str_refs, &atom_refs)
}

enum StartupErr {
    Parse(String),
    Config(String),
    Eval(String),
}

fn resolve_extern_module_path(
    module_name: &str,
    work_dir: &Path,
    extra_modules: &[PathBuf],
) -> Option<PathBuf> {
    let target_name = format!("{module_name}.tla");
    for path in extra_modules {
        if path.file_name().and_then(|s| s.to_str()) == Some(target_name.as_str()) && path.exists()
        {
            return Some(path.clone());
        }
    }
    let work_candidate = work_dir.join(&target_name);
    work_candidate.exists().then_some(work_candidate)
}

fn load_extern_modules(
    spec: &Arc<CompiledSpec>,
    cfg: &CfgFile,
    work_dir: &Path,
    extra_modules: &[PathBuf],
    intern: &InternTable,
    seed: u64,
) -> Result<HashMap<String, Value>, StartupErr> {
    let mut extern_by_name: HashMap<String, Value> = HashMap::new();
    if spec.extern_modules.is_empty() {
        return Ok(extern_by_name);
    }

    // Apply scalar/set/model-value CONSTANT `=` assignments before evaluating
    // extern module definitions, deferring `<-` substitutions until externs exist.
    let assign_only: Vec<ConstBinding> = cfg
        .constants
        .iter()
        .filter(|b| {
            matches!(
                b,
                ConstBinding::Assign { .. }
                    | ConstBinding::ParamAssign { .. }
                    | ConstBinding::ModAssign { .. }
            )
        })
        .cloned()
        .collect();
    let assign_cfg = CfgFile {
        constants: assign_only,
        ..CfgFile::default()
    };

    let hir_eval = HirEvaluator::new(Arc::clone(spec));
    for ext in &spec.extern_modules {
        let Some(ext_path) = resolve_extern_module_path(&ext.module_name, work_dir, extra_modules)
        else {
            return Err(StartupErr::Parse(format!(
                "Cannot find source file for module {} imported in module {}.",
                ext.module_name, spec.root_module
            )));
        };

        let defs =
            eval_extern_module_with_modules(&ext_path, extra_modules, work_dir, spec, intern)
                .map_err(|err| StartupErr::Parse(err.to_string()))?;

        let eval_ctx = RuntimeContext::for_extern_pre_eval(
            Arc::clone(spec),
            assign_cfg.clone(),
            intern.clone(),
            &extern_by_name,
            seed,
        )
        .map_err(|err| {
            if matches!(err.kind, EvalErrorKind::ConfigError { .. }) {
                StartupErr::Config(err.message())
            } else {
                StartupErr::Eval(err.message())
            }
        })?;

        for (name, expr) in defs {
            let val = hir_eval
                .eval_const_expr(&eval_ctx, &expr)
                .map_err(|err| StartupErr::Eval(err.message()))?;
            extern_by_name.insert(name, val);
        }
    }

    for ext in &spec.extern_modules {
        for (_, _, sym_name) in &ext.symbols {
            if !extern_by_name.contains_key(sym_name) {
                return Err(StartupErr::Parse(format!(
                    "Unknown identifier '{sym_name}' in module {}",
                    spec.root_module
                )));
            }
        }
    }

    Ok(extern_by_name)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use eistla_ir::{AVal, Bump, EvalResult, OpId, SpecEvaluator, State, StrId, Value};
    use eistla_runtime::cli::parse_cli_args;
    use eistla_runtime::{
        FastEvalCtx, FastSpecEvaluator, FastTransitionSink, HirEvaluator, StateCache,
    };
    use eistla_sema::load_module_graph;

    use super::{run_with_args, run_with_args_fast, run_with_parsed_fast};

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "eistla_cli_test_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn extern_trace_data_substitution_and_assume_succeeds() {
        let dir = temp_test_dir("extern_ok");
        fs::write(
            dir.join("RootTrace.tla"),
            "---- MODULE RootTrace ----\n\
             EXTENDS Integers, Sequences, TLC, TraceData\n\
             CONSTANTS Replicas, Nil\n\
             ASSUME PrintT(TraceSource)\n\
             VARIABLE x\n\
             Init == x = Trace[1].v /\\ Replicas = {\"n1\", \"n2\"} /\\ Nil = \"nil\"\n\
             Next == x' = x + 1 /\\ x < 2\n\
             Invariant == x >= 1 /\\ FaultAt >= 1\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("TraceData.tla"),
            "---- MODULE TraceData ----\n\
             TraceReplicas == {\"n1\", \"n2\"}\n\
             TraceNil == \"nil\"\n\
             TraceSource == \"unit-test-trace\"\n\
             Trace == <<[v |-> 1]>>\n\
             FaultAt == 1\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("trace.cfg"),
            "CONSTANTS\n\
             Replicas <- TraceReplicas\n\
             Nil <- TraceNil\n\
             INIT Init\n\
             NEXT Next\n\
             INVARIANT Invariant\n",
        )
        .unwrap();

        let spec = Arc::new(
            load_module_graph(&dir, "RootTrace", &["TraceData"])
                .expect("load module graph with extern TraceData"),
        );
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let args = vec![
            "-config".to_owned(),
            dir.join("trace.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("RootTrace.tla").to_string_lossy().into_owned(),
        ];
        let code = run_with_args(&args, &spec, &eval);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(code, 0);
    }

    #[test]
    fn missing_extern_module_returns_exit_150() {
        let dir = temp_test_dir("missing_ext");
        fs::write(
            dir.join("RootTrace.tla"),
            "---- MODULE RootTrace ----\n\
             EXTENDS TraceData\n\
             VARIABLE x\n\
             Init == x = TraceVal\n\
             Next == x' = x\n\
             ====\n",
        )
        .unwrap();
        fs::write(dir.join("trace.cfg"), "INIT Init\nNEXT Next\n").unwrap();

        let spec = Arc::new(
            load_module_graph(&dir, "RootTrace", &["TraceData"]).expect("compile with extern"),
        );
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let args = vec![
            "-config".to_owned(),
            dir.join("trace.cfg").to_string_lossy().into_owned(),
            dir.join("RootTrace.tla").to_string_lossy().into_owned(),
        ];
        let code = run_with_args(&args, &spec, &eval);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(code, 150);
    }

    #[test]
    fn bad_config_returns_exit_151() {
        let dir = temp_test_dir("bad_cfg");
        fs::write(
            dir.join("Simple.tla"),
            "---- MODULE Simple ----\n\
             VARIABLE x\n\
             Init == x = 0\n\
             Next == x' = x\n\
             ====\n",
        )
        .unwrap();
        fs::write(dir.join("bad.cfg"), "UNKNOWN_DIRECTIVE Foo\n").unwrap();

        let spec = Arc::new(load_module_graph(&dir, "Simple", &[]).expect("compile simple"));
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let args = vec![
            "-config".to_owned(),
            dir.join("bad.cfg").to_string_lossy().into_owned(),
            dir.join("Simple.tla").to_string_lossy().into_owned(),
        ];
        let code = run_with_args(&args, &spec, &eval);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(code, 151);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn fast_cli_entrypoints_execute_fast_bfs_and_report_pass_and_violation() {
        struct CliFastBridge(HirEvaluator);
        impl FastSpecEvaluator for CliFastBridge {
            fn static_shapes(&self) -> &'static [&'static [StrId]] {
                &[]
            }
            fn memo_counts(&self) -> (usize, usize, usize) {
                let n = self.0.spec().ops.len();
                (n, n, n)
            }
            fn generate_init_fast<'a>(
                &self,
                ctx: &'a FastEvalCtx<'_>,
                bump: &'a Bump,
                init_op: OpId,
                emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
            ) -> EvalResult<()> {
                for st in self.0.generate_init(ctx.runtime(), init_op)? {
                    let mut row = Vec::with_capacity(st.0.len());
                    for v in &st.0 {
                        row.push(AVal::from_value(v, ctx.shapes(), bump)?);
                    }
                    if !emit(&row)? {
                        break;
                    }
                }
                Ok(())
            }
            fn generate_next_fast<'a>(
                &self,
                ctx: &'a FastEvalCtx<'_>,
                bump: &'a Bump,
                _cache: &mut StateCache<'_, 'a>,
                next_op: OpId,
                cur: &[AVal<'a>],
                emit: &mut FastTransitionSink<'a, '_>,
            ) -> EvalResult<()> {
                let cur_state = State(
                    cur.iter()
                        .map(|v| v.to_value(ctx.shapes()))
                        .collect::<Vec<Value>>()
                        .into_boxed_slice(),
                );
                self.0
                    .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                        let mut row = Vec::with_capacity(tr.state.0.len());
                        let mut changed = 0u128;
                        for (idx, val) in tr.state.0.iter().enumerate() {
                            let av = AVal::from_value(val, ctx.shapes(), bump)?;
                            if idx < 128 && !cur[idx].bitwise_eq(av) {
                                changed |= 1u128 << idx;
                            }
                            row.push(av);
                        }
                        emit(&row, changed, tr.action_name.as_deref(), tr.span)
                    })
            }
            fn eval_op_fast<'a>(
                &self,
                ctx: &'a FastEvalCtx<'_>,
                bump: &'a Bump,
                _cache: Option<&mut StateCache<'_, 'a>>,
                op: OpId,
                cur: &[AVal<'a>],
                next: Option<&[AVal<'a>]>,
                in_prime: bool,
                args: &[AVal<'a>],
            ) -> EvalResult<AVal<'a>> {
                let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
                let n: Option<Vec<Option<Value>>> =
                    next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
                let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
                let val = self
                    .0
                    .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
                AVal::from_value(&val, ctx.shapes(), bump)
            }
            fn eval_expr_fast<'a>(
                &self,
                ctx: &'a FastEvalCtx<'_>,
                bump: &'a Bump,
                _cache: Option<&mut StateCache<'_, 'a>>,
                expr: &eistla_ir::HirExpr,
                cur: &[AVal<'a>],
                next: Option<&[AVal<'a>]>,
                in_prime: bool,
            ) -> EvalResult<AVal<'a>> {
                let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
                let n: Option<Vec<Option<Value>>> =
                    next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
                let val = self
                    .0
                    .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
                AVal::from_value(&val, ctx.shapes(), bump)
            }
        }

        let dir = temp_test_dir("fast_cli");
        fs::write(
            dir.join("FastCounter.tla"),
            "---- MODULE FastCounter ----\n\
             EXTENDS Integers\n\
             VARIABLE x\n\
             Init == x = 0\n\
             Next == x < 2 /\\ x' = x + 1\n\
             OkInv == x <= 2\n\
             BadInv == x < 2\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("ok.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT OkInv\n",
        )
        .unwrap();
        fs::write(
            dir.join("bad.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT BadInv\n",
        )
        .unwrap();

        let spec = Arc::new(load_module_graph(&dir, "FastCounter", &[]).expect("compile"));
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let fast = CliFastBridge(HirEvaluator::new(Arc::clone(&spec)));

        let pass_args = vec![
            "-config".to_owned(),
            dir.join("ok.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("FastCounter.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args_fast(&pass_args, &spec, &eval, &fast), 0);

        let fail_args = vec![
            "-config".to_owned(),
            dir.join("bad.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("FastCounter.tla").to_string_lossy().into_owned(),
        ];
        let parsed = parse_cli_args(&fail_args).expect("parse fail args");
        assert_eq!(run_with_parsed_fast(parsed, &spec, &eval, &fast), 12);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extern_module_shares_intern_for_dynamic_strings() {
        let dir = temp_test_dir("extern_dyn_str");
        fs::write(
            dir.join("RootDynStr.tla"),
            "---- MODULE RootDynStr ----\n\
             EXTENDS Integers, Sequences, TLC, TraceData\n\
             ASSUME PrintT(TraceSource)\n\
             VARIABLE x\n\
             Init == x = TraceSource\n\
             Next == UNCHANGED x\n\
             Invariant == x.tag = ToString(40 + 2)\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("TraceData.tla"),
            "---- MODULE TraceData ----\n\
             EXTENDS Sequences, TLC\n\
             TraceSource == [tag |-> ToString(42)]\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("dyn.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Invariant\n",
        )
        .unwrap();

        let spec = Arc::new(
            load_module_graph(&dir, "RootDynStr", &["TraceData"])
                .expect("load module graph with dynamic extern string"),
        );
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let args = vec![
            "-config".to_owned(),
            dir.join("dyn.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("RootDynStr.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&args, &spec, &eval), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    struct PanicSlowBridge(HirEvaluator);
    impl SpecEvaluator for PanicSlowBridge {
        fn spec(&self) -> &eistla_ir::CompiledSpec {
            self.0.spec()
        }
        fn generate_init(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _init_op: OpId,
        ) -> EvalResult<Vec<State>> {
            panic!("slow generate_init invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn generate_next(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _next_op: OpId,
            _state: &State,
        ) -> EvalResult<Vec<eistla_ir::Transition>> {
            panic!("slow generate_next invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn eval_op(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _op: OpId,
            _cur: &[Value],
            _next: Option<&[Option<Value>]>,
            _in_prime: bool,
            _args: &[Value],
        ) -> EvalResult<Value> {
            panic!("slow eval_op invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn eval_hir(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _expr: &eistla_ir::HirExpr,
            _cur: &[Value],
            _next: Option<&[Option<Value>]>,
            _in_prime: bool,
        ) -> EvalResult<Value> {
            panic!("slow eval_hir invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn eval_assume(&self, _ctx: &dyn eistla_ir::EvalContext, _idx: usize) -> EvalResult<bool> {
            panic!("slow eval_assume invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn check_enabled(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _expr: &eistla_ir::HirExpr,
            _state: &State,
        ) -> EvalResult<bool> {
            panic!("slow check_enabled invoked instead of FastBackedSpecEvaluator bridge")
        }
        fn eval_action_bool(
            &self,
            _ctx: &dyn eistla_ir::EvalContext,
            _expr: &eistla_ir::HirExpr,
            _cur: &State,
            _next: &State,
        ) -> EvalResult<bool> {
            panic!("slow eval_action_bool invoked instead of FastBackedSpecEvaluator bridge")
        }
    }

    struct MinimalFastBridge(HirEvaluator);
    impl FastSpecEvaluator for MinimalFastBridge {
        fn static_shapes(&self) -> &'static [&'static [StrId]] {
            &[]
        }
        fn memo_counts(&self) -> (usize, usize, usize) {
            let n = self.0.spec().ops.len();
            (n, n, n)
        }
        fn supports_inline_expr_solvers(&self) -> bool {
            true
        }
        fn eval_assume_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            idx: usize,
        ) -> EvalResult<bool> {
            self.0.eval_assume(ctx.runtime(), idx)
        }
        fn generate_init_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            expr: &eistla_ir::HirExpr,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.0.generate_init_expr(ctx.runtime(), expr)? {
                let row: Vec<AVal<'a>> =
                    st.0.iter()
                        .map(|v| AVal::from_value(v, ctx.shapes(), bump))
                        .collect::<EvalResult<_>>()?;
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            expr: &eistla_ir::HirExpr,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.0
                .generate_next_expr_with(ctx.runtime(), expr, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn check_enabled_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            _bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &eistla_ir::HirExpr,
            cur: &[AVal<'a>],
        ) -> EvalResult<bool> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.0.check_enabled(ctx.runtime(), expr, &cur_state)
        }
        fn generate_init_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            init_op: OpId,
            emit: &mut (dyn FnMut(&[AVal<'a>]) -> EvalResult<bool> + '_),
        ) -> EvalResult<()> {
            for st in self.0.generate_init(ctx.runtime(), init_op)? {
                let row: Vec<AVal<'a>> =
                    st.0.iter()
                        .map(|v| AVal::from_value(v, ctx.shapes(), bump))
                        .collect::<EvalResult<_>>()?;
                if !emit(&row)? {
                    break;
                }
            }
            Ok(())
        }
        fn generate_next_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: &mut StateCache<'_, 'a>,
            next_op: OpId,
            cur: &[AVal<'a>],
            emit: &mut FastTransitionSink<'a, '_>,
        ) -> EvalResult<()> {
            let cur_state = State(
                cur.iter()
                    .map(|v| v.to_value(ctx.shapes()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            );
            self.0
                .generate_next_with(ctx.runtime(), next_op, &cur_state, &mut |tr| {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    emit(&row, changed, tr.action_name.as_deref(), tr.span)
                })
        }
        fn eval_op_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            op: OpId,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
            args: &[AVal<'a>],
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let a: Vec<Value> = args.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let val = self
                .0
                .eval_op(ctx.runtime(), op, &c, n.as_deref(), in_prime, &a)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
        fn eval_expr_fast<'a>(
            &self,
            ctx: &'a FastEvalCtx<'_>,
            bump: &'a Bump,
            _cache: Option<&mut StateCache<'_, 'a>>,
            expr: &eistla_ir::HirExpr,
            cur: &[AVal<'a>],
            next: Option<&[AVal<'a>]>,
            in_prime: bool,
        ) -> EvalResult<AVal<'a>> {
            let c: Vec<Value> = cur.iter().map(|v| v.to_value(ctx.shapes())).collect();
            let n: Option<Vec<Option<Value>>> =
                next.map(|ns| ns.iter().map(|v| Some(v.to_value(ctx.shapes()))).collect());
            let val = self
                .0
                .eval_hir(ctx.runtime(), expr, &c, n.as_deref(), in_prime)?;
            AVal::from_value(&val, ctx.shapes(), bump)
        }
    }

    #[test]
    fn round15_unused_with_extern_missing_symbol_and_fast_bridge_killer() {
        let dir = temp_test_dir("r15_ext_with");
        fs::write(dir.join("Ext.tla"), "---- MODULE Ext ----\nE == 1\n====\n").unwrap();
        fs::write(
            dir.join("Sub.tla"),
            "---- MODULE Sub ----\nCONSTANT c\nOk == TRUE\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("RootBad.tla"),
            "---- MODULE RootBad ----\n\
             EXTENDS Ext\n\
             VARIABLE x\n\
             M == INSTANCE Sub WITH c <- NoSuchOp\n\
             Init == x = E\n\
             Next == x' = x\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            dir.join("RootOk.tla"),
            "---- MODULE RootOk ----\n\
             EXTENDS Ext\n\
             VARIABLE x\n\
             M == INSTANCE Sub WITH c <- E\n\
             Init == x = E\n\
             Next == x' = x\n\
             ====\n",
        )
        .unwrap();
        fs::write(dir.join("run.cfg"), "INIT Init\nNEXT Next\n").unwrap();

        let bad_spec =
            Arc::new(load_module_graph(&dir, "RootBad", &["Ext"]).expect("lower with extern"));
        let bad_eval = HirEvaluator::new(Arc::clone(&bad_spec));
        let bad_args = vec![
            "-config".to_owned(),
            dir.join("run.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("RootBad.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&bad_args, &bad_spec, &bad_eval), 150);

        let ok_spec =
            Arc::new(load_module_graph(&dir, "RootOk", &["Ext"]).expect("lower valid extern"));
        let fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&ok_spec)));
        let slow_panic = PanicSlowBridge(HirEvaluator::new(Arc::clone(&ok_spec)));
        let ok_sim_args = vec![
            "-config".to_owned(),
            dir.join("run.cfg").to_string_lossy().into_owned(),
            "-simulate".to_owned(),
            "num=1".to_owned(),
            "-depth".to_owned(),
            "2".to_owned(),
            dir.join("RootOk.tla").to_string_lossy().into_owned(),
        ];
        // Kills R2 cli/src/lib.rs:154 bypass: `-simulate` invokes `eval.generate_init` /
        // `eval.generate_next`, which panics unless `FastBackedSpecEvaluator` was bridged.
        let sim_rc = run_with_args_fast(&ok_sim_args, &ok_spec, &slow_panic, &fast);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(sim_rc, 0);
    }

    #[test]
    fn compiled_binary_rejects_mismatched_module_name() {
        let dir = temp_test_dir("mismatch_mod");
        fs::write(
            dir.join("CompiledMod.tla"),
            "---- MODULE CompiledMod ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
        )
        .unwrap();
        fs::write(dir.join("run.cfg"), "INIT Init\nNEXT Next\n").unwrap();

        let spec =
            Arc::new(load_module_graph(&dir, "CompiledMod", &[]).expect("compile CompiledMod"));
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let args = vec![
            "-config".to_owned(),
            dir.join("run.cfg").to_string_lossy().into_owned(),
            dir.join("WrongMod.tla").to_string_lossy().into_owned(),
        ];
        let rc = run_with_args(&args, &spec, &eval);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(rc, 151);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_1_cli_and_aot_negative_ints_builtin_overrides_mod_scope_and_type_errors() {
        let dir = temp_test_dir("m1_1_parity");
        fs::write(
            dir.join("M1Sub.tla"),
            "\
---- MODULE M1Sub ----
EXTENDS Naturals
SubVal == 10
Common == 100
LOCAL Secret == 77
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M1Mid.tla"),
            "\
---- MODULE M1Mid ----
S == INSTANCE M1Sub
MidVal == 5
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M1Main.tla"),
            "\
---- MODULE M1Main ----
EXTENDS Integers, Sequences, FiniteSets
CONSTANT NegScalar, NegSet, NegTup, NegRec, MinInt, F(_, _), G(_), H(_, _), _ \\oplus _
VARIABLE x
I == INSTANCE M1Mid
Sub == INSTANCE M1Sub
Common == 1
DefOp == 42
MyPlus(a, b) == IF a = 1 /\\ b = 2 THEN 13 ELSE 0
MyMinus(a, b) == IF a = 5 /\\ b = 2 THEN 7 ELSE 0
MyNeg(a) == IF a = 3 THEN 4 ELSE 0
MyConcat(a, b) == <<b[1], a[1]>>
MyLeq(a, b) == a = b
MyOplus(a, b) == a * b
MyLen(s) == 99
MyCard(s) == 88
MySubVal == 20
MyCommon == 200
Init == x = 0
Next == x' = x
Inv ==
    /\\ NegScalar < 0
    /\\ NegScalar \\in NegSet
    /\\ 0 \\in NegSet
    /\\ NegTup[1] = NegScalar
    /\\ NegTup[2] < NegScalar
    /\\ NegRec.a < NegTup[2]
    /\\ MinInt < NegRec.a
    /\\ (1 + 2) = 13
    /\\ (5 - 2) = 7
    /\\ (-3) = 4
    /\\ (<<1>> \\o <<2>>) = <<2, 1>>
    /\\ (<<1>> \\circ <<2>>) = <<2, 1>>
    /\\ (3 <= 3)
    /\\ ~(2 <= 3)
    /\\ (2 =< 2)
    /\\ (2 \\oplus 3) = 6
    /\\ Len(<<1, 2>>) = 99
    /\\ Cardinality({1, 2}) = 88
    /\\ F(4, 5) = 20
    /\\ G(<<7, 8>>) = 7
    /\\ H(<<1>>, 2) = <<1, 2>>
    /\\ I!MidVal
    /\\ I!S!SubVal = 20
    /\\ Common = 1
    /\\ Sub!Common = 200
    /\\ DefOp = 1
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M1Main.cfg"),
            "\
INIT Init
NEXT Next
INVARIANT Inv
CONSTANTS
    NegScalar = -1
    NegSet = {-1, 0, 1}
    NegTup = <<-1, -2>>
    NegRec = [a |-> -5]
    MinInt = -9223372036854775808
    DefOp = 999
    DefOp = 1
    + <- MyPlus
    - <- MyMinus
    -. <- MyNeg
    \\o <- MyConcat
    \\leq <- MyLeq
    \\oplus <- MyOplus
    Len <- MyLen
    Cardinality <- MyCard
    F <- *
    G <- Head
    H <- Append
    I!MidVal <- Init
    I!S!SubVal <- MySubVal
    Common <- [M1Sub] MyCommon
",
        )
        .unwrap();

        let spec = Arc::new(load_module_graph(&dir, "M1Main", &[]).expect("compile M1Main"));
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&spec)));
        let args = vec![
            "-config".to_owned(),
            dir.join("M1Main.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("M1Main.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&args, &spec, &eval), 0, "HIR must pass");
        assert_eq!(
            run_with_args_fast(&args, &spec, &eval, &fast),
            0,
            "AOT fast path must route built-in overrides cleanly and pass"
        );

        // Verify negative constants + M!Op override WITHOUT built-in overrides run directly on FastSpecEvaluator,
        // and verify built-in RHS `F <- +`, `G <- -.`, `H <- \o` cleanly (and non-canonical `\circ`/`(+)`/`<=` reject 151)!
        fs::write(
            dir.join("M1BuiltinRhs.tla"),
            "\
---- MODULE M1BuiltinRhs ----
EXTENDS Integers, Sequences
CONSTANT F(_, _), G(_), H(_, _)
VARIABLE x
Init == x = 0
Next == x' = x
Inv == F(4, 5) = 9 /\\ G(6) = -6 /\\ H(<<1>>, <<2>>) = <<1, 2>>
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M1BuiltinRhs.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANTS\n    F <- +\n    G <- -.\n    H <- \\o\n",
        )
        .unwrap();
        let rhs_spec =
            Arc::new(load_module_graph(&dir, "M1BuiltinRhs", &[]).expect("compile M1BuiltinRhs"));
        let rhs_eval = HirEvaluator::new(Arc::clone(&rhs_spec));
        let rhs_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&rhs_spec)));
        let rhs_args = vec![
            "-config".to_owned(),
            dir.join("M1BuiltinRhs.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("M1BuiltinRhs.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&rhs_args, &rhs_spec, &rhs_eval), 0);
        assert_eq!(
            run_with_args_fast(&rhs_args, &rhs_spec, &rhs_eval, &rhs_fast),
            0
        );
        fs::write(
            dir.join("M1BadAliasRhs.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANTS\n    F <- +\n    G <- -.\n    H <- \\circ\n",
        )
        .unwrap();
        let bad_rhs_args = vec![
            "-config".to_owned(),
            dir.join("M1BadAliasRhs.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("M1BuiltinRhs.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&bad_rhs_args, &rhs_spec, &rhs_eval), 151);

        // Verify negative constants + M!Op override WITHOUT built-in overrides run directly on FastSpecEvaluator!
        fs::write(
            dir.join("M1FastNeg.tla"),
            "\
---- MODULE M1FastNeg ----
EXTENDS Integers
CONSTANT N
VARIABLE x
I == INSTANCE M1Sub
Init == x = N
Next == x' = x
Inv == x = -5 /\\ I!SubVal = 10
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M1FastNeg.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT N = -5\n",
        )
        .unwrap();
        let fast_spec =
            Arc::new(load_module_graph(&dir, "M1FastNeg", &[]).expect("compile M1FastNeg"));
        let fast_eval = HirEvaluator::new(Arc::clone(&fast_spec));
        let fast_bridge = MinimalFastBridge(HirEvaluator::new(Arc::clone(&fast_spec)));
        let fast_args = vec![
            "-config".to_owned(),
            dir.join("M1FastNeg.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("M1FastNeg.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(
            run_with_args_fast(&fast_args, &fast_spec, &fast_eval, &fast_bridge),
            0
        );

        // Verify TYPE / TYPE_CONSTRAINT / TERMINAL pass with valid operators, while invalid/non-overridable LOCAL exit 151.
        for ok_cfg in [
            "INIT Init\nNEXT Next\nTYPE Inv\nCONSTANT N = -5\n",
            "INIT Init\nNEXT Next\nTYPE_CONSTRAINT Inv\nCONSTANT N = -5\n",
            "INIT Init\nNEXT Next\nTERMINAL Inv\nCONSTANT N = -5\n",
        ] {
            fs::write(dir.join("M1OkDir.cfg"), ok_cfg).unwrap();
            let ok_args = vec![
                "-config".to_owned(),
                dir.join("M1OkDir.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("M1FastNeg.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(
                run_with_args(&ok_args, &fast_spec, &fast_eval),
                0,
                "expected exit 0 for cfg:\n{ok_cfg}"
            );
        }
        for bad_cfg in [
            "INIT Init\nNEXT Next\nTYPE MissingOp\nCONSTANT N = -5\n",
            "INIT Init\nNEXT Next\nTYPE_CONSTRAINT MissingOp\nCONSTANT N = -5\n",
            "INIT Init\nNEXT Next\nTERMINAL MissingOp\nCONSTANT N = -5\n",
            "INIT Init\nNEXT Next\nCONSTANT N = -5 I!Secret <- N\n",
        ] {
            fs::write(dir.join("M1Bad.cfg"), bad_cfg).unwrap();
            let bad_args = vec![
                "-config".to_owned(),
                dir.join("M1Bad.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("M1FastNeg.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(
                run_with_args(&bad_args, &fast_spec, &fast_eval),
                151,
                "expected exit 151 for cfg:\n{bad_cfg}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_1_remediation_hir_and_aot_parity() {
        let dir = temp_test_dir("m1_1_remed");

        // 1. Recursive & mutually recursive built-in overrides exit 75 cleanly (no stack overflow) in -workers 1 and -workers 2.
        fs::write(
            dir.join("SelfRec.tla"),
            "\
---- MODULE SelfRec ----
EXTENDS Integers
VARIABLE x
MyPlus(a, b) == a + b
MyMul(a, b) == a * b
MyPlusSwap(a, b) == a * b
MyMulSwap(a, b) == a + b
Init == x = 0
Next == x' = x /\\ (1 + 2) = 3
Inv == (1 + 2) = 3
====
",
        )
        .unwrap();
        fs::write(
            dir.join("SelfRec.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT + <- MyPlus\n",
        )
        .unwrap();
        let rec_spec = Arc::new(load_module_graph(&dir, "SelfRec", &[]).expect("compile SelfRec"));
        let rec_eval = HirEvaluator::new(Arc::clone(&rec_spec));
        let rec_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&rec_spec)));
        for extra in [vec![], vec!["-workers".to_owned(), "2".to_owned()]] {
            let mut args = vec![
                "-config".to_owned(),
                dir.join("SelfRec.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
            ];
            args.extend(extra);
            args.push(dir.join("SelfRec.tla").to_string_lossy().into_owned());
            assert_eq!(run_with_args(&args, &rec_spec, &rec_eval), 75);
            assert_eq!(
                run_with_args_fast(&args, &rec_spec, &rec_eval, &rec_fast),
                75
            );
        }
        fs::write(
            dir.join("MutRec.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT\n + <- MyPlusSwap\n * <- MyMulSwap\n",
        )
        .unwrap();
        let mut_args = vec![
            "-config".to_owned(),
            dir.join("MutRec.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("SelfRec.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&mut_args, &rec_spec, &rec_eval), 75);
        assert_eq!(
            run_with_args_fast(&mut_args, &rec_spec, &rec_eval, &rec_fast),
            75
        );

        // 2. Qualified instance override isolation (`I!A <- MyTen` keeps `I!B = 2`, `M!S!A <- MyTen` keeps `M!S!B = 2` and `M!MidUseA = 1`),
        //    vs module-scoped `A <- [ModSub] MyTen` (`I!B = 11`, `M!S!B = 11`, `M!MidUseA = 10`), and combined (`M!S!A <- MyTwenty` + `A <- [ModSub] MyTen` in both orders).
        fs::write(
            dir.join("ModSub.tla"),
            "\
---- MODULE ModSub ----
EXTENDS Integers
CONSTANT P
A == 1
B == A + 1
Common == 10
SubPlus == P + 1
====
",
        )
        .unwrap();
        fs::write(
            dir.join("Mid.tla"),
            "\
---- MODULE Mid ----
EXTENDS Integers
S == INSTANCE ModSub WITH P <- 1
MidUseA == S!A
MidUseB == S!B
====
",
        )
        .unwrap();
        fs::write(
            dir.join("SingleInst.tla"),
            "\
---- MODULE SingleInst ----
EXTENDS Integers
VARIABLE x
I == INSTANCE ModSub WITH P <- 1
M == INSTANCE Mid
MyTen == 10
MyTwenty == 20
Common == 77
Init == x = 0
Next == x' = x
InvIso == I!A = 10 /\\ I!B = 2 /\\ M!S!A = 10 /\\ M!S!B = 2 /\\ M!MidUseA = 1 /\\ M!MidUseB = 2
InvMod == I!A = 10 /\\ I!B = 11 /\\ M!S!A = 10 /\\ M!S!B = 11 /\\ M!MidUseA = 10 /\\ M!MidUseB = 11
InvCombo == I!A = 10 /\\ I!B = 11 /\\ M!S!A = 20 /\\ M!S!B = 11 /\\ M!MidUseA = 10
====
",
        )
        .unwrap();
        let inst_spec =
            Arc::new(load_module_graph(&dir, "SingleInst", &[]).expect("compile SingleInst"));
        let inst_eval = HirEvaluator::new(Arc::clone(&inst_spec));
        let inst_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&inst_spec)));

        for (cfg_name, cfg_body) in [
            (
                "Iso.cfg",
                "INIT Init\nNEXT Next\nINVARIANT InvIso\nCONSTANT\n I!A <- MyTen\n M!S!A <- MyTen\n",
            ),
            (
                "Mod.cfg",
                "INIT Init\nNEXT Next\nINVARIANT InvMod\nCONSTANT A <- [ModSub] MyTen\n",
            ),
            (
                "Combo1.cfg",
                "INIT Init\nNEXT Next\nINVARIANT InvCombo\nCONSTANT\n A <- [ModSub] MyTen\n M!S!A <- MyTwenty\n",
            ),
            (
                "Combo2.cfg",
                "INIT Init\nNEXT Next\nINVARIANT InvCombo\nCONSTANT\n M!S!A <- MyTwenty\n A <- [ModSub] MyTen\n",
            ),
        ] {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("SingleInst.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(
                run_with_args(&args, &inst_spec, &inst_eval),
                0,
                "{cfg_name} HIR"
            );
            assert_eq!(
                run_with_args_fast(&args, &inst_spec, &inst_eval, &inst_fast),
                0,
                "{cfg_name} AOT"
            );
        }

        // 3. `+ <- [ModSub] MyPlus` accepted when `ModSub` extends `Integers`.
        fs::write(
            dir.join("TestModPlus.tla"),
            "\
---- MODULE TestModPlus ----
EXTENDS Integers
VARIABLE x
I == INSTANCE ModSub WITH P <- 1
MyPlus(a, b) == 999
Init == x = 0
Next == x' = x
Inv == I!SubPlus = 999 /\\ (1 + 2) = 999
====
",
        )
        .unwrap();
        fs::write(
            dir.join("TestModPlus.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT + <- [ModSub] MyPlus\n",
        )
        .unwrap();
        let mp_spec =
            Arc::new(load_module_graph(&dir, "TestModPlus", &[]).expect("compile TestModPlus"));
        let mp_eval = HirEvaluator::new(Arc::clone(&mp_spec));
        let mp_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&mp_spec)));
        let mp_args = vec![
            "-config".to_owned(),
            dir.join("TestModPlus.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("TestModPlus.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&mp_args, &mp_spec, &mp_eval), 0);
        assert_eq!(
            run_with_args_fast(&mp_args, &mp_spec, &mp_eval, &mp_fast),
            0
        );

        // 4. `Common <- [ModSub] Common` and `A <- [ModSub] Common` + `Common <- [ModSub] MyTen` rejected with exit 151.
        for bad_cfg in [
            "INIT Init\nNEXT Next\nINVARIANT InvIso\nCONSTANT Common <- [ModSub] Common\n",
            "INIT Init\nNEXT Next\nINVARIANT InvIso\nCONSTANT\n A <- [ModSub] Common\n Common <- [ModSub] MyTen\n",
        ] {
            fs::write(dir.join("BadMod.cfg"), bad_cfg).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join("BadMod.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("SingleInst.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(run_with_args(&args, &inst_spec, &inst_eval), 151);
            assert_eq!(
                run_with_args_fast(&args, &inst_spec, &inst_eval, &inst_fast),
                151
            );
        }

        // 5. Missing EXTENDS enforcement (`+ <- MyPlus`, `Len <- MyLen` without EXTENDS; `Nat <- MyNat` under Sequences) & `STRING <- MyStr` rejected with exit 151.
        fs::write(
            dir.join("NoExt.tla"),
            "\
---- MODULE NoExt ----
VARIABLE x
MyPlus(a, b) == 1
MyLen(s) == 1
MyStr == {\"a\"}
Init == x = 0
Next == x' = x
Inv == TRUE
====
",
        )
        .unwrap();
        let noext_spec = Arc::new(load_module_graph(&dir, "NoExt", &[]).expect("compile NoExt"));
        let noext_eval = HirEvaluator::new(Arc::clone(&noext_spec));
        let noext_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&noext_spec)));
        for bad_cfg in [
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT + <- MyPlus\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT Len <- MyLen\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT STRING <- MyStr\n",
        ] {
            fs::write(dir.join("NoExtBad.cfg"), bad_cfg).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join("NoExtBad.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("NoExt.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(run_with_args(&args, &noext_spec, &noext_eval), 151);
            assert_eq!(
                run_with_args_fast(&args, &noext_spec, &noext_eval, &noext_fast),
                151
            );
        }

        fs::write(
            dir.join("SeqOnly.tla"),
            "\
---- MODULE SeqOnly ----
EXTENDS Sequences
VARIABLE x
MyNat == {1}
MyPlus(a, b) == 1
MyStr == {\"a\"}
Init == x = 0
Next == x' = x
Inv == TRUE
====
",
        )
        .unwrap();
        let seq_spec = Arc::new(load_module_graph(&dir, "SeqOnly", &[]).expect("compile SeqOnly"));
        let seq_eval = HirEvaluator::new(Arc::clone(&seq_spec));
        for bad_cfg in [
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT Nat <- MyNat\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT + <- MyPlus\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT STRING <- MyStr\n",
        ] {
            fs::write(dir.join("SeqBad.cfg"), bad_cfg).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join("SeqBad.cfg").to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("SeqOnly.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(run_with_args(&args, &seq_spec, &seq_eval), 151);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_1_param_inst_mod_extends_and_unnamed_named_parity() {
        let dir = temp_test_dir("m1_1_it3");

        // Challenge 1: Parameterized INSTANCE (solo & mixed with I1) + 1-arg op + qualified rejection (151).
        fs::write(
            dir.join("PSub.tla"),
            "\
---- MODULE PSub ----
EXTENDS Integers
CONSTANT P
A == P + 1
B == A + 10
F(v) == v + P
G(v) == F(v) + 10
====
",
        )
        .unwrap();
        fs::write(
            dir.join("PRootOnly.tla"),
            "\
---- MODULE PRootOnly ----
EXTENDS Integers
VARIABLE x
I2(q) == INSTANCE PSub WITH P <- q
MyTen == 10
MyF(v) == v + 100
Init == x = 0
Next == x' = x
Inv == I2(1)!B = 20
InvArg == I2(1)!G(5) = 115
====
",
        )
        .unwrap();
        fs::write(
            dir.join("PRootMixed.tla"),
            "\
---- MODULE PRootMixed ----
EXTENDS Integers
VARIABLE x
I1 == INSTANCE PSub WITH P <- 1
I2(q) == INSTANCE PSub WITH P <- q
MyTen == 10
Init == x = 0
Next == x' = x
Inv == I1!A = 10 /\\ I1!B = 20 /\\ I2(1)!B = 20
====
",
        )
        .unwrap();

        let only_spec =
            Arc::new(load_module_graph(&dir, "PRootOnly", &[]).expect("compile PRootOnly"));
        let only_eval = HirEvaluator::new(Arc::clone(&only_spec));
        let only_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&only_spec)));
        for (cfg_name, cfg_body, want) in [
            (
                "p_only.cfg",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- [PSub] MyTen\n",
                0,
            ),
            (
                "p_arg.cfg",
                "INIT Init\nNEXT Next\nINVARIANT InvArg\nCONSTANT F <- [PSub] MyF\n",
                0,
            ),
            (
                "p_qual_bad.cfg",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT I2!A <- MyTen\n",
                151,
            ),
        ] {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join("PRootOnly.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(run_with_args(&args, &only_spec, &only_eval), want);
            assert_eq!(
                run_with_args_fast(&args, &only_spec, &only_eval, &only_fast),
                want
            );
        }

        let mixed_spec =
            Arc::new(load_module_graph(&dir, "PRootMixed", &[]).expect("compile PRootMixed"));
        let mixed_eval = HirEvaluator::new(Arc::clone(&mixed_spec));
        let mixed_fast = MinimalFastBridge(HirEvaluator::new(Arc::clone(&mixed_spec)));
        fs::write(
            dir.join("p_mixed.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- [PSub] MyTen\n",
        )
        .unwrap();
        let mixed_args = vec![
            "-config".to_owned(),
            dir.join("p_mixed.cfg").to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir.join("PRootMixed.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&mixed_args, &mixed_spec, &mixed_eval), 0);
        assert_eq!(
            run_with_args_fast(&mixed_args, &mixed_spec, &mixed_eval, &mixed_fast),
            0
        );

        // Challenge 2: `A <- [Mid] MyTen` via `EXTENDS Base` and unnamed `INSTANCE Base` (while named `K == INSTANCE Base` rejects 151).
        fs::write(
            dir.join("C2Base.tla"),
            "---- MODULE C2Base ----\nEXTENDS Integers\nA == 1\nB == A + 1\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("C2MidExt.tla"),
            "---- MODULE C2MidExt ----\nEXTENDS C2Base\nMidUse == A + 100\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("C2MidInst.tla"),
            "---- MODULE C2MidInst ----\nEXTENDS Integers\nINSTANCE C2Base\nMidUse == A + 100\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("C2MidNamed.tla"),
            "---- MODULE C2MidNamed ----\nEXTENDS Integers\nK == INSTANCE C2Base\nMidUse == K!A + 100\n====\n",
        )
        .unwrap();
        for (root_name, mid_name, cfg_mid, want) in [
            ("C2RootExt", "C2MidExt", "C2MidExt", 0),
            ("C2RootInst", "C2MidInst", "C2MidInst", 0),
            ("C2RootNamed", "C2MidNamed", "C2MidNamed", 151),
        ] {
            let root_body = if want == 0 {
                format!(
                    "---- MODULE {root_name} ----\n\
                     EXTENDS Integers\nVARIABLE x\n\
                     M == INSTANCE {mid_name}\nN == INSTANCE C2Base\n\
                     MyTen == 10\nInit == x = 0\nNext == x' = x\n\
                     Inv == M!A = 10 /\\ M!B = 11 /\\ M!MidUse = 110 /\\ N!A = 10 /\\ N!B = 11\n====\n"
                )
            } else {
                format!(
                    "---- MODULE {root_name} ----\n\
                     EXTENDS Integers\nVARIABLE x\n\
                     M == INSTANCE {mid_name}\n\
                     MyTen == 10\nInit == x = 0\nNext == x' = x\n\
                     Inv == M!MidUse = 110\n====\n"
                )
            };
            fs::write(dir.join(format!("{root_name}.tla")), root_body).unwrap();
            fs::write(
                dir.join(format!("{root_name}.cfg")),
                format!("INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- [{cfg_mid}] MyTen\n"),
            )
            .unwrap();
            let sp = Arc::new(load_module_graph(&dir, root_name, &[]).expect("compile C2"));
            let ev = HirEvaluator::new(Arc::clone(&sp));
            let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
            let args = vec![
                "-config".to_owned(),
                dir.join(format!("{root_name}.cfg"))
                    .to_string_lossy()
                    .into_owned(),
                "-deadlock".to_owned(),
                dir.join(format!("{root_name}.tla"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            assert_eq!(run_with_args(&args, &sp, &ev), want, "{root_name} HIR");
            assert_eq!(
                run_with_args_fast(&args, &sp, &ev, &fb),
                want,
                "{root_name} AOT"
            );
        }

        // Challenge 3: Unnamed INSTANCE / EXTENDS + Named INSTANCE parity with TLC across WITH/LOCAL/unqualified/qualified.
        for (name, root_src, cfg_src) in [
            (
                "C3Unnamed",
                "---- MODULE C3Unnamed ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE C2Base\nI == INSTANCE C2Base\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 11 /\\ I!A = 1 /\\ I!B = 11\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- MyTen\n",
            ),
            (
                "C3Extends",
                "---- MODULE C3Extends ----\nEXTENDS Integers, C2Base\nVARIABLE x\nI == INSTANCE C2Base\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 11 /\\ I!A = 1 /\\ I!B = 11\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- MyTen\n",
            ),
            (
                "C3Both",
                "---- MODULE C3Both ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE C2Base\nI == INSTANCE C2Base\nMyTen == 10\nMyTwenty == 20\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 11 /\\ I!A = 20 /\\ I!B = 11\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT\n A <- MyTen\n I!A <- MyTwenty\n",
            ),
            (
                "C3With",
                "---- MODULE C3With ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE PSub WITH P <- 1\nI == INSTANCE PSub WITH P <- 2\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 12 /\\ I!A = 3 /\\ I!B = 13\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- MyTen\n",
            ),
            (
                "C3Local",
                "---- MODULE C3Local ----\nEXTENDS Integers\nVARIABLE x\nLOCAL INSTANCE C2Base\nI == INSTANCE C2Base\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 2 /\\ I!A = 1 /\\ I!B = 2\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- MyTen\n",
            ),
        ] {
            fs::write(dir.join(format!("{name}.tla")), root_src).unwrap();
            fs::write(dir.join(format!("{name}.cfg")), cfg_src).unwrap();
            let sp = Arc::new(load_module_graph(&dir, name, &[]).expect("compile C3"));
            let ev = HirEvaluator::new(Arc::clone(&sp));
            let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
            let args = vec![
                "-config".to_owned(),
                dir.join(format!("{name}.cfg"))
                    .to_string_lossy()
                    .into_owned(),
                "-deadlock".to_owned(),
                dir.join(format!("{name}.tla"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            assert_eq!(run_with_args(&args, &sp, &ev), 0, "{name} HIR");
            assert_eq!(run_with_args_fast(&args, &sp, &ev, &fb), 0, "{name} AOT");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_1_iter4_remediation_hir_and_aot_parity() {
        let dir = std::env::temp_dir().join(format!(
            "eistla_m1_1_iter4_parity_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let run_case = |mod_name: &str, cfg_name: &str, cfg_body: &str, want: i32| {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let sp = Arc::new(
                load_module_graph(&dir, mod_name, &[])
                    .unwrap_or_else(|e| panic!("compile {mod_name}: {e}")),
            );
            let ev = HirEvaluator::new(Arc::clone(&sp));
            let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join(format!("{mod_name}.tla"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            assert_eq!(
                run_with_args(&args, &sp, &ev),
                want,
                "{mod_name}/{cfg_name} HIR"
            );
            assert_eq!(
                run_with_args_fast(&args, &sp, &ev, &fb),
                want,
                "{mod_name}/{cfg_name} AOT"
            );
        };

        // 1. Built-in RHS `[ModSub] Nat` on parameterized I2(q) == INSTANCE ModSub WITH P <- q.
        fs::write(
            dir.join("Iter4Sub.tla"),
            "---- MODULE Iter4Sub ----\nEXTENDS Integers\nCONSTANT P\nS == {P}\nA == P + 1\nB == A + 10\nUse == 0 \\in S\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4HypA2.tla"),
            "---- MODULE Iter4HypA2 ----\nEXTENDS Integers\nVARIABLE x\nI2(q) == INSTANCE Iter4Sub WITH P <- q\nInit == x = 0\nNext == x' = x\nInv == I2(1)!Use\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4HypA2",
            "hyp_a2.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT S <- [Iter4Sub] Nat\n",
            0,
        );

        // 2. ActionSolver bypass_wrapper_override & override_skip_args (Init, Next, and parameterized [Mod] override).
        fs::write(
            dir.join("Iter4ActSub.tla"),
            "---- MODULE Iter4ActSub ----\nEXTENDS Integers\nA(v) == v = 999\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4BypassAct.tla"),
            "---- MODULE Iter4BypassAct ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4ActSub\nI == INSTANCE Iter4ActSub\nMyA(v) == v = 0\nRootInit == (I!A(0) /\\ x = 1) \\/ (x = 2)\nInit0 == x = 0\nRootNext == (I!A(x) /\\ x' = 1) \\/ (x' = 2)\nNext0 == x' = x\nInvInit == x = 2\nInvNext == x \\in {0, 2}\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4BypassAct",
            "bypass_init.cfg",
            "INIT RootInit\nNEXT Next0\nINVARIANT InvInit\nCONSTANT A <- MyA\n",
            0,
        );
        run_case(
            "Iter4BypassAct",
            "bypass_next.cfg",
            "INIT Init0\nNEXT RootNext\nINVARIANT InvNext\nCONSTANT A <- MyA\n",
            0,
        );

        // 3. PROPERTY ([]P, [][A]_v, and un-inlined 1-ary I!T(arg) via LtlBuilder::lower) under wrapper_bypass_overrides.
        fs::write(
            dir.join("Iter4PropSub.tla"),
            "---- MODULE Iter4PropSub ----\nEXTENDS Integers\nP == []TRUE\nB == [][TRUE]_<<>>\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4BypassProp.tla"),
            "---- MODULE Iter4BypassProp ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4PropSub\nI == INSTANCE Iter4PropSub\nInit == x = 0\nNext == x' = (x + 1) % 2\nMyFalseProp == [](x = 99)\nMyFalseBox == [][FALSE]_x\nPropAlways == I!P\nPropBox == I!B\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4BypassProp",
            "bypass_prop_always.cfg",
            "INIT Init\nNEXT Next\nPROPERTY PropAlways\nCONSTANT P <- MyFalseProp\n",
            0,
        );
        run_case(
            "Iter4BypassProp",
            "bypass_prop_box.cfg",
            "INIT Init\nNEXT Next\nPROPERTY PropBox\nCONSTANT B <- MyFalseBox\n",
            0,
        );

        fs::write(
            dir.join("Iter4LtlSub.tla"),
            "---- MODULE Iter4LtlSub ----\nEXTENDS Integers\nP == (1 = 1)\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4BypassLtl.tla"),
            "---- MODULE Iter4BypassLtl ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4LtlSub\nI == INSTANCE Iter4LtlSub\nInit == x = 0\nNext == x' = (x + 1) % 2\nMyFalseLtl == [](x = 99)\nRootProp == I!P => <>(x = 1)\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4BypassLtl",
            "bypass_ltl_compound.cfg",
            "INIT Init\nNEXT Next\nPROPERTY RootProp\nCONSTANT P <- MyFalseLtl\n",
            13,
        );

        // 4. SPECIFICATION under wrapper_bypass_overrides (exit 151 duplicate box, exit 75 unbound next).
        fs::write(
            dir.join("Iter4SpecSub.tla"),
            "---- MODULE Iter4SpecSub ----\nEXTENDS Integers\nS == TRUE /\\ [][TRUE]_<<>>\nSBox == [][TRUE]_<<>>\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4BypassSpec.tla"),
            "---- MODULE Iter4BypassSpec ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4SpecSub\nI == INSTANCE Iter4SpecSub\nMySpec == (x = 99) /\\ [][x' = x]_x\nRootSpecDup == (x = 0) /\\ [][x' = x]_x /\\ I!S\nRootSpecUnbound == (x = 0) /\\ I!SBox\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4BypassSpec",
            "bypass_spec_dup.cfg",
            "SPECIFICATION RootSpecDup\nCONSTANT S <- MySpec\n",
            151,
        );
        run_case(
            "Iter4BypassSpec",
            "bypass_spec_unbound.cfg",
            "SPECIFICATION RootSpecUnbound\nCONSTANT SBox <- MySpec\n",
            75,
        );

        // 5. Unnamed INSTANCE Base + parameterized I2(q) == INSTANCE Base + A <- MyTen / A <- [Base] MyTen / I2!A <- MyTen.
        fs::write(
            dir.join("Iter4Base.tla"),
            "---- MODULE Iter4Base ----\nEXTENDS Integers\nA == 1\nB == A + 1\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("Iter4ParamUnnamed.tla"),
            "---- MODULE Iter4ParamUnnamed ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4Base\nI2(q) == INSTANCE Iter4Base\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInvBypass == A = 10 /\\ B = 11 /\\ I2(1)!A = 1 /\\ I2(1)!B = 11\nInvMod == A = 10 /\\ B = 11 /\\ I2(1)!A = 10 /\\ I2(1)!B = 11\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4ParamUnnamed",
            "param_unnamed_sub.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvBypass\nCONSTANT A <- MyTen\n",
            0,
        );
        run_case(
            "Iter4ParamUnnamed",
            "param_unnamed_mod.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvMod\nCONSTANT A <- [Iter4Base] MyTen\n",
            0,
        );
        run_case(
            "Iter4ParamUnnamed",
            "param_unnamed_qual_bad.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvBypass\nCONSTANT I2!A <- MyTen\n",
            151,
        );

        // 6. EXTENDS Iter4Sub (with CONSTANT P) + I == INSTANCE Iter4Sub WITH P <- 2 vs unnamed INSTANCE Iter4Sub WITH P <- 1.
        fs::write(
            dir.join("Iter4ExtSub.tla"),
            "---- MODULE Iter4ExtSub ----\nEXTENDS Integers, Iter4Sub\nVARIABLE x\nI == INSTANCE Iter4Sub WITH P <- 2\nI2(q) == INSTANCE Iter4Sub WITH P <- q\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 20 /\\ I!A = 3 /\\ I!B = 20 /\\ I2(2)!A = 3 /\\ I2(2)!B = 20\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4ExtSub",
            "ext_sub.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT P = 1\nCONSTANT A <- MyTen\n",
            0,
        );

        fs::write(
            dir.join("Iter4UnnamedConstSub.tla"),
            "---- MODULE Iter4UnnamedConstSub ----\nEXTENDS Integers\nVARIABLE x\nINSTANCE Iter4Sub WITH P <- 1\nI == INSTANCE Iter4Sub WITH P <- 2\nMyTen == 10\nInit == x = 0\nNext == x' = x\nInv == A = 10 /\\ B = 12 /\\ I!A = 3 /\\ I!B = 13\n====\n",
        )
        .unwrap();
        run_case(
            "Iter4UnnamedConstSub",
            "unnamed_const_sub.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT A <- MyTen\n",
            0,
        );

        // 7. M1.2 parity: pre-module preamble, post-==== ignore, in-file submodules, named ASSUME,
        //    THEOREM/AXIOM/PROOF, finite/infinite RecFunc + EXCEPT, and LET INSTANCE local capture.
        fs::write(
            dir.join("M12CliSub.tla"),
            "\
---- MODULE M12CliSub ----
EXTENDS Naturals
CONSTANT K
ASSUME SubAsm == K \\in Nat
AXIOM SubAx == K = K
THEOREM SubThm == 1 = 1
  PROOF OBVIOUS
Val(z) == K + z
====
",
        )
        .unwrap();
        fs::write(
            dir.join("M12CliRoot.tla"),
            "\
Prose before module ? ; ---
---- MODULE M12CliRoot ----
EXTENDS Naturals
CONSTANT Lim
VARIABLE x

ASSUME RootAsm == Lim = 3
AXIOM IgnoredAx == FALSE
THEOREM IgnoredThm == FALSE
  PROOF OBVIOUS

---- MODULE InFileSub ----
EXTENDS Naturals
Double(v) == v * 2 + Lim
====

S == INSTANCE M12CliSub WITH K <- Lim
ISub == INSTANCE InFileSub

Fact[n \\in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Even[n \\in Nat] == n * 2

Init == RootAsm /\\ S!SubAsm /\\ x = 0
Next == x < Lim /\\ x' = x + 1
Inv ==
    /\\ Fact[3] = 6
    /\\ Even[x] = x * 2
    /\\ DOMAIN Fact = Nat
    /\\ [Fact EXCEPT ![3] = 999][3] = 999
    /\\ LET N == INSTANCE Naturals
           L(p) == INSTANCE M12CliSub WITH K <- x + p
       IN N!+(L(1)!Val(2), ISub!Double(x)) >= 3
====
Trailing text ? ; ---
---- MODULE M12Trailing ----
Bad == ???
====
",
        )
        .unwrap();
        run_case(
            "M12CliRoot",
            "m12_cli_ok.cfg",
            "CONSTANT Lim = 3\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            0,
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_2_challenger_c1_through_c9_cli_parity() {
        let dir = std::env::temp_dir().join(format!(
            "eistla_m1_2_c1_c9_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let run_case = |mod_name: &str, cfg_name: &str, cfg_body: &str, want: i32| {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let sp = Arc::new(
                load_module_graph(&dir, mod_name, &[])
                    .unwrap_or_else(|e| panic!("compile {mod_name}: {e}")),
            );
            let ev = HirEvaluator::new(Arc::clone(&sp));
            let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join(format!("{mod_name}.tla"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            assert_eq!(
                run_with_args(&args, &sp, &ev),
                want,
                "{mod_name}/{cfg_name} HIR"
            );
            assert_eq!(
                run_with_args_fast(&args, &sp, &ev, &fb),
                want,
                "{mod_name}/{cfg_name} AOT"
            );
        };

        // C1: stdlib INSTANCE override isolation (`+ <- MyAdd` vs `N!+ <- MyAdd`).
        fs::write(
            dir.join("M12C1Sub.tla"),
            "---- MODULE M12C1Sub ----\nEXTENDS Naturals\nCONSTANT K\nAddTwo(a, b) == a + b\nINat == INSTANCE Naturals\nAddIso(a, b) == INat!+(a, b) * K\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("M12C1Main.tla"),
            "---- MODULE M12C1Main ----\nEXTENDS Naturals, Sequences\nVARIABLE x\nN == INSTANCE Naturals\nS == INSTANCE Sequences\nSI == INSTANCE M12C1Sub WITH K <- 10\nMyAdd(a, b) == a * b\nPred(e) == e = (2 + 3)\nInit == x = 0\nNext == x' = x\nInvPlus ==\n    /\\ 2 + 3 = 6\n    /\\ N!+(2, 3) = 5\n    /\\ N!+(2 + 3, 1) = 7\n    /\\ (LET LN == INSTANCE Naturals IN LN!+(2, 3)) = 5\n    /\\ SI!AddTwo(2, 3) = 6\n    /\\ SI!AddIso(2, 3) = 50\n    /\\ S!SelectSeq(<<5, 6>>, Pred) = <<6>>\nInvNPlus ==\n    /\\ 2 + 3 = 5\n    /\\ N!+(2, 3) = 6\n====\n",
        )
        .unwrap();
        run_case(
            "M12C1Main",
            "c1_plus.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvPlus\nCONSTANT + <- MyAdd\n",
            0,
        );
        run_case(
            "M12C1Main",
            "c1_nplus.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvNPlus\nCONSTANT N!+ <- MyAdd\n",
            0,
        );

        // C1: ActionSolver CPS continuation must restore caller override state after N!<(1, 2).
        fs::write(
            dir.join("M12C1ActionLeak.tla"),
            "---- MODULE M12C1ActionLeak ----\nEXTENDS Naturals\nVARIABLE x\nN == INSTANCE Naturals\nMyAdd(a, b) == a * b\nInit == N!<(1, 2) /\\ x = (2 + 3)\nNext == N!<(1, 2) /\\ ((x = 6 /\\ x' = (2 + 3) + 2) \\/ (x = 12 /\\ x' = x))\nInv == x \\in {6, 12}\n====\n",
        )
        .unwrap();
        run_case(
            "M12C1ActionLeak",
            "c1_action_leak.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT + <- MyAdd\n",
            0,
        );

        // C2..C9 positive parity across HIR and FastBridge AOT.
        fs::write(
            dir.join("M12C9WithVar.tla"),
            "---- MODULE M12C9WithVar ----\nEXTENDS Integers\nCONSTANT C\nVARIABLE v\nStep == v' = (v + C) % 3\nNoPrime == v = C\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("M12C9NoVar.tla"),
            "---- MODULE M12C9NoVar ----\nEXTENDS Integers\nCONSTANT K\nVal == K + 1\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("M12PosAll.tla"),
            "---- MODULE M12PosAll ----\nEXTENDS Integers, Reals\nVARIABLE x, fvar\nI == INSTANCE Integers\nR == INSTANCE Reals\n---- MODULE SubUninst ----\nEXTENDS Naturals\nASSUME 1 = 2\nOp == 1 + 2\n====\nMConst == INSTANCE M12C9WithVar WITH C <- 1, v <- x\nMNv(q) == INSTANCE M12C9NoVar WITH K <- q\np[<<a, b>> \\in {<<1, 2>>}] == a * b\nprec[<<a, b>> \\in {<<1, 2>>, <<0, 2>>}] == IF a = 0 THEN 1 ELSE prec[a - 1, b]\ng[a \\in {1, 2}, b \\in {3}] == a + b\nf == [<<a, b>> \\in {<<1, 2>>} |-> a * b]\nTHEOREM TPlus == 1 = 1\n  <+>. QED\nInit == x = 0 /\\ fvar = [k \\in {<<1, 2>>} |-> 9]\nNext == MConst!Step /\\ fvar' = fvar\nRec == [k \\in {\"LEMMA\", \"PROPOSITION\"} |-> IF k = \"LEMMA\" THEN 1 ELSE 2]\nInv ==\n    /\\ I!-.(5) = -5\n    /\\ R!-.(3) = -3\n    /\\ p[<<1, 2>>] = 2\n    /\\ prec[<<1, 2>>] = 1\n    /\\ (LET lprec[<<a, b>> \\in {<<1, 2>>, <<0, 2>>}] == IF a = 0 THEN 1 ELSE lprec[a - 1, b] IN lprec[<<1, 2>>]) = 1\n    /\\ g[2, 3] = 5\n    /\\ f[1, 2] = 2\n    /\\ fvar[1, 2] = 9\n    /\\ Rec.LEMMA = 1\n    /\\ [Rec EXCEPT !.LEMMA = 9].LEMMA = 9\n    /\\ Rec.PROPOSITION = 2\n    /\\ MNv(x)!Val = x + 1\n====\n",
        )
        .unwrap();
        run_case(
            "M12PosAll",
            "m12_pos.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            0,
        );

        // Negative SANY-parity compile failures (exit 150 equivalent via load_module_graph).
        for (stem, src) in [
            (
                "M12NegC2",
                "---- MODULE M12NegC2 ----\nN == INSTANCE Naturals\nInit == N!-.(5) = -5\n====\n",
            ),
            (
                "M12NegC3",
                "---- MODULE M12NegC3 ----\n---- MODULE SubBad ----\nBad == UnknownOp\n====\nInit == TRUE\n====\n",
            ),
            (
                "M12NegC4",
                "---- MODULE M12NegC4 ----\np[<<a, b>> \\in {<<1, 2>>}] == a * b\nInit == p[1, 2] = 2\n====\n",
            ),
            (
                "M12NegC5",
                "---- MODULE M12NegC5 ----\nf[a \\in 1..3, b \\in 1..a] == a + b\nInit == TRUE\n====\n",
            ),
            (
                "M12NegC6",
                "---- MODULE M12NegC6 ----\nTHEOREM T == 1 = 1\n  <+>. 1 = 1\n  <+>. QED\nInit == TRUE\n====\n",
            ),
            (
                "M12NegC7",
                "---- MODULE M12NegC7 ----\nTHEOREM UnknownOp\nInit == TRUE\n====\n",
            ),
            (
                "M12NegC9",
                "---- MODULE M12NegC9 ----\nVARIABLE x\nM(q) == INSTANCE M12C9WithVar WITH C <- q, v <- x\nInit == x = 0\nNext == M(x + 1)!Step\n====\n",
            ),
            (
                "M12NegC9VarPrimeFixed",
                "---- MODULE M12NegC9VarPrimeFixed ----\nVARIABLE x\nM == INSTANCE M12C9WithVar WITH C <- 1, v <- x'\nInit == x = 0\nNext == M!NoPrime\n====\n",
            ),
            (
                "M12NegC9VarPrimeParam",
                "---- MODULE M12NegC9VarPrimeParam ----\nVARIABLE x\nM(a, u) == INSTANCE M12C9WithVar WITH C <- a, v <- u\nInit == x = 0\nNext == M(1, x')!NoPrime\n====\n",
            ),
        ] {
            fs::write(dir.join(format!("{stem}.tla")), src).unwrap();
            assert!(
                load_module_graph(&dir, stem, &[]).is_err(),
                "{stem} should fail compilation matching SANY"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m1_3_runtime_and_aot_parity() {
        let dir = temp_test_dir("m1_3_cli");

        let run_case = |mod_name: &str, cfg_name: &str, cfg_body: &str, want: i32| {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let sp = Arc::new(
                load_module_graph(&dir, mod_name, &[])
                    .unwrap_or_else(|e| panic!("compile {mod_name}: {e}")),
            );
            let ev = HirEvaluator::new(Arc::clone(&sp));
            let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                "-deadlock".to_owned(),
                dir.join(format!("{mod_name}.tla"))
                    .to_string_lossy()
                    .into_owned(),
            ];
            assert_eq!(
                run_with_args(&args, &sp, &ev),
                want,
                "{mod_name}/{cfg_name} HIR"
            );
            assert_eq!(
                run_with_args_fast(&args, &sp, &ev, &fb),
                want,
                "{mod_name}/{cfg_name} Fast"
            );
        };

        // 1. User `-.`, `^+`/`^*`/`^#`, `.cfg` overrides (`-. <- F` vs `- <- F`, `^+ <- F`),
        //    circled ops, radix literals, lazy unbounded `Faded = Faded` override (`ModelVal`),
        //    unused `Real` and `\cdot`/`-+->`/`\EE`/`\AA`.
        fs::write(
            dir.join("M13Sub.tla"),
            "---- MODULE M13Sub ----\nI == INSTANCE Integers\na ^+ == I!+(a, 10)\n-. z == I!-.(z)\n====\n",
        )
        .unwrap();
        fs::write(
            dir.join("M13OpsMain.tla"),
            "\
---- MODULE M13OpsMain ----
EXTENDS Integers
VARIABLE x
a ^+ == a + 1
a ^* == a * 2
a ^# == a + 5
a (+) b == a * b + 1
a (-) b == a - b
a (.) b == a * b
a (/) b == a + b
a (\\X) b == a - b
MyNeg(z) == z + 100
MyMinus(a, b) == a + b + 10
MyPlus(a) == a + 50
Faded == CHOOSE c : c \\notin {\"r\", \"b\"}
UnusedReal == 1.5
UnusedTemp == (x = 0) -+-> (x = 1)
UnusedCdot == (x' = x) \\cdot (x' = x)
UnusedQuant == \\EE y : y = x
UnusedAll == \\AA y : y = y
M == INSTANCE M13Sub
ASSUME (\\E <<>> \\in {} : TRUE) = FALSE /\\ (\\A <<>> \\in {} : TRUE) = TRUE
Init == x = \\h10 + \\b101 + \\o10
Next == x' = x
Inv ==
    /\\ x = 29
    /\\ (5^+ = 6 /\\ 5^* = 10 /\\ 5^# = 10)
    /\\ (-5 = -5 /\\ -.(5) = -5)
    /\\ ((2 (+) 3) = 7 /\\ (5 (-) 2) = 3 /\\ (3 (.) 4) = 12 /\\ (3 (/) 4) = 7 /\\ (5 (\\X) 2) = 3)
    /\\ M!^+(1) = 11
    /\\ M!-.(7) = -7
    /\\ Faded # \"r\"
====
",
        )
        .unwrap();
        run_case(
            "M13OpsMain",
            "m13_ok.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTANT Faded = Faded\n",
            0,
        );

        // Separate -. <- MyNeg from - <- MyMinus and ^+ <- MyPlus overrides.
        fs::write(
            dir.join("M13CfgOverride.tla"),
            "\
---- MODULE M13CfgOverride ----
EXTENDS Integers
VARIABLE x
a ^+ == a + 1
MyNeg(z) == z + 100
MyMinus(a, b) == a + b + 10
MyPlus(a) == a + 50
Init == x = 1
Next == x' = x
InvBoth == (-5 = 105) /\\ ((5 - 2) = 17) /\\ (5^+ = 55)
====
",
        )
        .unwrap();
        run_case(
            "M13CfgOverride",
            "m13_ovr.cfg",
            "INIT Init\nNEXT Next\nINVARIANT InvBoth\nCONSTANT\n -. <- MyNeg\n - <- MyMinus\n ^+ <- MyPlus\n",
            0,
        );

        // 2. Tuple binder mismatch / empty `<<>>` evaluation error in ASSUME (rc=10) & INVARIANT (rc=75).
        fs::write(
            dir.join("M13BadTupleAssume.tla"),
            "---- MODULE M13BadTupleAssume ----\nVARIABLE x\nASSUME \\E <<a, b>> \\in {<<1, 2, 3>>} : TRUE\nInit == x = 0\nNext == x' = x\n====\n",
        )
        .unwrap();
        run_case(
            "M13BadTupleAssume",
            "m13_bad_tup_assume.cfg",
            "INIT Init\nNEXT Next\n",
            10,
        );

        fs::write(
            dir.join("M13BadEmptyTupleAssume.tla"),
            "---- MODULE M13BadEmptyTupleAssume ----\nVARIABLE x\nASSUME \\E <<>> \\in {<<>>} : TRUE\nInit == x = 0\nNext == x' = x\n====\n",
        )
        .unwrap();
        run_case(
            "M13BadEmptyTupleAssume",
            "m13_bad_empty_assume.cfg",
            "INIT Init\nNEXT Next\n",
            10,
        );

        fs::write(
            dir.join("M13BadTupleInv.tla"),
            "---- MODULE M13BadTupleInv ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == \\E <<a, b>> \\in {<<1, 2, 3>>} : TRUE\n====\n",
        )
        .unwrap();
        run_case(
            "M13BadTupleInv",
            "m13_bad_tup_inv.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            75,
        );

        // 3. Unbounded CHOOSE evaluated without override fails cleanly (rc=10 in ASSUME, rc=75 in Init).
        fs::write(
            dir.join("M13EvalUnbAssume.tla"),
            "---- MODULE M13EvalUnbAssume ----\nVARIABLE x\nASSUME (CHOOSE c : c \\notin {1}) = 2\nInit == x = 0\nNext == x' = x\n====\n",
        )
        .unwrap();
        run_case(
            "M13EvalUnbAssume",
            "m13_unb_assume.cfg",
            "INIT Init\nNEXT Next\n",
            10,
        );

        fs::write(
            dir.join("M13EvalUnbInit.tla"),
            "---- MODULE M13EvalUnbInit ----\nVARIABLE x\nFaded == CHOOSE c : c \\notin {1}\nInit == x = Faded\nNext == x' = x\n====\n",
        )
        .unwrap();
        run_case(
            "M13EvalUnbInit",
            "m13_unb_init.cfg",
            "INIT Init\nNEXT Next\n",
            75,
        );

        // 4. Evaluated Real literal succeeds as exact rational in M2.1 (no panic).
        fs::write(
            dir.join("M13EvalReal.tla"),
            "---- MODULE M13EvalReal ----\nVARIABLE x\nInit == x = 1.5\nNext == x' = x\n====\n",
        )
        .unwrap();
        run_case(
            "M13EvalReal",
            "m13_real_init.cfg",
            "INIT Init\nNEXT Next\n",
            0,
        );

        // 5. 0-variable ASSUME-only spec (CarTalkPuzzle style): pass (rc=0) vs ASSUME false (rc=10) vs const INVARIANT false (rc=151).
        fs::write(
            dir.join("M13ZeroVarAssume.tla"),
            "---- MODULE M13ZeroVarAssume ----\nEXTENDS Naturals\nASSUME 2 + 2 = 4\nOkInv == 1 < 2\nBadInv == 1 > 2\n====\n",
        )
        .unwrap();
        run_case(
            "M13ZeroVarAssume",
            "m13_0var_ok.cfg",
            "INVARIANT OkInv\n",
            0,
        );
        run_case(
            "M13ZeroVarAssume",
            "m13_0var_badinv.cfg",
            "INVARIANT BadInv\n",
            151,
        );

        // 6. Iter 2 parity: `+`/`(+)` vs `-`/`(-)` precedence, `\o` precedence, TLCSet->TLCGet ordering, and .cfg canonical alias rejection.
        fs::write(
            dir.join("M13Iter2PrecAndTlcSet.tla"),
            "\
---- MODULE M13Iter2PrecAndTlcSet ----
EXTENDS Naturals, Sequences, TLC
VARIABLE x
a (+) b == <<1, a, b>>
a (-) b == <<2, a, b>>
a ++ b == <<1, a, b>>
a -- b == <<2, a, b>>
MyPlus(a, b) == <<1, a, b>>
MyMinus(a, b) == <<2, a, b>>
F(a, b) == a
ASSUME (1 (+) 2 (-) 3) = <<1, 1, <<2, 2, 3>>>>
ASSUME (1 ++ 2 -- 3) = <<1, 1, <<2, 2, 3>>>>
ASSUME (1 (+) <<2>> \\o <<3>>) = <<1, 1, <<2, 3>>>>
Init == x = 0 /\\ TLCSet(1, 42)
Next == x' = x
Inv == TLCGet(1) = 42
====
",
        )
        .unwrap();
        run_case(
            "M13Iter2PrecAndTlcSet",
            "m13_iter2_ok.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            0,
        );
        for (i, bad_sub) in [
            "(+) <- F",
            "(-) <- F",
            "(.) <- F",
            "(/) <- F",
            "(\\X) <- F",
            "<= <- F",
            "=< <- F",
            ">= <- F",
            "\\circ <- F",
        ]
        .iter()
        .enumerate()
        {
            run_case(
                "M13Iter2PrecAndTlcSet",
                &format!("m13_iter2_bad_alias_{i}.cfg"),
                &format!("INIT Init\nNEXT Next\nCONSTANT {bad_sub}\n"),
                151,
            );
        }

        fs::write(
            dir.join("M13Iter2AssumeTlcSet.tla"),
            "\
---- MODULE M13Iter2AssumeTlcSet ----
EXTENDS Naturals, TLC
VARIABLE x
ASSUME TLCSet(2, 99)
Init == x = 0
Next == x' = x
Inv == TLCGet(2) = 99
====
",
        )
        .unwrap();
        run_case(
            "M13Iter2AssumeTlcSet",
            "m13_iter2_assume_tlcset.cfg",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            0,
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m2_1_iter5_inline_spec_and_constraint_exit_parity() {
        let dir = temp_test_dir("m2_1_iter5_cli");
        fs::write(
            dir.join("Iter5Parity.tla"),
            "\
---- MODULE Iter5Parity ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
NextPlain == x' = x + 1
NextExitViol == IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x' = x + 1
NextTwoViolFirst == IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x' = x + 1
SpecViolFirst == Init /\\ [][IF x = 1 THEN (x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3) ELSE x < 10 /\\ x' = x + 1]_x
SpecExitViol == Init /\\ [][IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x < 10 /\\ x' = x + 1]_x
Inv == x < 2
C_pass == x >= 0
C_excl == x < 2
AC_pass == x' >= 0
AC_excl == x' < 2
====
",
        )
        .unwrap();
        let sp = Arc::new(load_module_graph(&dir, "Iter5Parity", &[]).unwrap());
        let ev = HirEvaluator::new(Arc::clone(&sp));
        let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));

        let cases = [
            (
                "inline_viol_first.cfg",
                "SPECIFICATION SpecViolFirst\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                12,
            ),
            (
                "inline_exit_viol.cfg",
                "SPECIFICATION SpecExitViol\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "c_exit_viol.cfg",
                "INIT Init\nNEXT NextExitViol\nINVARIANT Inv\nCONSTRAINT C_pass\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "ac_exit_viol.cfg",
                "INIT Init\nNEXT NextExitViol\nINVARIANT Inv\nACTION_CONSTRAINT AC_pass\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "c_excl_viol.cfg",
                "INIT Init\nNEXT NextPlain\nINVARIANT Inv\nCONSTRAINT C_excl\nCHECK_DEADLOCK FALSE\n",
                12,
            ),
            (
                "ac_excl_viol.cfg",
                "INIT Init\nNEXT NextPlain\nINVARIANT Inv\nACTION_CONSTRAINT AC_excl\nCHECK_DEADLOCK FALSE\n",
                12,
            ),
            (
                "c_two_viol_first.cfg",
                "INIT Init\nNEXT NextTwoViolFirst\nINVARIANT Inv\nCONSTRAINT C_pass\nCHECK_DEADLOCK FALSE\n",
                12,
            ),
        ];

        for (cfg_name, cfg_body, want) in cases {
            fs::write(dir.join(cfg_name), cfg_body).unwrap();
            let args = vec![
                "-config".to_owned(),
                dir.join(cfg_name).to_string_lossy().into_owned(),
                dir.join("Iter5Parity.tla").to_string_lossy().into_owned(),
            ];
            assert_eq!(run_with_args(&args, &sp, &ev), want, "{cfg_name} HIR");
            assert_eq!(
                run_with_args_fast(&args, &sp, &ev, &fb),
                want,
                "{cfg_name} Fast"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_1_cli_embedded_cfg_alias_type_terminal_and_cdot_parity() {
        let dir = temp_test_dir("m3_1_cli_parity");
        let spec_src = "\
---- MODULE M31Parity ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Next == (x < 6 /\\ x' = x + 1) \\cdot (x' = x + 1)
TypeOK == x \\in 0..6
Term == x = 6
SmallOnly == x <= 2
InvPass == x <= 6
InvNo6 == x < 6
InvFail == x < 4
AliasOk == [curr |-> x, nxt |-> x', lvl |-> TLCGet(\"level\")]
AliasBad == 42
BadTypeConst == x
====
---- CONFIG M31Parity ----
INIT Init
NEXT Next
TYPE TypeOK
TERMINAL Term
INVARIANT InvPass
====
";
        fs::write(dir.join("M31Parity.tla"), spec_src).unwrap();
        let sp = Arc::new(load_module_graph(&dir, "M31Parity", &[]).expect("compile M31Parity"));
        let ev = HirEvaluator::new(Arc::clone(&sp));
        let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));

        // Embedded -config M31Parity.tla parses INIT/NEXT/TYPE/TERMINAL and passes (TERMINAL suppresses deadlock at x = 6).
        let emb_args = vec![
            "-config".to_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&emb_args, &sp, &ev), 0);
        assert_eq!(run_with_args_fast(&emb_args, &sp, &ev, &fb), 0);

        // TYPE_CONSTRAINT SmallOnly prunes x = 4 from exploration so x = 6 is never reached (InvNo6 passes).
        fs::write(
            dir.join("tc_ok.cfg"),
            "INIT Init\nNEXT Next\nTYPE_CONSTRAINT SmallOnly\nINVARIANT InvNo6\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        let tc_ok_args = vec![
            "-config".to_owned(),
            dir.join("tc_ok.cfg").to_string_lossy().into_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&tc_ok_args, &sp, &ev), 0);
        assert_eq!(run_with_args_fast(&tc_ok_args, &sp, &ev, &fb), 0);

        // ALIAS with primed var returns exit 12 on invariant violation; non-record ALIAS overrides to exit 75.
        fs::write(
            dir.join("alias_ok.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT InvFail\nALIAS AliasOk\n",
        )
        .unwrap();
        let alias_ok_args = vec![
            "-config".to_owned(),
            dir.join("alias_ok.cfg").to_string_lossy().into_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&alias_ok_args, &sp, &ev), 12);
        assert_eq!(run_with_args_fast(&alias_ok_args, &sp, &ev, &fb), 12);

        fs::write(
            dir.join("alias_bad.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT InvFail\nALIAS AliasBad\n",
        )
        .unwrap();
        let alias_bad_args = vec![
            "-config".to_owned(),
            dir.join("alias_bad.cfg").to_string_lossy().into_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&alias_bad_args, &sp, &ev), 75);
        assert_eq!(run_with_args_fast(&alias_bad_args, &sp, &ev, &fb), 75);

        // Non-boolean TYPE_CONSTRAINT raises TypeError -> exit 75.
        fs::write(
            dir.join("bad_tc.cfg"),
            "INIT Init\nNEXT Next\nTYPE_CONSTRAINT BadTypeConst\n",
        )
        .unwrap();
        let bad_tc_args = vec![
            "-config".to_owned(),
            dir.join("bad_tc.cfg").to_string_lossy().into_owned(),
            dir.join("M31Parity.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&bad_tc_args, &sp, &ev), 75);
        assert_eq!(run_with_args_fast(&bad_tc_args, &sp, &ev, &fb), 75);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn m3_1_iter2_cli_reproducers_hir_and_fast_bridge() {
        let dir = temp_test_dir("m3_1_iter2_cli");
        fs::write(
            dir.join("EmptyAlias.tla"),
            "\
---- MODULE EmptyAlias ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 2 /\\ x' = x + 1
Safe == x < 2
AliasEmpty == [k \\in {} |-> 0]
AliasSeq == <<1>>
====
(* multiline
comment *) ---- CONFIG EmptyAlias ----
INIT Init
NEXT Next
INVARIANT Safe
ALIAS AliasEmpty
(* closing on footer
*) ====
",
        )
        .unwrap();
        let sp = Arc::new(load_module_graph(&dir, "EmptyAlias", &[]).expect("load EmptyAlias"));
        let ev = HirEvaluator::new(Arc::clone(&sp));
        let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));
        let emb_args = vec![
            "-config".to_owned(),
            dir.join("EmptyAlias.tla").to_string_lossy().into_owned(),
            dir.join("EmptyAlias.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&emb_args, &sp, &ev), 12);
        assert_eq!(run_with_args_fast(&emb_args, &sp, &ev, &fb), 12);

        fs::write(
            dir.join("bad_seq.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Safe\nALIAS AliasSeq\n",
        )
        .unwrap();
        let bad_args = vec![
            "-config".to_owned(),
            dir.join("bad_seq.cfg").to_string_lossy().into_owned(),
            dir.join("EmptyAlias.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(run_with_args(&bad_args, &sp, &ev), 75);
        assert_eq!(run_with_args_fast(&bad_args, &sp, &ev, &fb), 75);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_3_iter2_cli_remediations_hir_and_fast_bridge() {
        let dir = temp_test_dir("m3_3_iter2_cli");
        let suite_src = "\
---- MODULE M33Suite ----
EXTENDS Integers, Sequences, FiniteSets, Bags, TLC
VARIABLE x

InvSetFilterAll == Cardinality({i \\in 1..25 : i > 0}) = 25
InvUnion == Cardinality(UNION {{i : i \\in 1..10}, {i : i \\in 11..20}}) = 20
InvSubBag == Cardinality(SubBag((\"a\" :> 5) @@ (\"b\" :> 5))) = 36

Init0 == x = 0
NextId == x' = x
InvTrue == TRUE

InitFilterAll == x \\in {i \\in 1..25 : i > 0}
InitFilterSmall == x \\in {i \\in 1..25 : i <= 5}
InitUnion == x \\in UNION {{i : i \\in 1..10}, {i : i \\in 11..20}}
InitSubset == x \\in SUBSET (1..5)
InitFuncSet == x \\in [1..3 -> 1..3]
InitRecSet == x \\in [a : 1..5, b : 1..5]
InitCross == x \\in (1..5) \\X (1..5)
InitMapSmall == x \\in {i * 1 : i \\in 1..5}
InitLit20 == x \\in {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20}
InvLit20 == x \\in {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20} \\/ TRUE

InitCont == x = 0
NextCont == x < 2 /\\ x' = x + 1
InvCont == x # 1

NextUnbound == x' = CHOOSE y \\in {} : TRUE
NextTypeErr == x' = \"bad\" + 1
NextAssert == Assert(FALSE, \"boom\") /\\ x' = x

InitTerse ==
    /\\ PrintT(SUBSET (1..3))
    /\\ PrintT(SUBSET {1, 2})
    /\\ PrintT({1, 2} \\cup {3, 4})
    /\\ x = 0

InitTerseInf == PrintT([Nat -> {1, 2}]) /\\ x = 0
InvToStringAny == ToString(Any) = \"ANY\"

InitUser == PrintT(\"uf_init\") /\\ x = 0
NextUser == x < 2 /\\ PrintT(<<\"uf_next\", x>>) /\\ x' = x + 1
InvUser == PrintT(<<\"uf_inv\", x>>) /\\ x < 2

InitLasso == x = 0
NextLasso == x' = 1 - x
SpecLasso == InitLasso /\\ [][NextLasso]_x /\\ WF_x(NextLasso)
LiveLasso == []<>(x = 2)
====
";
        let tla_path = dir.join("M33Suite.tla");
        fs::write(&tla_path, suite_src).unwrap();
        let sp = Arc::new(load_module_graph(&dir, "M33Suite", &[]).expect("load M33Suite"));
        let ev = HirEvaluator::new(Arc::clone(&sp));
        let fb = MinimalFastBridge(HirEvaluator::new(Arc::clone(&sp)));

        let run_case = |cfg_name: &str, cfg_body: &str, extra: &[&str]| -> i32 {
            let cfg_p = dir.join(cfg_name);
            fs::write(&cfg_p, cfg_body).unwrap();
            let mut args: Vec<String> = extra.iter().map(|s| (*s).to_owned()).collect();
            args.push("-config".to_owned());
            args.push(cfg_p.to_string_lossy().into_owned());
            args.push(tla_path.to_string_lossy().into_owned());
            let r_hir = run_with_args(&args, &sp, &ev);
            let r_fast = run_with_args_fast(&args, &sp, &ev, &fb);
            assert_eq!(r_hir, r_fast, "HIR vs Fast mismatch for {cfg_name}");
            r_hir
        };

        // Finding #1: constant-level Inv respects -maxSetSize
        for inv in ["InvSetFilterAll", "InvUnion", "InvSubBag"] {
            assert_eq!(
                run_case(
                    &format!("{inv}.cfg"),
                    &format!("INIT Init0\nNEXT NextId\nINVARIANT {inv}\n"),
                    &["-maxSetSize", "17", "-deadlock"],
                ),
                75,
                "{inv}"
            );
        }

        // Finding #2: dynamic materializers enforce max(10, limit), literals & lazy sets do not
        assert_eq!(
            run_case(
                "max_sf_all.cfg",
                "INIT InitFilterAll\nNEXT NextId\n",
                &["-maxSetSize", "17", "-deadlock"]
            ),
            75
        );
        assert_eq!(
            run_case(
                "max_sf_small.cfg",
                "INIT InitFilterSmall\nNEXT NextId\n",
                &["-maxSetSize", "3", "-deadlock"]
            ),
            0
        );
        assert_eq!(
            run_case(
                "max_union.cfg",
                "INIT InitUnion\nNEXT NextId\n",
                &["-maxSetSize", "17", "-deadlock"]
            ),
            75
        );
        for (name, init_op) in [
            ("max_sub.cfg", "InitSubset"),
            ("max_fset.cfg", "InitFuncSet"),
            ("max_rset.cfg", "InitRecSet"),
            ("max_cross.cfg", "InitCross"),
            ("max_map_small.cfg", "InitMapSmall"),
            ("max_lit20.cfg", "InitLit20"),
        ] {
            assert_eq!(
                run_case(
                    name,
                    &format!("INIT {init_op}\nNEXT NextId\n"),
                    &["-maxSetSize", "3", "-deadlock"],
                ),
                0,
                "{name}"
            );
        }
        assert_eq!(
            run_case(
                "max_lit_inv.cfg",
                "INIT Init0\nNEXT NextId\nINVARIANT InvLit20\n",
                &["-maxSetSize", "17", "-deadlock"]
            ),
            0
        );

        // Finding #3: -continue & -dfid -continue deadlock -> 11
        assert_eq!(
            run_case(
                "cont_dead.cfg",
                "INIT InitCont\nNEXT NextCont\nINVARIANT InvCont\n",
                &["-continue"]
            ),
            11
        );
        assert_eq!(
            run_case(
                "dfid_cont_dead.cfg",
                "INIT InitCont\nNEXT NextCont\nINVARIANT InvCont\n",
                &["-dfid", "4", "-continue"]
            ),
            11
        );

        // Finding #4: NextUnbound -> 75; -simulate Next* -> 255
        assert_eq!(
            run_case("next_unbound.cfg", "INIT Init0\nNEXT NextUnbound\n", &[]),
            75
        );
        for next_op in ["NextUnbound", "NextTypeErr", "NextAssert"] {
            assert_eq!(
                run_case(
                    &format!("sim_{next_op}.cfg"),
                    &format!("INIT Init0\nNEXT {next_op}\n"),
                    &["-simulate", "num=2", "-depth", "3"],
                ),
                255,
                "{next_op}"
            );
        }

        // Finding #6: -terse / !terse
        let terse_log = dir.join("terse.log");
        assert_eq!(
            run_case(
                "terse_on.cfg",
                "INIT InitTerse\nNEXT NextId\n",
                &[
                    "-terse",
                    "-deadlock",
                    "-userFile",
                    &terse_log.to_string_lossy()
                ],
            ),
            0
        );
        let terse_out = fs::read_to_string(&terse_log).unwrap();
        assert_eq!(terse_out, "SUBSET 1..3\nSUBSET {1, 2}\n{1, 2, 3, 4}\n");
        assert_eq!(
            run_case(
                "terse_off_inf.cfg",
                "INIT InitTerseInf\nNEXT NextId\n",
                &["-deadlock"]
            ),
            75
        );
        assert_eq!(
            run_case(
                "tostring_any.cfg",
                "INIT Init0\nNEXT NextId\nINVARIANT InvToStringAny\n",
                &["-deadlock"]
            ),
            0
        );

        // Finding #5: SpecTEConst (CONSTANT N, undeclared model values {m1, m2}, CHECK_DEADLOCK FALSE) + SpecTELasso
        let const_tla = dir.join("M33Const.tla");
        fs::write(
            &const_tla,
            "---- MODULE M33Const ----\nEXTENDS Integers\nCONSTANT N, S\nVARIABLE y\nInit == y \\in S\nNext == y' = y\nInv == IF N = 2 THEN y \\notin S ELSE TRUE\n====\n",
        )
        .unwrap();
        let const_cfg = dir.join("M33Const.cfg");
        fs::write(
            &const_cfg,
            "CONSTANT N = 2\nCONSTANT S = {m1, m2}\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        let csp = Arc::new(load_module_graph(&dir, "M33Const", &[]).expect("load M33Const"));
        let cev = HirEvaluator::new(Arc::clone(&csp));
        assert_eq!(
            run_with_args(
                &[
                    "-generateSpecTE".to_owned(),
                    "-config".to_owned(),
                    const_cfg.to_string_lossy().into_owned(),
                    const_tla.to_string_lossy().into_owned(),
                ],
                &csp,
                &cev,
            ),
            12
        );
        let spec_te_tla = dir.join("SpecTE.tla");
        let spec_te_cfg = dir.join("SpecTE.cfg");
        let te_cfg_txt = fs::read_to_string(&spec_te_cfg).unwrap();
        assert!(te_cfg_txt.contains("CONSTANT N = 2"), "{te_cfg_txt}");
        assert!(te_cfg_txt.contains("CONSTANT S = {m1, m2}"), "{te_cfg_txt}");
        assert!(te_cfg_txt.contains("CONSTANT m1 = m1"), "{te_cfg_txt}");
        assert!(te_cfg_txt.contains("CHECK_DEADLOCK FALSE"), "{te_cfg_txt}");
        let te_sp = Arc::new(load_module_graph(&dir, "SpecTE", &[]).expect("load SpecTE"));
        let te_ev = HirEvaluator::new(Arc::clone(&te_sp));
        assert_eq!(
            run_with_args(
                &[
                    "-config".to_owned(),
                    spec_te_cfg.to_string_lossy().into_owned(),
                    spec_te_tla.to_string_lossy().into_owned(),
                ],
                &te_sp,
                &te_ev,
            ),
            12
        );

        // SpecTELasso: -generateSpecTE on liveness property produces re-checkable lasso SpecTE (exit 13)
        let lasso_cfg = dir.join("lasso_te.cfg");
        fs::write(&lasso_cfg, "SPECIFICATION SpecLasso\nPROPERTY LiveLasso\n").unwrap();
        assert_eq!(
            run_with_args(
                &[
                    "-generateSpecTE".to_owned(),
                    "-config".to_owned(),
                    lasso_cfg.to_string_lossy().into_owned(),
                    tla_path.to_string_lossy().into_owned(),
                ],
                &sp,
                &ev,
            ),
            13
        );
        let lasso_te_tla_txt = fs::read_to_string(&spec_te_tla).unwrap();
        let lasso_te_cfg_txt = fs::read_to_string(&spec_te_cfg).unwrap();
        assert!(
            lasso_te_cfg_txt.contains("PROPERTY LiveLasso"),
            "{lasso_te_cfg_txt}"
        );
        assert!(
            lasso_te_tla_txt.contains("_TETrace[Len(_TETrace)].x"),
            "{lasso_te_tla_txt}"
        );
        let lte_sp = Arc::new(load_module_graph(&dir, "SpecTE", &[]).expect("load lasso SpecTE"));
        let lte_ev = HirEvaluator::new(Arc::clone(&lte_sp));
        assert_eq!(
            run_with_args(
                &[
                    "-config".to_owned(),
                    spec_te_cfg.to_string_lossy().into_owned(),
                    spec_te_tla.to_string_lossy().into_owned(),
                ],
                &lte_sp,
                &lte_ev,
            ),
            13
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f6_iter10_extern_module_resolves_explicit_module_path_across_dirs() {
        let dir = temp_test_dir("ext_diff_dir");
        let dir_a = dir.join("root_dir");
        let dir_b = dir.join("ext_dir");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let ext_file = dir_b.join("ExtDiff.tla");
        fs::write(
            dir_a.join("RootExtDiff.tla"),
            "---- MODULE RootExtDiff ----\n\
             EXTENDS Integers, ExtDiff\n\
             VARIABLE x\n\
             Init == x = ExtOffset + 1\n\
             Next == x' = x\n\
             Inv == x = 42\n\
             ====\n",
        )
        .unwrap();
        fs::write(
            &ext_file,
            "---- MODULE ExtDiff ----\n\
             ExtOffset == 41\n\
             ====\n",
        )
        .unwrap();
        let cfg_file = dir_a.join("root.cfg");
        fs::write(&cfg_file, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();

        let stage = dir.join("stage");
        fs::create_dir_all(&stage).unwrap();
        fs::copy(dir_a.join("RootExtDiff.tla"), stage.join("RootExtDiff.tla")).unwrap();
        fs::copy(&ext_file, stage.join("ExtDiff.tla")).unwrap();
        let spec = Arc::new(
            load_module_graph(&stage, "RootExtDiff", &["ExtDiff"]).expect("compile staged graph"),
        );
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let cli_args = vec![
            "-config".to_owned(),
            cfg_file.to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            dir_a.join("RootExtDiff.tla").to_string_lossy().into_owned(),
        ];

        // Without --module path: fails cleanly with exit 150.
        let parsed_miss = parse_cli_args(&cli_args).unwrap();
        assert_eq!(super::run_with_parsed(parsed_miss, &spec, &eval), 150);

        // With explicit --module path pointing to dir_b/ExtDiff.tla: succeeds with exit 0.
        let parsed_ok = parse_cli_args(&cli_args).unwrap();
        assert_eq!(
            super::run_with_parsed_with_modules(parsed_ok, &spec, &eval, &[ext_file]),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f6_iter11_extern_module_transitive_extends_cli() {
        let dir = temp_test_dir("ext_transitive_cli");
        let dir_a = dir.join("dir_a");
        let dir_b = dir.join("dir_b");
        let dir_c = dir.join("dir_c");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::create_dir_all(&dir_c).unwrap();

        let helper_file = dir_c.join("HelperMod.tla");
        let ext_file = dir_b.join("ExtTrans.tla");
        let root_file = dir_a.join("RootTrans.tla");
        let cfg_file = dir_a.join("RootTrans.cfg");
        fs::write(
            &helper_file,
            "---- MODULE HelperMod ----\nEXTENDS Naturals\nHelperVal == 42\n====\n",
        )
        .unwrap();
        fs::write(
            &ext_file,
            "---- MODULE ExtTrans ----\nEXTENDS HelperMod\nExtVal == HelperVal\n====\n",
        )
        .unwrap();
        fs::write(
            &root_file,
            "---- MODULE RootTrans ----\nEXTENDS ExtTrans\nVARIABLE x\nInit == x = ExtVal\nNext == x' = x\nInv == x = 42\n====\n",
        )
        .unwrap();
        fs::write(&cfg_file, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();

        let stage = dir.join("stage");
        fs::create_dir_all(&stage).unwrap();
        fs::copy(&root_file, stage.join("RootTrans.tla")).unwrap();
        fs::copy(&ext_file, stage.join("ExtTrans.tla")).unwrap();
        let spec = Arc::new(
            load_module_graph(&stage, "RootTrans", &["ExtTrans"]).expect("compile staged graph"),
        );
        let eval = HirEvaluator::new(Arc::clone(&spec));
        let cli_args = vec![
            "-config".to_owned(),
            cfg_file.to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            root_file.to_string_lossy().into_owned(),
        ];

        let parsed = parse_cli_args(&cli_args).unwrap();
        assert_eq!(
            super::run_with_parsed_with_modules(parsed, &spec, &eval, &[helper_file, ext_file]),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
