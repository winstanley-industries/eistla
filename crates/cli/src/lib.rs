//! Shared CLI driver for compiled `tla_spec_binary` checkers
//! and the dynamic `eistla` interpreter.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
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
use eistla_sema::eval_extern_module;
use eistla_syntax::parse_cfg;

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
    run_with_parsed_inner(parsed, spec, eval, fast)
}

/// Runs the full CLI pipeline from already-parsed [`CliArgs`].
#[must_use]
pub fn run_with_parsed(parsed: CliArgs, spec: &Arc<CompiledSpec>, eval: &dyn SpecEvaluator) -> i32 {
    run_with_parsed_inner(parsed, spec, eval, None)
}

/// Runs the fast AOT CLI pipeline from already-parsed [`CliArgs`].
#[must_use]
pub fn run_with_parsed_fast(
    parsed: CliArgs,
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
) -> i32 {
    run_with_parsed_inner(parsed, spec, eval, Some(fast))
}

fn run_with_parsed_inner(
    parsed: CliArgs,
    spec: &Arc<CompiledSpec>,
    eval: &dyn SpecEvaluator,
    fast: Option<&dyn FastSpecEvaluator>,
) -> i32 {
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

    let cfg_src = match fs::read_to_string(&run_cfg.config_path) {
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
    let cfg = match parse_cfg(&cfg_src) {
        Ok(c) => c,
        Err(err) => {
            return print_early_error(tool, true, &format!("Config parse error: {err}"));
        }
    };

    let intern = seed_intern_from_spec(spec);
    let extern_by_name =
        match load_extern_modules(spec, &cfg, &run_cfg.work_dir, &intern, run_cfg.seed) {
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
        Some(f) => {
            if let Ok(fast_ctx) = FastEvalCtx::new(&ctx, f.static_shapes()) {
                let bridged = FastBackedSpecEvaluator::new(Arc::clone(spec), f, fast_ctx);
                run_cli_with_fast(
                    &bridged,
                    f,
                    &ctx,
                    &run_cfg,
                    Some(eistla_cluster::run_cluster),
                )
            } else {
                run_cli_with_fast(eval, f, &ctx, &run_cfg, Some(eistla_cluster::run_cluster))
            }
        }
        None => run_cli_with(eval, &ctx, &run_cfg, Some(eistla_cluster::run_cluster)),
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

fn load_extern_modules(
    spec: &Arc<CompiledSpec>,
    cfg: &CfgFile,
    work_dir: &Path,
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
        .filter(|b| matches!(b, ConstBinding::Assign { .. }))
        .cloned()
        .collect();
    let assign_cfg = CfgFile {
        constants: assign_only,
        ..CfgFile::default()
    };

    let hir_eval = HirEvaluator::new(Arc::clone(spec));
    for ext in &spec.extern_modules {
        let ext_path = work_dir.join(format!("{}.tla", ext.module_name));
        if !ext_path.exists() {
            return Err(StartupErr::Parse(format!(
                "Cannot find source file for module {} imported in module {}.",
                ext.module_name, spec.root_module
            )));
        }

        let defs = eval_extern_module(&ext_path, spec, intern)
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
                for tr in self.0.generate_next(ctx.runtime(), next_op, &cur_state)? {
                    let mut row = Vec::with_capacity(tr.state.0.len());
                    let mut changed = 0u128;
                    for (idx, val) in tr.state.0.iter().enumerate() {
                        let av = AVal::from_value(val, ctx.shapes(), bump)?;
                        if idx < 128 && !cur[idx].bitwise_eq(av) {
                            changed |= 1u128 << idx;
                        }
                        row.push(av);
                    }
                    if !emit(&row, changed, None, tr.span)? {
                        break;
                    }
                }
                Ok(())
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
            for tr in self.0.generate_next(ctx.runtime(), next_op, &cur_state)? {
                let row: Vec<AVal<'a>> = tr
                    .state
                    .0
                    .iter()
                    .map(|v| AVal::from_value(v, ctx.shapes(), bump))
                    .collect::<EvalResult<_>>()?;
                if !emit(&row, 0, None, tr.span)? {
                    break;
                }
            }
            Ok(())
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
}
