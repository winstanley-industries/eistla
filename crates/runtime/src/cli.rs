//! TLC v1.7.4-compatible CLI parser, execution dispatcher, cluster hook, and
//! exit code / stdout output formatter (including `-tool` mode).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use eistla_ir::{
    CheckOutcome, ClusterConfig, EvalContext, RunConfig, RunMode, SpecEvaluator, Violation,
    format_trace,
};

use crate::bfs::run_bfs;
use crate::eval::RuntimeContext;
use crate::fast_bfs::run_fast_bfs;
use crate::fast_ctx::FastSpecEvaluator;
use crate::simulate::run_simulate;

/// Pluggable distributed BFS execution hook (implemented by `eistla_cluster`).
pub type ClusterHook = fn(&dyn SpecEvaluator, &dyn EvalContext, &RunConfig) -> CheckOutcome;

/// Parsed command-line arguments matching TLC flags plus cluster flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliArgs {
    pub config: Option<PathBuf>,
    pub workers: usize,
    pub check_deadlock: bool,
    pub mode: RunMode,
    pub seed: u64,
    pub fp_index: usize,
    pub lncheck: String,
    pub tool_mode: bool,
    pub cleanup: bool,
    pub metadir: Option<PathBuf>,
    pub cluster: Option<ClusterConfig>,
    pub module: String,
    pub module_path: PathBuf,
}

impl CliArgs {
    /// Converts parsed CLI flags into a [`RunConfig`].
    #[must_use]
    pub fn into_run_config(self) -> RunConfig {
        let work_dir = self
            .module_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let config_path = self
            .config
            .unwrap_or_else(|| work_dir.join(format!("{}.cfg", self.module)));
        RunConfig {
            mode: self.mode,
            workers: self.workers,
            seed: self.seed,
            fp_index: self.fp_index,
            check_deadlock: self.check_deadlock,
            tool_mode: self.tool_mode,
            lncheck: self.lncheck,
            cluster: self.cluster,
            work_dir,
            config_path,
            root_module: self.module,
        }
    }
}

/// Parses TLC-compatible CLI arguments into [`CliArgs`].
///
/// # Errors
///
/// Returns `(exit_code, message)` (exit code 151) if flags are invalid or
/// `<ModuleName>` is missing.
#[allow(clippy::too_many_lines)]
pub fn parse_cli_args(args: &[String]) -> Result<CliArgs, (i32, String)> {
    let mut config: Option<PathBuf> = None;
    let mut workers: usize = 1;
    let mut check_deadlock = true;
    let mut simulate = false;
    let mut sim_traces: usize = 1000;
    let mut sim_depth: usize = 100;
    let mut seed: u64 = 1;
    let mut fp_index: usize = 0;
    let mut lncheck = "default".to_owned();
    let mut tool_mode = false;
    let mut cleanup = false;
    let mut metadir: Option<PathBuf> = None;
    let mut cluster_nodes: Option<Vec<String>> = None;
    let mut node_id: usize = 0;
    let mut batch_size: usize = 256;
    let mut module_arg: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-config" => {
                let val = next_val(args, &mut i, "-config")?;
                config = Some(PathBuf::from(val));
            }
            "-workers" => {
                let val = next_val(args, &mut i, "-workers")?;
                workers = if val == "auto" {
                    std::thread::available_parallelism().map_or(1, usize::from)
                } else {
                    let parsed = val
                        .parse::<usize>()
                        .map_err(|_| (151, format!("Invalid -workers value: `{val}`")))?;
                    if parsed == 0 {
                        std::thread::available_parallelism().map_or(1, usize::from)
                    } else {
                        parsed
                    }
                };
            }
            "-deadlock" => {
                check_deadlock = false;
            }
            "-simulate" => {
                simulate = true;
                if let Some(next) = args.get(i + 1)
                    && (next.contains('=') && !next.starts_with('-'))
                {
                    i += 1;
                    for part in next.split(',') {
                        if let Some(num_str) = part.strip_prefix("num=") {
                            sim_traces = num_str.parse::<usize>().map_err(|_| {
                                (151, format!("Invalid -simulate num=: `{num_str}`"))
                            })?;
                        }
                    }
                }
            }
            "-depth" => {
                let val = next_val(args, &mut i, "-depth")?;
                sim_depth = val
                    .parse::<usize>()
                    .map_err(|_| (151, format!("Invalid -depth value: `{val}`")))?;
            }
            "-seed" => {
                let val = next_val(args, &mut i, "-seed")?;
                seed = if let Ok(u) = val.parse::<u64>() {
                    u
                } else if let Ok(s) = val.parse::<i64>() {
                    s.cast_unsigned()
                } else {
                    return Err((151, format!("Invalid -seed value: `{val}`")));
                };
            }
            "-fp" => {
                let val = next_val(args, &mut i, "-fp")?;
                fp_index = val
                    .parse::<usize>()
                    .map_err(|_| (151, format!("Invalid -fp value: `{val}`")))?;
            }
            "-lncheck" => {
                let val = next_val(args, &mut i, "-lncheck")?;
                match val {
                    "default" | "final" => val.clone_into(&mut lncheck),
                    _ => return Err((151, format!("Invalid -lncheck value: `{val}`"))),
                }
            }
            "-tool" => {
                tool_mode = true;
            }
            "-cleanup" => {
                cleanup = true;
            }
            "-metadir" => {
                let val = next_val(args, &mut i, "-metadir")?;
                metadir = Some(PathBuf::from(val));
            }
            "-nowarning" | "-terse" | "-gzip" => {}
            "--cluster-nodes" => {
                let val = next_val(args, &mut i, "--cluster-nodes")?;
                let nodes: Vec<String> = val
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                if nodes.is_empty() {
                    return Err((151, "--cluster-nodes must not be empty".to_owned()));
                }
                cluster_nodes = Some(nodes);
            }
            "--node-id" => {
                let val = next_val(args, &mut i, "--node-id")?;
                node_id = val
                    .parse::<usize>()
                    .map_err(|_| (151, format!("Invalid --node-id value: `{val}`")))?;
            }
            "--cluster-batch-size" => {
                let val = next_val(args, &mut i, "--cluster-batch-size")?;
                batch_size = val
                    .parse::<usize>()
                    .map_err(|_| (151, format!("Invalid --cluster-batch-size value: `{val}`")))?;
            }
            other if other.starts_with('-') => {
                return Err((151, format!("Unrecognized command-line option `{other}`")));
            }
            positional => {
                if module_arg.is_some() {
                    return Err((
                        151,
                        format!("Unexpected extra positional argument `{positional}`"),
                    ));
                }
                module_arg = Some(positional.to_owned());
            }
        }
        i += 1;
    }

    let Some(raw_module) = module_arg else {
        return Err((151, "Missing root TLA+ module name".to_owned()));
    };

    let module_path = PathBuf::from(&raw_module);
    let stem = module_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&raw_module);
    let module = stem.strip_suffix(".tla").unwrap_or(stem).to_owned();

    let cluster = match cluster_nodes {
        Some(nodes) => {
            if node_id >= nodes.len() {
                return Err((
                    151,
                    format!(
                        "--node-id {node_id} out of range for {} cluster nodes",
                        nodes.len()
                    ),
                ));
            }
            Some(ClusterConfig {
                nodes,
                node_id,
                batch_size: batch_size.max(1),
            })
        }
        None => None,
    };

    let mode = if simulate {
        RunMode::Simulate {
            traces: sim_traces,
            depth: sim_depth,
        }
    } else {
        RunMode::Check
    };

    Ok(CliArgs {
        config,
        workers,
        check_deadlock,
        mode,
        seed,
        fp_index,
        lncheck,
        tool_mode,
        cleanup,
        metadir,
        cluster,
        module,
        module_path,
    })
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, (i32, String)> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| (151, format!("Flag `{flag}` requires a value")))
}

/// Executes model checking or simulation (or distributed cluster hook when
/// `cfg.cluster.is_some()` and `cluster_hook.is_some()`).
#[must_use]
pub fn run_checker(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    cluster_hook: Option<ClusterHook>,
) -> CheckOutcome {
    if cfg.cluster.is_some()
        && let Some(hook) = cluster_hook
    {
        return hook(eval, ctx, cfg);
    }

    match cfg.mode {
        RunMode::Check => run_bfs(eval, ctx, cfg),
        RunMode::Simulate { .. } => run_simulate(eval, ctx, cfg),
    }
}

/// Executes model checking using the fast [`AVal`](eistla_ir::AVal) engine for single-node
/// BFS, falling back to `run_simulate` / distributed cluster hook as needed.
#[must_use]
pub fn run_checker_fast(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    ctx: &RuntimeContext,
    cfg: &RunConfig,
    cluster_hook: Option<ClusterHook>,
) -> CheckOutcome {
    if cfg.cluster.is_some()
        && let Some(hook) = cluster_hook
    {
        return hook(eval, ctx, cfg);
    }

    match cfg.mode {
        RunMode::Check => run_fast_bfs(eval, fast, ctx, cfg),
        RunMode::Simulate { .. } => run_simulate(eval, ctx, cfg),
    }
}

/// Formats a [`CheckOutcome`] into TLC v1.7.4 exit code and stdout text
/// (matching `-tool` formatting when `cfg.tool_mode` is `true`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_outcome_and_exit_code(
    outcome: &CheckOutcome,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
) -> (i32, String) {
    let spec = eval.spec();
    let intern = ctx.intern();
    let mut out = String::new();
    let tool = cfg.tool_mode;

    match outcome {
        CheckOutcome::Success(stats) => {
            match cfg.mode {
                RunMode::Check => {
                    emit_line(
                        &mut out,
                        tool,
                        2190,
                        0,
                        "Model checking completed. No error has been found.",
                    );
                    emit_line(
                        &mut out,
                        tool,
                        2200,
                        0,
                        &format!(
                            "{} states generated, {} distinct states found, {} states left on queue.",
                            stats.states_generated, stats.distinct_states, stats.queue_left
                        ),
                    );
                }
                RunMode::Simulate { .. } => {
                    emit_line(
                        &mut out,
                        tool,
                        2209,
                        0,
                        &format!("Progress: {} states checked.", stats.states_checked),
                    );
                }
            }
            (0, out)
        }
        CheckOutcome::ParseError(msg) => {
            emit_err_line(&mut out, tool, 2100, msg);
            (150, out)
        }
        CheckOutcome::ConfigError(msg) => {
            emit_err_line(&mut out, tool, 2101, msg);
            (151, out)
        }
        CheckOutcome::Violated(violation, stats) => {
            let code = match violation {
                Violation::AssumptionFalse { span } => {
                    let loc = span.format_tlc(&spec.module_names);
                    emit_err_line(&mut out, tool, 2102, &format!("Assumption {loc} is false."));
                    10
                }
                Violation::AssumptionEvalError { span, message } => {
                    let loc = span.format_tlc(&spec.module_names);
                    emit_err_line(
                        &mut out,
                        tool,
                        2103,
                        &format!("Evaluating assumption {loc} failed.\n{message}"),
                    );
                    10
                }
                Violation::Deadlock { trace } => {
                    emit_err_line(&mut out, tool, 2114, "Deadlock reached.");
                    append_trace(&mut out, tool, trace, spec, intern, None);
                    11
                }
                Violation::Invariant {
                    name,
                    in_init,
                    trace,
                } => {
                    let msg = if *in_init {
                        format!("Invariant {name} is violated by the initial state:")
                    } else {
                        format!("Invariant {name} is violated.")
                    };
                    emit_err_line(&mut out, tool, 2110, &msg);
                    append_trace(&mut out, tool, trace, spec, intern, None);
                    12
                }
                Violation::ActionProperty {
                    label,
                    in_init,
                    trace,
                    ..
                } => {
                    let msg = if *in_init {
                        format!("Property {label} is violated by the initial state:")
                    } else {
                        format!("Action property {label} is violated.")
                    };
                    emit_err_line(&mut out, tool, 2112, &msg);
                    append_trace(&mut out, tool, trace, spec, intern, None);
                    13
                }
                Violation::Temporal {
                    trace, loop_start, ..
                } => {
                    emit_err_line(&mut out, tool, 2113, "Temporal properties were violated.");
                    append_trace(&mut out, tool, trace, spec, intern, *loop_start);
                    13
                }
                Violation::AssertFailure {
                    exit_code,
                    message,
                    trace,
                    ..
                } => {
                    let normalized = if message.starts_with("The first argument of Assert") {
                        message.clone()
                    } else {
                        format!(
                            "The first argument of Assert evaluated to FALSE; the second argument was:\n{message}"
                        )
                    };
                    emit_err_line(&mut out, tool, 2150, &normalized);
                    if !trace.is_empty() {
                        append_trace(&mut out, tool, trace, spec, intern, None);
                    }
                    *exit_code
                }
                Violation::EvalFailure {
                    exit_code,
                    message,
                    trace,
                } => {
                    emit_err_line(&mut out, tool, 2151, message);
                    if !trace.is_empty() {
                        append_trace(&mut out, tool, trace, spec, intern, None);
                    }
                    *exit_code
                }
            };
            if matches!(cfg.mode, RunMode::Check) && stats.states_generated > 0 {
                emit_line(
                    &mut out,
                    tool,
                    2200,
                    0,
                    &format!(
                        "{} states generated, {} distinct states found, {} states left on queue.",
                        stats.states_generated, stats.distinct_states, stats.queue_left
                    ),
                );
            }
            (code, out)
        }
    }
}

/// Runs checker with pre-built evaluator/context/config, prints output, and
/// returns the TLC exit code.
#[must_use]
pub fn run_cli_with(
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    cluster_hook: Option<ClusterHook>,
) -> i32 {
    let outcome = run_checker(eval, ctx, cfg, cluster_hook);
    let (code, output) = format_outcome_and_exit_code(&outcome, eval, ctx, cfg);
    print!("{output}");
    code
}

/// Runs the fast AOT checker with pre-built evaluator/context/config, prints output,
/// and returns the TLC exit code.
#[must_use]
pub fn run_cli_with_fast(
    eval: &dyn SpecEvaluator,
    fast: &dyn FastSpecEvaluator,
    ctx: &RuntimeContext,
    cfg: &RunConfig,
    cluster_hook: Option<ClusterHook>,
) -> i32 {
    let outcome = run_checker_fast(eval, fast, ctx, cfg, cluster_hook);
    let (code, output) = format_outcome_and_exit_code(&outcome, eval, ctx, cfg);
    print!("{output}");
    code
}

/// Prints a parse (exit `150`) or config (exit `151`) error formatted in TLC
/// standard or `-tool` mode and returns its exit code.
#[must_use]
pub fn print_early_error(tool: bool, is_config: bool, msg: &str) -> i32 {
    let mut out = String::new();
    let (msg_code, exit_code) = if is_config { (2101, 151) } else { (2100, 150) };
    if !tool && !is_config && msg.starts_with("Cannot find source file for module ") {
        let _ = writeln!(out, "{msg}");
    } else {
        emit_err_line(&mut out, tool, msg_code, msg);
    }
    print!("{out}");
    exit_code
}

/// Prints a runtime evaluation error formatted in TLC standard or `-tool` mode
/// and returns exit `75`.
#[must_use]
pub fn print_eval_error(tool: bool, msg: &str) -> i32 {
    let mut out = String::new();
    emit_err_line(&mut out, tool, 2110, msg);
    print!("{out}");
    75
}

fn emit_line(out: &mut String, tool: bool, msg_code: u32, severity: u32, msg: &str) {
    if tool {
        let _ = writeln!(
            out,
            "@!@!@STARTMSG {msg_code}:{severity} @!@!@\n{msg}\n@!@!@ENDMSG {msg_code} @!@!@"
        );
    } else {
        let _ = writeln!(out, "{msg}");
    }
}

fn emit_err_line(out: &mut String, tool: bool, msg_code: u32, msg: &str) {
    if tool {
        let _ = writeln!(
            out,
            "@!@!@STARTMSG {msg_code}:1 @!@!@\n{msg}\n@!@!@ENDMSG {msg_code} @!@!@"
        );
    } else {
        let _ = writeln!(out, "Error: {msg}");
    }
}

fn append_trace(
    out: &mut String,
    tool: bool,
    trace: &[eistla_ir::TraceState],
    spec: &eistla_ir::CompiledSpec,
    intern: &eistla_ir::InternTable,
    loop_start: Option<usize>,
) {
    if trace.is_empty() {
        return;
    }
    emit_line(out, tool, 2120, 0, "The behavior up to this point is:");
    let body = format_trace(trace, &spec.vars, intern);
    out.push_str(&body);
    if let Some(idx) = loop_start {
        let num = idx + 1;
        emit_line(out, tool, 2121, 0, &format!("Back to state {num}:"));
    }
}
