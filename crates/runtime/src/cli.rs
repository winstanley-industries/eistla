//! TLC v1.7.4-compatible CLI parser, execution dispatcher, cluster hook, and
//! exit code / stdout output formatter (including `-tool` mode).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use eistla_ir::{
    AtomId, CfgValue, CheckOutcome, CheckStats, ClusterConfig, CompiledSpec, ConstBinding,
    DumpConfig, EvalContext, EvalError, EvalErrorKind, EvalResult, InternTable, LazySet, OpId,
    RunConfig, RunMode, Span, SpecEvaluator, SpecTeConfig, TlcActionInfo, TlcRunMeta,
    TlcRunMetaGuard, TlcScopeGuard, TlcScopeState, TlcTraceGuard, TlcTraceProvider, TraceState,
    Value, Violation,
};

use crate::bfs::run_bfs;
use crate::eval::RuntimeContext;
use crate::fast_bfs::run_fast_bfs;
use crate::fast_ctx::FastSpecEvaluator;
use crate::simulate::run_simulate;

/// Pluggable distributed BFS execution hook (implemented by `eistla_cluster`).
pub type ClusterHook = fn(&dyn SpecEvaluator, &dyn EvalContext, &RunConfig) -> CheckOutcome;

/// Pluggable fast AOT distributed BFS execution hook (for M4.2 `eistla_cluster` AOT parity).
pub type FastClusterHook =
    fn(&dyn SpecEvaluator, &dyn FastSpecEvaluator, &RuntimeContext, &RunConfig) -> CheckOutcome;

/// Arity classification for shared TLC CLI flags across runtime and wrapper parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlcFlagArity {
    /// Takes no argument.
    Zero,
    /// Requires one following value argument.
    One,
    /// Optional `"nomonolith"` argument (`-generateSpecTE`).
    OptionalNomonolith,
    /// Optional `num=...,file=...` argument (`-simulate`).
    OptionalSimulate,
    /// Takes `dot[,opts] <file>` or `<file>` (`-dump`).
    Dump,
}

/// Entry in [`TLC_CLI_FLAGS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlcFlagSpec {
    pub flag: &'static str,
    pub arity: TlcFlagArity,
}

/// Authoritative TLC/Eistla CLI flag table shared between `parse_cli_args` and `eistla check`.
pub const TLC_CLI_FLAGS: &[TlcFlagSpec] = &[
    TlcFlagSpec {
        flag: "-h",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-help",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "--help",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-deadlock",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-modelcheck",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-noGenerateSpecTE",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-waitForCheckpoint",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-gzip",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-nowarning",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-terse",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-debug",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-difftrace",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-continue",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-view",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-tool",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-cleanup",
        arity: TlcFlagArity::Zero,
    },
    TlcFlagSpec {
        flag: "-config",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-workers",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-depth",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-seed",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-aril",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-fp",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-fpmem",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-fpbits",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-maxSetSize",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-dfid",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-coverage",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-checkpoint",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-recover",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-userFile",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-lncheck",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-metadir",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "--cluster-nodes",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "--node-id",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "--cluster-batch-size",
        arity: TlcFlagArity::One,
    },
    TlcFlagSpec {
        flag: "-generateSpecTE",
        arity: TlcFlagArity::OptionalNomonolith,
    },
    TlcFlagSpec {
        flag: "-simulate",
        arity: TlcFlagArity::OptionalSimulate,
    },
    TlcFlagSpec {
        flag: "-dump",
        arity: TlcFlagArity::Dump,
    },
];

/// Returns `true` iff `s` is TLC's `-dump dot` / `dot,<opts>` mode token (not e.g. `dot.txt`).
#[must_use]
pub fn is_dump_dot_opt(s: &str) -> bool {
    s == "dot" || s.starts_with("dot,")
}

/// Returns `true` iff `s` is `-simulate`'s optional key-value argument (`num=...,file=...`).
#[must_use]
pub fn is_simulate_opt(s: &str) -> bool {
    !s.starts_with('-') && s.contains('=')
}

/// Computes the number of extra value tokens consumed by the TLC flag at `args[idx]`.
#[must_use]
pub fn tlc_flag_extra_args(args: &[String], idx: usize) -> usize {
    let Some(flag) = args.get(idx).map(String::as_str) else {
        return 0;
    };
    let Some(spec) = TLC_CLI_FLAGS.iter().find(|entry| entry.flag == flag) else {
        return 0;
    };
    match spec.arity {
        TlcFlagArity::Zero => 0,
        TlcFlagArity::One => usize::from(args.get(idx + 1).is_some()),
        TlcFlagArity::OptionalNomonolith => {
            usize::from(args.get(idx + 1).is_some_and(|next| next == "nomonolith"))
        }
        TlcFlagArity::OptionalSimulate => {
            usize::from(args.get(idx + 1).is_some_and(|next| is_simulate_opt(next)))
        }
        TlcFlagArity::Dump => {
            if args.get(idx + 1).is_some_and(|next| is_dump_dot_opt(next))
                && args.get(idx + 2).is_some()
            {
                2
            } else {
                usize::from(args.get(idx + 1).is_some())
            }
        }
    }
}

/// Parsed command-line arguments matching TLC flags plus cluster flags.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CliArgs {
    pub help: bool,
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
    pub dfid_max: Option<usize>,
    pub fpmem: Option<f64>,
    pub fpbits: u8,
    pub max_set_size: usize,
    pub user_file: Option<PathBuf>,
    pub generate_spec_te: Option<SpecTeConfig>,
    pub aril: i64,
    pub simulate_file: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            help: false,
            config: None,
            workers: 1,
            check_deadlock: true,
            mode: RunMode::Check,
            seed: 1,
            fp_index: 1,
            lncheck: "default".to_owned(),
            tool_mode: false,
            cleanup: false,
            metadir: None,
            cluster: None,
            module: String::new(),
            module_path: PathBuf::new(),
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

impl CliArgs {
    /// Converts parsed CLI flags into a [`RunConfig`].
    #[must_use]
    pub fn into_run_config(self) -> RunConfig {
        let work_dir = self
            .module_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let config_path = if let Some(cfg) = self.config {
            if cfg.is_relative() && !cfg.exists() {
                let candidate = work_dir.join(&cfg);
                if candidate.exists() { candidate } else { cfg }
            } else {
                cfg
            }
        } else {
            let default_cfg = work_dir.join(format!("{}.cfg", self.module));
            if default_cfg.exists() {
                default_cfg
            } else {
                let tla_candidate = if self.module_path.is_file() {
                    self.module_path
                } else {
                    work_dir.join(format!("{}.tla", self.module))
                };
                if tla_candidate.is_file()
                    && std::fs::read_to_string(&tla_candidate)
                        .is_ok_and(|src| has_embedded_cfg_block(&src))
                {
                    tla_candidate
                } else {
                    default_cfg
                }
            }
        };
        let effective_metadir = self
            .metadir
            .clone()
            .unwrap_or_else(|| work_dir.join("states"));
        let dump = self.dump.map(|mut d| {
            let s = d.path.to_string_lossy();
            if s.contains("${metadir}") {
                let rep = s.replace("${metadir}", &effective_metadir.to_string_lossy());
                d.path = PathBuf::from(rep);
            }
            d
        });
        RunConfig {
            mode: self.mode,
            workers: self.workers,
            seed: self.seed,
            fp_index: self.fp_index,
            check_deadlock: self.check_deadlock,
            tool_mode: self.tool_mode || self.generate_spec_te.is_some(),
            lncheck: self.lncheck,
            cluster: self.cluster,
            work_dir,
            config_path,
            root_module: self.module,
            continue_on_error: self.continue_on_error,
            difftrace: self.difftrace,
            use_view: self.use_view,
            terse: self.terse,
            debug: self.debug,
            nowarning: self.nowarning,
            coverage_mins: self.coverage_mins,
            dump,
            checkpoint_mins: self.checkpoint_mins,
            recover_dir: self.recover_dir,
            metadir: self.metadir,
            cleanup: self.cleanup,
            dfid_max: self.dfid_max,
            fpmem: self.fpmem,
            fpbits: self.fpbits,
            max_set_size: self.max_set_size,
            user_file: self.user_file,
            generate_spec_te: self.generate_spec_te,
            aril: self.aril,
            simulate_file: self.simulate_file,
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
    let mut simulate_file: Option<PathBuf> = None;
    let mut seed: u64 = 1;
    let mut aril: i64 = 0;
    let mut fp_index: usize = 1;
    let mut fpmem: Option<f64> = None;
    let mut fpbits: u8 = 1;
    let mut lncheck = "default".to_owned();
    let mut tool_mode = false;
    let mut cleanup = false;
    let mut metadir: Option<PathBuf> = None;
    let mut continue_on_error = false;
    let mut difftrace = false;
    let mut use_view = false;
    let mut terse = false;
    let mut debug = false;
    let mut nowarning = false;
    let mut coverage_mins: Option<usize> = None;
    let mut dump: Option<DumpConfig> = None;
    let mut checkpoint_mins: Option<usize> = None;
    let mut recover_dir: Option<PathBuf> = None;
    let mut dfid_max: Option<usize> = None;
    let mut max_set_size: usize = 1_000_000;
    let mut user_file: Option<PathBuf> = None;
    let mut generate_spec_te: Option<SpecTeConfig> = None;
    let mut cluster_nodes: Option<Vec<String>> = None;
    let mut node_id: usize = 0;
    let mut batch_size: usize = 256;
    let mut module_arg: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "-help" | "--help" => {
                return Ok(CliArgs {
                    help: true,
                    ..CliArgs::default()
                });
            }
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
            "-modelcheck" | "-noGenerateSpecTE" | "-waitForCheckpoint" | "-gzip" => {}
            "-nowarning" => {
                nowarning = true;
            }
            "-terse" => {
                terse = true;
            }
            "-debug" => {
                debug = true;
            }
            "-difftrace" => {
                difftrace = true;
            }
            "-continue" => {
                continue_on_error = true;
            }
            "-view" => {
                use_view = true;
            }
            "-generateSpecTE" => {
                let mut nomonolith = false;
                if let Some(next) = args.get(i + 1)
                    && next == "nomonolith"
                {
                    i += 1;
                    nomonolith = true;
                }
                generate_spec_te = Some(SpecTeConfig { nomonolith });
                tool_mode = true;
            }
            "-simulate" => {
                simulate = true;
                if let Some(next) = args.get(i + 1)
                    && is_simulate_opt(next)
                {
                    i += 1;
                    for part in next.split(',') {
                        if let Some(num_str) = part.strip_prefix("num=") {
                            sim_traces = num_str.parse::<usize>().map_err(|_| {
                                (151, format!("Invalid -simulate num=: `{num_str}`"))
                            })?;
                        } else if let Some(file_str) = part.strip_prefix("file=") {
                            if file_str.is_empty() {
                                return Err((
                                    151,
                                    "Invalid -simulate file=: empty path".to_owned(),
                                ));
                            }
                            simulate_file = Some(PathBuf::from(file_str));
                        } else {
                            return Err((151, format!("Invalid -simulate option: `{part}`")));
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
            "-aril" => {
                let val = next_val(args, &mut i, "-aril")?;
                aril = val
                    .parse::<i64>()
                    .map_err(|_| (151, format!("Invalid -aril value: `{val}`")))?;
            }
            "-fp" => {
                let val = next_val(args, &mut i, "-fp")?;
                fp_index = val
                    .parse::<usize>()
                    .map_err(|_| (151, format!("Invalid -fp value: `{val}`")))?;
            }
            "-fpmem" => {
                let val = next_val(args, &mut i, "-fpmem")?;
                let parsed = val
                    .parse::<f64>()
                    .map_err(|_| (151, format!("Invalid -fpmem value: `{val}`")))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err((151, format!("Invalid -fpmem value: `{val}`")));
                }
                fpmem = Some(parsed);
            }
            "-fpbits" => {
                let val = next_val(args, &mut i, "-fpbits")?;
                let parsed = val
                    .parse::<i32>()
                    .map_err(|_| (151, format!("Invalid -fpbits value: `{val}`")))?;
                if !(0..=30).contains(&parsed) {
                    return Err((151, format!("-fpbits must be in 0..=30, got `{val}`")));
                }
                fpbits = u8::try_from(parsed).unwrap_or(1);
            }
            "-maxSetSize" => {
                let val = next_val(args, &mut i, "-maxSetSize")?;
                let parsed = val
                    .parse::<i64>()
                    .map_err(|_| (151, format!("Invalid -maxSetSize value: `{val}`")))?;
                if !(1..=i64::from(i32::MAX)).contains(&parsed) {
                    return Err((
                        151,
                        format!("-maxSetSize must be in 1..={}, got `{val}`", i32::MAX),
                    ));
                }
                max_set_size = usize::try_from(parsed).unwrap_or(1_000_000);
            }
            "-dfid" => {
                let val = next_val(args, &mut i, "-dfid")?;
                let parsed = val
                    .parse::<i64>()
                    .map_err(|_| (151, format!("Invalid -dfid value: `{val}`")))?;
                if parsed < 0 {
                    return Err((151, format!("Invalid -dfid value: `{val}`")));
                }
                dfid_max = Some(usize::try_from(parsed).unwrap_or(usize::MAX));
            }
            "-coverage" => {
                let val = next_val(args, &mut i, "-coverage")?;
                let parsed = val
                    .parse::<i64>()
                    .map_err(|_| (151, format!("Invalid -coverage value: `{val}`")))?;
                if parsed < 0 {
                    return Err((151, format!("Invalid -coverage value: `{val}`")));
                }
                coverage_mins = Some(usize::try_from(parsed).unwrap_or(usize::MAX));
            }
            "-checkpoint" => {
                let val = next_val(args, &mut i, "-checkpoint")?;
                let parsed = val
                    .parse::<i64>()
                    .map_err(|_| (151, format!("Invalid -checkpoint value: `{val}`")))?;
                if parsed < 0 {
                    return Err((151, format!("Invalid -checkpoint value: `{val}`")));
                }
                checkpoint_mins = Some(usize::try_from(parsed).unwrap_or(usize::MAX));
            }
            "-recover" => {
                let val = next_val(args, &mut i, "-recover")?;
                recover_dir = Some(PathBuf::from(val));
            }
            "-userFile" => {
                let val = next_val(args, &mut i, "-userFile")?;
                user_file = Some(PathBuf::from(val));
            }
            "-dump" => {
                let first = next_val(args, &mut i, "-dump")?;
                let (is_dot, action_labels, colorize, snapshot, raw_path) =
                    if is_dump_dot_opt(first) && args.get(i + 1).is_some() {
                        let lower = first.to_ascii_lowercase();
                        let action_labels = lower.contains("actionlabels");
                        let colorize = lower.contains("colorize");
                        let snapshot = lower.contains("snapshot");
                        let file_arg = next_val(args, &mut i, "-dump dot")?;
                        (true, action_labels, colorize, snapshot, file_arg)
                    } else {
                        (false, false, false, false, first)
                    };
                let suffix = if is_dot { ".dot" } else { ".dump" };
                let final_name = if raw_path.ends_with(suffix) {
                    raw_path.to_owned()
                } else {
                    format!("{raw_path}{suffix}")
                };
                dump = Some(DumpConfig {
                    path: PathBuf::from(final_name),
                    is_dot,
                    action_labels,
                    colorize,
                    snapshot,
                });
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
        help: false,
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
        continue_on_error,
        difftrace,
        use_view,
        terse,
        debug,
        nowarning,
        coverage_mins,
        dump,
        checkpoint_mins,
        recover_dir,
        dfid_max,
        fpmem,
        fpbits,
        max_set_size,
        user_file,
        generate_spec_te,
        aril,
        simulate_file,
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
    fast_cluster_hook: Option<FastClusterHook>,
) -> CheckOutcome {
    if cfg.cluster.is_some() {
        if let Some(hook) = fast_cluster_hook {
            return hook(eval, fast, ctx, cfg);
        }
        if let Some(hook) = cluster_hook {
            return hook(eval, ctx, cfg);
        }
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
    let effective_deadlock = cfg.check_deadlock && ctx.cfg().check_deadlock.unwrap_or(true);
    let _meta_guard = TlcRunMetaGuard::push(TlcRunMeta::from_run_config(cfg, effective_deadlock));

    if cfg.debug {
        emit_line(
            &mut out,
            tool,
            1000,
            0,
            &format!("TLC arguments: {}", cfg.root_module),
        );
    }
    if cfg.generate_spec_te.is_some() {
        emit_line(
            &mut out,
            tool,
            1000,
            0,
            "Will generate a SpecTE file pair if error states are encountered.",
        );
    }

    match outcome {
        CheckOutcome::Success(stats) => {
            if let Some((examined, queue)) = stats.recovered {
                emit_line(
                    &mut out,
                    tool,
                    2189,
                    0,
                    &format!(
                        "Recovery completed. {examined} states examined. {queue} states on queue."
                    ),
                );
            }
            match cfg.mode {
                RunMode::Check => {
                    emit_coverage(&mut out, tool, cfg, stats);
                    emit_line(
                        &mut out,
                        tool,
                        2193,
                        0,
                        "Model checking completed. No error has been found.",
                    );
                    emit_stats_line(&mut out, tool, cfg, stats);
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
        CheckOutcome::CompletedWithViolations(violations, stats) => {
            if let Some((examined, queue)) = stats.recovered {
                emit_line(
                    &mut out,
                    tool,
                    2189,
                    0,
                    &format!(
                        "Recovery completed. {examined} states examined. {queue} states on queue."
                    ),
                );
            }
            let mut fatal_code: Option<i32> = None;
            for violation in violations {
                let is_fatal = matches!(
                    violation,
                    Violation::Temporal { .. }
                        | Violation::EvalFailure { .. }
                        | Violation::AssertFailure { .. }
                        | Violation::Deadlock { .. }
                        | Violation::AssumptionFalse { .. }
                        | Violation::AssumptionEvalError { .. }
                );
                let code = format_violation(
                    &mut out, tool, violation, eval, ctx, cfg, spec, intern, stats,
                );
                if is_fatal && fatal_code.is_none() {
                    fatal_code = Some(code);
                }
            }
            emit_coverage(&mut out, tool, cfg, stats);
            if let Some(code) = fatal_code {
                emit_stats_line(&mut out, tool, cfg, stats);
                (code, out)
            } else {
                emit_line(
                    &mut out,
                    tool,
                    2193,
                    0,
                    "Model checking completed. No error has been found.",
                );
                emit_stats_line(&mut out, tool, cfg, stats);
                (0, out)
            }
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
            if let Some((examined, queue)) = stats.recovered {
                emit_line(
                    &mut out,
                    tool,
                    2189,
                    0,
                    &format!(
                        "Recovery completed. {examined} states examined. {queue} states on queue."
                    ),
                );
            }
            let code = format_violation(
                &mut out, tool, violation, eval, ctx, cfg, spec, intern, stats,
            );
            if matches!(cfg.mode, RunMode::Check) && stats.states_generated > 0 {
                emit_coverage(&mut out, tool, cfg, stats);
                emit_stats_line(&mut out, tool, cfg, stats);
            }
            (code, out)
        }
        CheckOutcome::ViolatedWithPrior(prior, violation, stats) => {
            if let Some((examined, queue)) = stats.recovered {
                emit_line(
                    &mut out,
                    tool,
                    2189,
                    0,
                    &format!(
                        "Recovery completed. {examined} states examined. {queue} states on queue."
                    ),
                );
            }
            for v in prior {
                let _ = format_violation(&mut out, tool, v, eval, ctx, cfg, spec, intern, stats);
            }
            let code = format_violation(
                &mut out, tool, violation, eval, ctx, cfg, spec, intern, stats,
            );
            if matches!(cfg.mode, RunMode::Check) && stats.states_generated > 0 {
                emit_coverage(&mut out, tool, cfg, stats);
                emit_stats_line(&mut out, tool, cfg, stats);
            }
            (code, out)
        }
    }
}

fn emit_coverage(out: &mut String, tool: bool, cfg: &RunConfig, stats: &CheckStats) {
    if cfg.coverage_mins.is_none() {
        return;
    }
    emit_line(
        out,
        tool,
        2201,
        0,
        "The coverage statistics at 2026-11-29 00:00:00",
    );
    if let Some(ref cov) = stats.coverage {
        for entry in &cov.entries {
            let loc = entry.location.as_deref().unwrap_or("line 0, col 0");
            emit_line(
                out,
                tool,
                2772,
                0,
                &format!(
                    "<{} {}>: {}:{}",
                    entry.name, loc, entry.generated, entry.distinct
                ),
            );
        }
    }
    emit_line(out, tool, 2202, 0, "End of statistics.");
}

fn emit_stats_line(out: &mut String, tool: bool, cfg: &RunConfig, stats: &CheckStats) {
    if stats.dfid_mode || cfg.dfid_max.is_some() {
        emit_line(
            out,
            tool,
            2199,
            0,
            &format!(
                "{} states generated, {} distinct states found.",
                stats.states_generated, stats.distinct_states
            ),
        );
    } else {
        emit_line(
            out,
            tool,
            2199,
            0,
            &format!(
                "{} states generated, {} distinct states found, {} states left on queue.",
                stats.states_generated, stats.distinct_states, stats.queue_left
            ),
        );
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn format_violation(
    out: &mut String,
    tool: bool,
    violation: &Violation,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    spec: &CompiledSpec,
    intern: &InternTable,
    stats: &CheckStats,
) -> i32 {
    let mut trace_for_te: Option<&[TraceState]> = None;
    let mut te_loop_start: Option<usize> = None;
    let code = match violation {
        Violation::AssumptionFalse { span } => {
            let loc = span.format_tlc(&spec.module_names);
            emit_err_line(out, tool, 2104, &format!("Assumption {loc} is false."));
            10
        }
        Violation::AssumptionEvalError { span, message } => {
            let loc = span.format_tlc(&spec.module_names);
            emit_err_line(
                out,
                tool,
                2105,
                &format!("Evaluating assumption {loc} failed.\n{message}"),
            );
            10
        }
        Violation::Deadlock { trace } => {
            trace_for_te = Some(trace);
            emit_err_line(out, tool, 2114, "Deadlock reached.");
            append_trace(
                out, tool, false, trace, spec, intern, None, None, eval, ctx, cfg, stats,
            )
            .unwrap_or(11)
        }
        Violation::Invariant {
            name,
            in_init,
            trace,
        } => {
            trace_for_te = Some(trace);
            if tool && *in_init && !trace.is_empty() {
                let alias_op = ctx
                    .cfg()
                    .alias
                    .as_deref()
                    .and_then(|n| spec.find_op(n).map(|d| ctx.resolve_op(d.id)));
                let view_op = if cfg.use_view {
                    ctx.cfg()
                        .view
                        .as_deref()
                        .and_then(|n| spec.find_op(n).map(|d| ctx.resolve_op(d.id)))
                } else {
                    None
                };
                match format_trace_step_body(
                    out, true, 0, trace, spec, intern, None, None, alias_op, view_op, eval, ctx,
                    cfg, stats,
                ) {
                    Ok(body) => {
                        let trimmed = body.trim_end_matches('\n');
                        let msg = if trimmed.is_empty() {
                            format!("Invariant {name} is violated by the initial state:")
                        } else {
                            format!("Invariant {name} is violated by the initial state:\n{trimmed}")
                        };
                        emit_err_line(out, true, 2107, &msg);
                        12
                    }
                    Err(code) => code,
                }
            } else {
                let msg = if *in_init {
                    format!("Invariant {name} is violated by the initial state:")
                } else {
                    format!("Invariant {name} is violated.")
                };
                let code = if *in_init { 2107 } else { 2110 };
                emit_err_line(out, tool, code, &msg);
                append_trace(
                    out, tool, false, trace, spec, intern, None, None, eval, ctx, cfg, stats,
                )
                .unwrap_or(12)
            }
        }
        Violation::ActionProperty {
            label,
            in_init,
            trace,
            ..
        } => {
            trace_for_te = Some(trace);
            let msg = if *in_init {
                format!("Property {label} is violated by the initial state:")
            } else {
                format!("Action property {label} is violated.")
            };
            let code = if *in_init { 2108 } else { 2112 };
            emit_err_line(out, tool, code, &msg);
            append_trace(
                out, tool, false, trace, spec, intern, None, None, eval, ctx, cfg, stats,
            )
            .unwrap_or(13)
        }
        Violation::Temporal {
            trace,
            loop_start,
            loop_action_label,
            ..
        } => {
            trace_for_te = Some(trace);
            te_loop_start = *loop_start;
            emit_err_line(out, tool, 2116, "Temporal properties were violated.");
            append_trace(
                out,
                tool,
                true,
                trace,
                spec,
                intern,
                *loop_start,
                loop_action_label.as_deref(),
                eval,
                ctx,
                cfg,
                stats,
            )
            .unwrap_or(13)
        }
        Violation::AssertFailure {
            exit_code,
            message,
            trace,
            ..
        } => {
            if !trace.is_empty() {
                trace_for_te = Some(trace);
            }
            let normalized = if message.starts_with("The first argument of Assert") {
                message.clone()
            } else {
                format!(
                    "The first argument of Assert evaluated to FALSE; the second argument was:\n{message}"
                )
            };
            emit_err_line(out, tool, 2132, &normalized);
            if !trace.is_empty()
                && let Some(ov) = append_trace(
                    out, tool, false, trace, spec, intern, None, None, eval, ctx, cfg, stats,
                )
            {
                ov
            } else {
                *exit_code
            }
        }
        Violation::EvalFailure {
            exit_code,
            message,
            trace,
        } => {
            if !trace.is_empty() {
                trace_for_te = Some(trace);
            }
            emit_err_line(out, tool, 2151, message);
            if !trace.is_empty()
                && let Some(ov) = append_trace(
                    out, tool, false, trace, spec, intern, None, None, eval, ctx, cfg, stats,
                )
            {
                ov
            } else {
                *exit_code
            }
        }
    };
    if cfg.generate_spec_te.is_some()
        && cfg.cluster.as_ref().is_none_or(|c| c.node_id == 0)
        && let Some(tr) = trace_for_te
        && !tr.is_empty()
        && let Ok((tla_name, cfg_name)) =
            write_spec_te_files(cfg, spec, ctx, intern, tr, te_loop_start)
    {
        emit_line(
            out,
            tool,
            1000,
            0,
            &format!("The file {tla_name} has been created."),
        );
        emit_line(
            out,
            tool,
            1000,
            0,
            &format!("The file {cfg_name} has been created."),
        );
    }
    code
}

fn collect_undeclared_atoms(
    val: &Value,
    intern: &InternTable,
    spec: &CompiledSpec,
    out: &mut BTreeSet<String>,
) {
    let insert_atom = |aid: AtomId, out: &mut BTreeSet<String>| {
        let name = intern.get_atom(aid);
        if !spec.constants.iter().any(|c| c.name == name)
            && !spec.ops.iter().any(|o| o.name == name)
        {
            out.insert(name);
        }
    };
    match val {
        Value::Atom(aid) => insert_atom(*aid, out),
        Value::AtomSet(mask) => {
            let mut bits = *mask;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                insert_atom(AtomId(u16::try_from(b).unwrap_or(0)), out);
            }
        }
        Value::Set(items) | Value::Seq(items) => {
            for v in items.iter() {
                collect_undeclared_atoms(v, intern, spec, out);
            }
        }
        Value::Record(fields) => {
            for (_, v) in fields.iter() {
                collect_undeclared_atoms(v, intern, spec, out);
            }
        }
        Value::AtomFunc(entries) => {
            for (aid, v) in entries.iter() {
                insert_atom(*aid, out);
                collect_undeclared_atoms(v, intern, spec, out);
            }
        }
        Value::Func(entries) => {
            for (k, v) in entries.iter() {
                collect_undeclared_atoms(k, intern, spec, out);
                collect_undeclared_atoms(v, intern, spec, out);
            }
        }
        Value::LazySet(lazy) => match lazy.as_ref() {
            LazySet::Builtin(_) => {}
            LazySet::Subset(s) | LazySet::Seq(s) => {
                collect_undeclared_atoms(s, intern, spec, out);
            }
            LazySet::SetPred { base, pred } => {
                collect_undeclared_atoms(base, intern, spec, out);
                let mut pred_atoms = Vec::new();
                pred.collect_atoms(&mut pred_atoms);
                for aid in pred_atoms {
                    insert_atom(aid, out);
                }
            }
            LazySet::FuncSet { domain, codomain } | LazySet::Diff(domain, codomain) => {
                collect_undeclared_atoms(domain, intern, spec, out);
                collect_undeclared_atoms(codomain, intern, spec, out);
            }
            LazySet::RecordSet(fields) => {
                for (_, v) in fields.iter() {
                    collect_undeclared_atoms(v, intern, spec, out);
                }
            }
            LazySet::Union(parts)
            | LazySet::Intersect(parts)
            | LazySet::Cross(parts)
            | LazySet::Unnorm { items: parts, .. } => {
                for p in parts.iter() {
                    collect_undeclared_atoms(p, intern, spec, out);
                }
            }
        },
        Value::LazyFunc(lf) => {
            collect_undeclared_atoms(lf.eval.domain(), intern, spec, out);
            let mut lf_atoms = Vec::new();
            lf.eval.collect_atoms(&mut lf_atoms);
            for aid in lf_atoms {
                insert_atom(aid, out);
            }
            for (k, v) in lf.overrides.iter() {
                collect_undeclared_atoms(k, intern, spec, out);
                collect_undeclared_atoms(v, intern, spec, out);
            }
        }
        Value::Bool(_)
        | Value::Int(_)
        | Value::Real(_, _)
        | Value::Infinity(_)
        | Value::Str(_)
        | Value::IntRange(_, _) => {}
    }
}

fn format_cfg_value(val: &CfgValue) -> String {
    match val {
        CfgValue::Int(n) => n.to_string(),
        CfgValue::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_owned(),
        CfgValue::Str(s) => {
            let mut esc = String::with_capacity(s.len() + 2);
            esc.push('"');
            for ch in s.chars() {
                match ch {
                    '\\' => esc.push_str("\\\\"),
                    '"' => esc.push_str("\\\""),
                    '\n' => esc.push_str("\\n"),
                    '\t' => esc.push_str("\\t"),
                    '\r' => esc.push_str("\\r"),
                    c => esc.push(c),
                }
            }
            esc.push('"');
            esc
        }
        CfgValue::ModelValue(s) => s.clone(),
        CfgValue::Set(items) => {
            let parts: Vec<String> = items.iter().map(format_cfg_value).collect();
            format!("{{{}}}", parts.join(", "))
        }
        CfgValue::Tuple(items) => {
            let parts: Vec<String> = items.iter().map(format_cfg_value).collect();
            format!("<<{}>>", parts.join(", "))
        }
        CfgValue::Record(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k} |-> {}", format_cfg_value(v)))
                .collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

fn val_has_unenum_lazy(val: &Value) -> bool {
    match val {
        Value::LazySet(ls) => match ls.as_ref() {
            LazySet::SetPred { base, .. } => {
                !base.is_finite() || base.exceeds_enum_limit(Span::default()).unwrap_or(true)
            }
            _ => !ls.is_finite() || val.exceeds_enum_limit(Span::default()).unwrap_or(true),
        },
        Value::LazyFunc(lf) => lf
            .eval
            .domain()
            .exceeds_enum_limit(Span::default())
            .unwrap_or(true),
        Value::Set(items) | Value::Seq(items) => items.iter().any(val_has_unenum_lazy),
        Value::Record(fields) => fields.iter().any(|(_, v)| val_has_unenum_lazy(v)),
        Value::AtomFunc(entries) => entries.iter().any(|(_, v)| val_has_unenum_lazy(v)),
        Value::Func(entries) => entries
            .iter()
            .any(|(k, v)| val_has_unenum_lazy(k) || val_has_unenum_lazy(v)),
        _ => false,
    }
}

#[allow(clippy::too_many_lines)]
fn write_spec_te_files(
    cfg: &RunConfig,
    spec: &CompiledSpec,
    ctx: &dyn EvalContext,
    intern: &InternTable,
    trace: &[TraceState],
    loop_start: Option<usize>,
) -> Result<(String, String), std::io::Error> {
    let tla_path = cfg.work_dir.join("SpecTE.tla");
    let cfg_path = cfg.work_dir.join("SpecTE.cfg");

    let mut extra_atoms = BTreeSet::new();
    for step in trace {
        for val in &step.state.0 {
            collect_undeclared_atoms(val, intern, spec, &mut extra_atoms);
        }
    }

    let mut render_ctx = crate::spec_te::SpecTeRenderCtx::new(spec, ctx, intern);
    let mut rendered_steps = Vec::with_capacity(trace.len());
    for step in trace {
        let mut fields = Vec::with_capacity(spec.vars.len());
        for (v_idx, var) in spec.vars.iter().enumerate() {
            fields.push(format!(
                "{} |-> {}",
                var.name,
                render_ctx.format_value(&step.state.0[v_idx])
            ));
        }
        rendered_steps.push(fields);
    }
    extra_atoms.extend(render_ctx.extra_atoms);

    let mut tla = String::new();
    let _ = writeln!(tla, "---- MODULE SpecTE ----");
    let mut extends = vec!["Naturals", "Sequences", "TLC"];
    if render_ctx.uses_integers {
        extends.push("Integers");
    }
    if render_ctx.uses_reals {
        extends.push("Reals");
    }
    extends.push(&spec.root_module);
    let _ = writeln!(tla, "EXTENDS {}", extends.join(", "));
    if !extra_atoms.is_empty() {
        let decls: Vec<&str> = extra_atoms.iter().map(String::as_str).collect();
        let _ = writeln!(tla, "CONSTANT {}", decls.join(", "));
    }
    tla.push('\n');
    let _ = writeln!(tla, "_TETrace ==");
    let _ = writeln!(tla, "<<");
    for (idx, fields) in rendered_steps.iter().enumerate() {
        let comma = if idx + 1 < rendered_steps.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(tla, "  [{}]{comma}", fields.join(", "));
    }
    let _ = writeln!(tla, ">>\n");

    let _ = writeln!(tla, "_SpecTEInit ==");
    for var in &spec.vars {
        let _ = writeln!(tla, "    /\\ {} = _TETrace[1].{}", var.name, var.name);
    }
    tla.push('\n');
    let mut cheap_vars: Vec<&str> = Vec::with_capacity(spec.vars.len());
    let mut lazy_vars: Vec<&str> = Vec::with_capacity(spec.vars.len());
    for (v_idx, var) in spec.vars.iter().enumerate() {
        if trace
            .iter()
            .any(|step| val_has_unenum_lazy(&step.state.0[v_idx]))
        {
            lazy_vars.push(&var.name);
        } else {
            cheap_vars.push(&var.name);
        }
    }
    let guard_vars: Vec<&str> = cheap_vars.iter().chain(lazy_vars.iter()).copied().collect();

    let _ = writeln!(tla, "_SpecTENext ==");
    if let Some(k) = loop_start
        && k < trace.len()
    {
        let _ = writeln!(tla, "    \\/ \\E _i \\in 1..(Len(_TETrace) - 1) :");
        for name in &guard_vars {
            let _ = writeln!(tla, "           /\\ {name} = _TETrace[_i].{name}");
        }
        for var in &spec.vars {
            let _ = writeln!(
                tla,
                "           /\\ {}' = _TETrace[_i + 1].{}",
                var.name, var.name
            );
        }
        let _ = writeln!(tla, "    \\/ /\\ TRUE");
        for name in &guard_vars {
            let _ = writeln!(tla, "       /\\ {name} = _TETrace[Len(_TETrace)].{name}");
        }
        for var in &spec.vars {
            let _ = writeln!(
                tla,
                "       /\\ {}' = _TETrace[{}].{}",
                var.name,
                k + 1,
                var.name
            );
        }
    } else {
        let _ = writeln!(tla, "    \\E _i \\in 1..(Len(_TETrace) - 1) :");
        for name in &guard_vars {
            let _ = writeln!(tla, "        /\\ {name} = _TETrace[_i].{name}");
        }
        for var in &spec.vars {
            let _ = writeln!(
                tla,
                "        /\\ {}' = _TETrace[_i + 1].{}",
                var.name, var.name
            );
        }
    }
    let _ = writeln!(tla, "====");
    fs::write(&tla_path, tla)?;

    let mut cfg_out = String::new();
    let cfg_file = ctx.cfg();
    let mut assigned_lhs: BTreeSet<&str> = BTreeSet::new();
    for binding in &cfg_file.constants {
        match binding {
            ConstBinding::Assign { lhs, value, .. } => {
                assigned_lhs.insert(lhs.as_str());
                let _ = writeln!(cfg_out, "CONSTANT {lhs} = {}", format_cfg_value(value));
            }
            ConstBinding::ParamAssign {
                lhs, args, value, ..
            } => {
                let args_str = args
                    .iter()
                    .map(format_cfg_value)
                    .collect::<Vec<_>>()
                    .join(", ");
                let _ = writeln!(
                    cfg_out,
                    "CONSTANT {lhs}({args_str}) = {}",
                    format_cfg_value(value)
                );
            }
            ConstBinding::ModAssign {
                lhs, module, value, ..
            } => {
                let _ = writeln!(
                    cfg_out,
                    "CONSTANT {lhs} = [{module}] {}",
                    format_cfg_value(value)
                );
            }
            ConstBinding::Substitute { lhs, rhs, .. } => {
                let _ = writeln!(cfg_out, "CONSTANT {lhs} <- {rhs}");
            }
            ConstBinding::ModSubstitute {
                lhs, module, rhs, ..
            } => {
                let _ = writeln!(cfg_out, "CONSTANT {lhs} <- [{module}] {rhs}");
            }
        }
    }
    for atom in &extra_atoms {
        if !assigned_lhs.contains(atom.as_str()) {
            let _ = writeln!(cfg_out, "CONSTANT {atom} = {atom}");
        }
    }
    let _ = writeln!(cfg_out, "INIT _SpecTEInit");
    let _ = writeln!(cfg_out, "NEXT _SpecTENext");
    for inv in &cfg_file.invariants {
        let _ = writeln!(cfg_out, "INVARIANT {inv}");
    }
    for prop in &cfg_file.properties {
        let _ = writeln!(cfg_out, "PROPERTY {prop}");
    }
    for c in &cfg_file.constraints {
        let _ = writeln!(cfg_out, "CONSTRAINT {c}");
    }
    for ac in &cfg_file.action_constraints {
        let _ = writeln!(cfg_out, "ACTION_CONSTRAINT {ac}");
    }
    if let Some(ref v) = cfg_file.view {
        let _ = writeln!(cfg_out, "VIEW {v}");
    }
    if let Some(ref sym) = cfg_file.symmetry {
        let _ = writeln!(cfg_out, "SYMMETRY {sym}");
    }
    if let Some(ref a) = cfg_file.alias {
        let _ = writeln!(cfg_out, "ALIAS {a}");
    }
    if let Some(ref t) = cfg_file.type_name {
        let _ = writeln!(cfg_out, "TYPE {t}");
    }
    if let Some(ref tc) = cfg_file.type_constraint {
        let _ = writeln!(cfg_out, "TYPE_CONSTRAINT {tc}");
    }
    if let Some(ref term) = cfg_file.terminal {
        let _ = writeln!(cfg_out, "TERMINAL {term}");
    }
    if cfg_file.check_deadlock == Some(false) || !cfg.check_deadlock {
        let _ = writeln!(cfg_out, "CHECK_DEADLOCK FALSE");
    } else if cfg_file.check_deadlock == Some(true) {
        let _ = writeln!(cfg_out, "CHECK_DEADLOCK TRUE");
    }
    fs::write(&cfg_path, cfg_out)?;
    Ok(("SpecTE.tla".to_owned(), "SpecTE.cfg".to_owned()))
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
    fast_cluster_hook: Option<FastClusterHook>,
) -> i32 {
    let outcome = run_checker_fast(eval, fast, ctx, cfg, cluster_hook, fast_cluster_hook);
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
    emit_err_line(&mut out, tool, 2103, msg);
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn format_trace_step_body(
    out: &mut String,
    tool: bool,
    idx: usize,
    trace: &[TraceState],
    spec: &CompiledSpec,
    intern: &InternTable,
    loop_start: Option<usize>,
    loop_action_label: Option<&str>,
    alias_op: Option<OpId>,
    view_op: Option<OpId>,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    stats: &CheckStats,
) -> Result<String, i32> {
    let step = &trace[idx];
    let distinct = i64::try_from(stats.distinct_states).unwrap_or(i64::MAX);
    let diameter = i64::try_from(trace.len()).unwrap_or(i64::MAX);
    let mut body = String::new();
    if let Some(op_id) = alias_op {
        let span = spec.op(op_id).span;
        let next_state = if idx + 1 < trace.len() {
            &trace[idx + 1].state
        } else if let Some(k) = loop_start
            && k < trace.len()
        {
            &trace[k].state
        } else {
            &step.state
        };
        let next_opts: Vec<Option<Value>> = next_state.0.iter().cloned().map(Some).collect();
        let _scope_guard = TlcScopeGuard::push(TlcScopeState {
            level: i64::try_from(idx + 1).unwrap_or(i64::MAX),
            diameter,
            distinct,
            queue: 0,
            rng_state: None,
        });
        let prov = TraceAliasProvider {
            trace,
            step_idx: idx,
            loop_start,
            loop_action_label,
        };
        let _trace_guard = TlcTraceGuard::push(&prov);
        let val = match eval.eval_op(ctx, op_id, &step.state.0, Some(&next_opts), false, &[]) {
            Ok(v) => v,
            Err(err) => {
                emit_err_line(out, tool, 2151, &err.message());
                return Err(75);
            }
        };
        let fields = match extract_alias_fields(&val, intern, span) {
            Ok(f) => f,
            Err(err) => {
                emit_err_line(out, tool, 2151, &err.message());
                return Err(75);
            }
        };
        if fields.len() == 1 {
            let (ref k, ref v) = fields[0];
            let _ = writeln!(body, "{k} = {}", v.format_tla_with_terse(intern, cfg.terse));
        } else {
            for (k, v) in &fields {
                let _ = writeln!(
                    body,
                    "/\\ {k} = {}",
                    v.format_tla_with_terse(intern, cfg.terse)
                );
            }
        }
    } else if let Some(v_op) = view_op
        && (!cfg.difftrace || idx == 0 || idx + 1 == trace.len())
    {
        let val = match eval.eval_op(ctx, v_op, &step.state.0, None, false, &[]) {
            Ok(v) => v,
            Err(err) => {
                emit_err_line(out, tool, 2151, &err.message());
                return Err(75);
            }
        };
        let _ = writeln!(body, "{}", val.format_tla_with_terse(intern, cfg.terse));
    } else {
        let print_all = !cfg.difftrace || idx == 0 || idx + 1 == trace.len();
        let var_indices: Vec<usize> = if print_all {
            (0..spec.vars.len()).collect()
        } else {
            (0..spec.vars.len())
                .filter(|&v_idx| step.state.0[v_idx] != trace[idx - 1].state.0[v_idx])
                .collect()
        };
        if var_indices.len() == 1 {
            let v_idx = var_indices[0];
            let _ = writeln!(
                body,
                "{} = {}",
                spec.vars[v_idx].name,
                step.state.0[v_idx].format_tla_with_terse(intern, cfg.terse)
            );
        } else {
            for v_idx in var_indices {
                let _ = writeln!(
                    body,
                    "/\\ {} = {}",
                    spec.vars[v_idx].name,
                    step.state.0[v_idx].format_tla_with_terse(intern, cfg.terse)
                );
            }
        }
    }
    Ok(body)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn append_trace(
    out: &mut String,
    tool: bool,
    is_temporal: bool,
    trace: &[TraceState],
    spec: &CompiledSpec,
    intern: &InternTable,
    loop_start: Option<usize>,
    loop_action_label: Option<&str>,
    eval: &dyn SpecEvaluator,
    ctx: &dyn EvalContext,
    cfg: &RunConfig,
    stats: &CheckStats,
) -> Option<i32> {
    if trace.is_empty() {
        return None;
    }
    let alias_op: Option<OpId> = ctx
        .cfg()
        .alias
        .as_deref()
        .and_then(|name| spec.find_op(name).map(|d| ctx.resolve_op(d.id)));
    let view_op: Option<OpId> = if cfg.use_view {
        ctx.cfg()
            .view
            .as_deref()
            .and_then(|name| spec.find_op(name).map(|d| ctx.resolve_op(d.id)))
    } else {
        None
    };

    if is_temporal {
        if tool {
            emit_line(
                out,
                true,
                2264,
                1,
                "The following behavior constitutes a counter-example:",
            );
        } else {
            emit_err_line(
                out,
                false,
                2264,
                "The following behavior constitutes a counter-example:",
            );
        }
    } else {
        emit_err_line(out, tool, 2121, "The behavior up to this point is:");
    }

    for (idx, step) in trace.iter().enumerate() {
        let num = idx + 1;
        if step.action_label == "Stuttering" {
            let txt = if tool {
                format!("{num}: Stuttering")
            } else {
                format!("State {num}: Stuttering")
            };
            emit_line(out, tool, 2218, 4, &txt);
            continue;
        }

        let body = match format_trace_step_body(
            out,
            tool,
            idx,
            trace,
            spec,
            intern,
            loop_start,
            loop_action_label,
            alias_op,
            view_op,
            eval,
            ctx,
            cfg,
            stats,
        ) {
            Ok(b) => b,
            Err(code) => return Some(code),
        };

        if tool {
            let msg = format!("{num}: <{}>\n{body}", step.action_label);
            emit_line(out, true, 2217, 4, &msg);
        } else {
            let _ = writeln!(out, "State {num}: <{}>", step.action_label);
            out.push_str(&body);
            out.push('\n');
        }
    }

    if let Some(idx) = loop_start {
        match loop_action_label {
            Some("Stuttering") => {
                let next_num = trace.len() + 1;
                let txt = if tool {
                    format!("{next_num}: Stuttering")
                } else {
                    format!("State {next_num}: Stuttering")
                };
                emit_line(out, tool, 2218, 4, &txt);
            }
            Some(lbl) => {
                let num = idx + 1;
                let txt = if tool {
                    format!("{num}: Back to state: <{lbl}>")
                } else {
                    format!("Back to state {num}: <{lbl}>")
                };
                emit_line(out, tool, 2122, if tool { 4 } else { 0 }, &txt);
            }
            None => {
                let num = idx + 1;
                let txt = if tool {
                    format!("{num}: Back to state")
                } else {
                    format!("Back to state {num}:")
                };
                emit_line(out, tool, 2122, if tool { 4 } else { 0 }, &txt);
            }
        }
    }
    None
}

fn extract_alias_fields(
    val: &Value,
    intern: &InternTable,
    span: Span,
) -> EvalResult<Vec<(String, Value)>> {
    match val {
        Value::Record(fields) => Ok(fields
            .iter()
            .map(|(k, v)| (intern.get_str(*k), v.clone()))
            .collect()),
        Value::Func(entries) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries.iter() {
                let Value::Str(sid) = k else {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError {
                            message: "ALIAS expression must evaluate to a record".to_owned(),
                        },
                        span,
                    ));
                };
                out.push((intern.get_str(*sid), v.clone()));
            }
            Ok(out)
        }
        Value::Seq(seq) if seq.is_empty() => Ok(Vec::new()),
        Value::LazyFunc(_) => {
            let canon = val.to_canonical_func(span)?;
            extract_alias_fields(&canon, intern, span)
        }
        _ => Err(EvalError::new(
            EvalErrorKind::TypeError {
                message: "ALIAS expression must evaluate to a record".to_owned(),
            },
            span,
        )),
    }
}

struct TraceAliasProvider<'a> {
    trace: &'a [TraceState],
    step_idx: usize,
    loop_start: Option<usize>,
    loop_action_label: Option<&'a str>,
}

impl TraceAliasProvider<'_> {
    fn parse_action_label(label: &str) -> TlcActionInfo {
        if label == "Initial predicate" || label == "Stuttering" {
            return TlcActionInfo {
                name: label.to_owned(),
                span: None,
                context: None,
            };
        }
        let name = label
            .trim_start_matches('<')
            .split(|c: char| c.is_whitespace() || c == '>')
            .next()
            .unwrap_or("")
            .to_owned();
        TlcActionInfo {
            name,
            span: None,
            context: None,
        }
    }
}

impl TlcTraceProvider for TraceAliasProvider<'_> {
    fn current_trace(&self) -> EvalResult<Vec<TraceState>> {
        Ok(self.trace[..=self.step_idx].to_vec())
    }

    fn current_action(&self, primed: bool) -> Option<TlcActionInfo> {
        if !primed {
            return Some(Self::parse_action_label(
                &self.trace[self.step_idx].action_label,
            ));
        }
        if self.step_idx + 1 < self.trace.len() {
            Some(Self::parse_action_label(
                &self.trace[self.step_idx + 1].action_label,
            ))
        } else if let Some(lbl) = self.loop_action_label {
            Some(Self::parse_action_label(lbl))
        } else if let Some(k) = self.loop_start
            && k < self.trace.len()
        {
            Some(Self::parse_action_label(&self.trace[k].action_label))
        } else {
            Some(TlcActionInfo {
                name: String::new(),
                span: None,
                context: None,
            })
        }
    }
}

fn has_embedded_cfg_block(src: &str) -> bool {
    let mut comment_depth = 0usize;
    let mut module_depth = 0usize;
    for raw_line in src.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut active = String::with_capacity(line.len());
        let mut i = 0usize;
        let was_in_comment = comment_depth > 0;
        while i < len {
            if comment_depth > 0 {
                if i + 1 < len && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                    comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b')' {
                    comment_depth -= 1;
                    active.push(' ');
                    i += 2;
                } else {
                    i += 1;
                }
            } else if i + 1 < len && bytes[i] == b'(' && bytes[i + 1] == b'*' {
                comment_depth += 1;
                i += 2;
            } else if i + 1 < len && bytes[i] == b'\\' && bytes[i + 1] == b'*' {
                break;
            } else {
                let ch = line[i..].chars().next().expect("valid utf8");
                active.push(ch);
                i += ch.len_utf8();
            }
        }
        if was_in_comment {
            continue;
        }
        let trimmed = active.trim();
        let start_dashes = trimmed.bytes().take_while(|&b| b == b'-').count();
        let end_dashes = trimmed.bytes().rev().take_while(|&b| b == b'-').count();
        if start_dashes >= 4 && end_dashes >= 4 && start_dashes + end_dashes <= trimmed.len() {
            let inner = trimmed[start_dashes..trimmed.len() - end_dashes].trim();
            if inner == "MODULE" || inner.starts_with("MODULE ") || inner.starts_with("MODULE\t") {
                module_depth += 1;
                continue;
            }
            if module_depth == 0
                && (inner == "CONFIG"
                    || inner.starts_with("CONFIG ")
                    || inner.starts_with("CONFIG\t"))
            {
                return true;
            }
        } else if module_depth > 0 && trimmed.len() >= 4 && trimmed.bytes().all(|b| b == b'=') {
            module_depth -= 1;
        }
    }
    false
}
